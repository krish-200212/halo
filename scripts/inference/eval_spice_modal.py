"""Sharded Modal H100 evaluation for Gemma-4-E2B-it + LoRA on SPICE 2.0.1 test split."""

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import modal

HARTREE_TO_KCAL_PER_MOL = 627.509474
NUMBER_PATTERN = re.compile(
    r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)

TEST_JSONL = Path("/mnt/spice/prepared/spice-2.0.1-energy-full/evaluation/test.jsonl")
CHECKPOINT_DIR = Path("/mnt/spice/checkpoints/checkpoint-20000")
EVAL_DIR = Path("/mnt/spice/evaluations")
REMOTE_CHECKPOINT_PREFIX = (
    "hf://buckets/ponnamudi/halo-outputs/gemma4-e2b-spice-lora-20k/checkpoint-20000"
)
REMOTE_METRICS_URI = (
    "hf://buckets/ponnamudi/jobs-artifacts/checkpoint_20000_metrics.json"
)

app = modal.App("halo-spice-eval-20k")
volume = modal.Volume.from_name("halo-spice-data", create_if_missing=False, version=2)
hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env(
        {
            "HF_HOME": "/mnt/spice/hf",
            "PYTHONIOENCODING": "utf-8",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
        }
    )
)


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    volumes={"/mnt/spice": volume},
    secrets=[hf_secret],
    timeout=30 * 60,
)
def prepare_checkpoint() -> int:
    """Download checkpoint-20000 adapter files to the Modal volume and return test row count."""
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    for fname in ("adapter_config.json", "adapter_model.safetensors"):
        dst = CHECKPOINT_DIR / fname
        if not dst.is_file() or dst.stat().st_size == 0:
            src = f"{REMOTE_CHECKPOINT_PREFIX}/{fname}"
            print(f"Downloading {src} -> {dst}", flush=True)
            subprocess.run(["hf", "cp", src, str(dst)], check=True)
        else:
            print(f"Already cached: {dst} ({dst.stat().st_size} bytes)", flush=True)

    # Count rows in test.jsonl
    with TEST_JSONL.open("rb") as f:
        total_rows = sum(1 for _ in f)
    print(f"Total test rows in {TEST_JSONL}: {total_rows}", flush=True)
    volume.commit()
    return total_rows


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=32768,
    volumes={"/mnt/spice": volume},
    secrets=[hf_secret],
    timeout=4 * 60 * 60,
)
def evaluate_shard(
    shard_id: int,
    start_idx: int,
    end_idx: int,
    batch_size: int = 32,
) -> dict[str, object]:
    """Evaluate rows [start_idx, end_idx) on one H100."""
    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    volume.reload()
    shard_path = EVAL_DIR / f"checkpoint_20000_shard_{shard_id}.json"

    # Load rows for this shard
    rows = []
    with TEST_JSONL.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < start_idx:
                continue
            if idx >= end_idx:
                break
            rows.append(json.loads(line))

    total = len(rows)
    print(
        f"[shard {shard_id}] Loaded {total} rows [{start_idx}, {end_idx})",
        flush=True,
    )

    # Resume if partial shard progress exists
    processed = 0
    parsed_count = 0
    sum_abs_err = 0.0
    sum_sq_err = 0.0
    if shard_path.is_file():
        saved = json.loads(shard_path.read_text(encoding="utf-8"))
        if (
            saved.get("start_idx") == start_idx
            and saved.get("end_idx") == end_idx
            and isinstance(saved.get("processed_examples"), int)
        ):
            processed = saved["processed_examples"]
            parsed_count = saved["valid_numeric_predictions"]
            sum_abs_err = float(saved["sum_absolute_error"])
            sum_sq_err = float(saved["sum_squared_error"])
            print(
                f"[shard {shard_id}] Resuming from {processed}/{total}",
                flush=True,
            )
            if processed >= total:
                return saved

    adapter_cfg = PeftConfig.from_pretrained(str(CHECKPOINT_DIR))
    base_model_id = adapter_cfg.base_model_name_or_path
    processor = AutoProcessor.from_pretrained(base_model_id)
    model_cfg = AutoConfig.from_pretrained(base_model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        config=model_cfg,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(model, str(CHECKPOINT_DIR))
    # Merge LoRA weights for faster inference without changing outputs
    model = model.merge_and_unload()
    model.to("cuda")
    model.eval()
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    processor.tokenizer.padding_side = "left"

    t0 = time.time()
    batches_done = 0
    for batch_start in range(processed, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch = rows[batch_start:batch_end]
        prompts = [
            processor.apply_chat_template(
                row["messages"][:1],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch
        ]
        inputs = processor(text=prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=16,
            )

        prompt_len = inputs["input_ids"].shape[1]
        for row, output_ids in zip(batch, generated_ids[:, prompt_len:]):
            response = processor.decode(output_ids, skip_special_tokens=True)
            match = NUMBER_PATTERN.match(response)
            if match is None:
                continue
            prediction = float(match.group(1))
            target = float(
                row.get("target_energy_hartree", row["messages"][-1]["content"])
            )
            if not math.isfinite(prediction) or not math.isfinite(target):
                continue
            err = (prediction - target) * HARTREE_TO_KCAL_PER_MOL
            sum_abs_err += abs(err)
            sum_sq_err += err * err
            parsed_count += 1

        processed = batch_end
        batches_done += 1
        if batches_done % 50 == 0 or processed == total:
            elapsed = time.time() - t0
            rate = (batches_done * batch_size) / max(elapsed, 1e-6)
            running_mae = sum_abs_err / parsed_count if parsed_count else float("nan")
            state = {
                "shard_id": shard_id,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "examples": total,
                "processed_examples": processed,
                "valid_numeric_predictions": parsed_count,
                "sum_absolute_error": sum_abs_err,
                "sum_squared_error": sum_sq_err,
                "running_mae_kcal_per_mol": running_mae,
            }
            shard_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            volume.commit()
            print(
                f"[shard {shard_id}] {processed}/{total} "
                f"({100.0 * processed / total:.1f}%) | "
                f"rate={rate:.1f} ex/s | "
                f"parsed={parsed_count}/{processed} | "
                f"MAE={running_mae:.2f} kcal/mol",
                flush=True,
            )

    return json.loads(shard_path.read_text(encoding="utf-8"))


@app.function(
    image=image,
    cpu=2,
    memory=4096,
    volumes={"/mnt/spice": volume},
    secrets=[hf_secret],
    timeout=10 * 60,
)
def finalize_and_upload(shard_results: list[dict[str, object]]) -> dict[str, object]:
    """Combine all shard results, save metrics JSON, and upload to HF bucket."""
    volume.reload()
    total_examples = sum(int(s["examples"]) for s in shard_results)
    total_parsed = sum(int(s["valid_numeric_predictions"]) for s in shard_results)
    total_abs_err = sum(float(s["sum_absolute_error"]) for s in shard_results)
    total_sq_err = sum(float(s["sum_squared_error"]) for s in shard_results)
    complete = total_parsed == total_examples

    metrics = {
        "model": "ponnamudi/gemma-spice-energy (checkpoint-20000)",
        "base_model": "google/gemma-4-E2B-it",
        "checkpoint_uri": REMOTE_CHECKPOINT_PREFIX,
        "dataset": "ponnamudi/spice-energy-full",
        "dataset_revision": "380f2a7b46d873a5a854437ad763ab8ea5893e70",
        "split": "test",
        "examples": total_examples,
        "valid_numeric_predictions": total_parsed,
        "parse_rate": total_parsed / total_examples,
        "mae_kcal_per_mol": total_abs_err / total_examples if complete else None,
        "rmse_kcal_per_mol": math.sqrt(total_sq_err / total_examples) if complete else None,
        "parsed_subset_mae_kcal_per_mol": (
            total_abs_err / total_parsed if total_parsed else None
        ),
        "parsed_subset_rmse_kcal_per_mol": (
            math.sqrt(total_sq_err / total_parsed) if total_parsed else None
        ),
        "shards": shard_results,
    }

    metrics_path = EVAL_DIR / "checkpoint_20000_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    volume.commit()

    print("Uploading final metrics to HF bucket...", flush=True)
    subprocess.run(["hf", "cp", str(metrics_path), REMOTE_METRICS_URI], check=True)
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


@app.local_entrypoint()
def main(num_shards: int = 4, batch_size: int = 32) -> None:
    total_rows = prepare_checkpoint.remote()
    shard_size = math.ceil(total_rows / num_shards)
    shard_args = [
        (i, i * shard_size, min((i + 1) * shard_size, total_rows), batch_size)
        for i in range(num_shards)
        if i * shard_size < total_rows
    ]
    print(f"Launching {len(shard_args)} H100 shards for {total_rows} rows...", flush=True)
    results = list(evaluate_shard.starmap(shard_args))
    final = finalize_and_upload.remote(results)
    print("FINAL METRICS:", json.dumps(final, indent=2), flush=True)
