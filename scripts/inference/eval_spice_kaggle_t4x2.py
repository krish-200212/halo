"""Dual-T4 (GPU T4 x2) resumable Kaggle evaluator for Gemma-4-E2B-it + LoRA on SPICE 2.0.1.

How to run on Kaggle (FREE, no payment card required):
1. Create a new Kaggle Notebook -> Settings:
   - Accelerator: GPU T4 x2
   - Internet: ON
2. Add-ons -> Secrets -> Add Secret:
   - Label: HF_TOKEN
   - Value: your Hugging Face write token
3. Paste Cell 1 (pip install) and Cell 2 (this script) and click "Save & Run All (Commit)"
   so it runs unattended for up to 12 hours. If it hits the 12h limit, re-run and it
   resumes automatically from the saved Hugging Face bucket shard files!
"""

import json
import math
import multiprocessing as mp
import os
import re
import subprocess
import time
from pathlib import Path

HARTREE_TO_KCAL_PER_MOL = 627.509474
NUMBER_PATTERN = re.compile(
    r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)

ADAPTER_REPO = "ponnamudi/gemma-spice-energy"
DATASET_REPO = "ponnamudi/spice-energy-full"
DATASET_REVISION = "380f2a7b46d873a5a854437ad763ab8ea5893e70"
TEST_FILENAME = "prepared/spice-2.0.1-energy-full/evaluation/test.jsonl"

BUCKET_PREFIX = "hf://buckets/ponnamudi/jobs-artifacts"
REMOTE_BASE_PROGRESS = f"{BUCKET_PREFIX}/checkpoint_20000_progress.json"
REMOTE_FINAL_METRICS = f"{BUCKET_PREFIX}/checkpoint_20000_metrics.json"

WORK_DIR = Path("/kaggle/working/spice_eval")
WORK_DIR.mkdir(parents=True, exist_ok=True)


def get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
        if token:
            os.environ["HF_TOKEN"] = token
            return token
    except Exception:
        pass
    raise RuntimeError(
        "HF_TOKEN not found. Add HF_TOKEN in Kaggle Add-ons -> Secrets."
    )


def hf_cp_optional(src: str, dst: Path) -> bool:
    res = subprocess.run(["hf", "cp", src, str(dst)], capture_output=True, text=True)
    return res.returncode == 0 and dst.is_file()


def hf_cp_upload(src: Path, dst: str) -> None:
    res = subprocess.run(["hf", "cp", str(src), dst], capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[warn] hf cp upload failed ({dst}): {res.stderr.strip()}", flush=True)


def worker_eval(
    gpu_id: int,
    start_idx: int,
    end_idx: int,
    test_jsonl_path: str,
    hf_token: str,
    batch_size: int = 4,
    save_every_batches: int = 100,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["HF_TOKEN"] = hf_token
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

    shard_file = WORK_DIR / f"kaggle_t4x2_shard_{gpu_id}.json"
    remote_shard = f"{BUCKET_PREFIX}/kaggle_t4x2_shard_{gpu_id}.json"
    hf_cp_optional(remote_shard, shard_file)

    rows = []
    with open(test_jsonl_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx < start_idx:
                continue
            if idx >= end_idx:
                break
            rows.append(json.loads(line))

    total = len(rows)
    processed = 0
    parsed_count = 0
    sum_abs_err = 0.0
    sum_sq_err = 0.0

    if shard_file.is_file():
        saved = json.loads(shard_file.read_text(encoding="utf-8"))
        if saved.get("start_idx") == start_idx and saved.get("end_idx") == end_idx:
            processed = int(saved.get("processed_examples", 0))
            parsed_count = int(saved.get("valid_numeric_predictions", 0))
            sum_abs_err = float(saved.get("sum_absolute_error", 0.0))
            sum_sq_err = float(saved.get("sum_squared_error", 0.0))
            print(
                f"[GPU {gpu_id}] Resuming shard [{start_idx}, {end_idx}) at {processed}/{total}",
                flush=True,
            )
            if processed >= total:
                return

    adapter_cfg = PeftConfig.from_pretrained(ADAPTER_REPO, token=hf_token)
    base_model_id = adapter_cfg.base_model_name_or_path
    processor = AutoProcessor.from_pretrained(base_model_id, token=hf_token)
    model_cfg = AutoConfig.from_pretrained(base_model_id, token=hf_token)

    # T4 (sm_75) has fast native FP16 Tensor Cores; verify 4-row sanity check before committing to FP16
    chosen_dtype = torch.float16
    base_model = AutoModelForImageTextToText.from_pretrained(
        base_model_id,
        config=model_cfg,
        dtype=chosen_dtype,
        attn_implementation="eager",
        token=hf_token,
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_REPO, token=hf_token)
    model = model.merge_and_unload().to("cuda").eval()
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    processor.tokenizer.padding_side = "left"

    # Quick 4-row FP16 numeric stability check; fallback to bfloat16 if FP16 overflows
    probe_prompts = [
        processor.apply_chat_template(
            r["messages"][:1], tokenize=False, add_generation_prompt=True
        )
        for r in rows[:4]
    ]
    probe_in = processor(text=probe_prompts, return_tensors="pt", padding=True).to("cuda")
    with torch.inference_mode():
        probe_out = model.generate(**probe_in, do_sample=False, max_new_tokens=16)
    probe_parsed = 0
    for out_ids in probe_out[:, probe_in["input_ids"].shape[1] :]:
        if NUMBER_PATTERN.match(processor.decode(out_ids, skip_special_tokens=True)):
            probe_parsed += 1
    if probe_parsed < 3:
        print(
            f"[GPU {gpu_id}] FP16 probe only parsed {probe_parsed}/4 -> switching to bfloat16",
            flush=True,
        )
        del model, base_model
        torch.cuda.empty_cache()
        base_model = AutoModelForImageTextToText.from_pretrained(
            base_model_id,
            config=model_cfg,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            token=hf_token,
        )
        model = PeftModel.from_pretrained(base_model, ADAPTER_REPO, token=hf_token)
        model = model.merge_and_unload().to("cuda").eval()
    else:
        print(
            f"[GPU {gpu_id}] FP16 probe parsed {probe_parsed}/4 cleanly — using fast FP16!",
            flush=True,
        )

    def generate_safe(sub_batch):
        prompts = [
            processor.apply_chat_template(
                r["messages"][:1], tokenize=False, add_generation_prompt=True
            )
            for r in sub_batch
        ]
        try:
            inputs = processor(text=prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs, do_sample=False, max_new_tokens=16
                )
            prompt_len = inputs["input_ids"].shape[1]
            decoded = [
                processor.decode(out_ids, skip_special_tokens=True)
                for out_ids in generated_ids[:, prompt_len:]
            ]
            del inputs, generated_ids
            return decoded
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(sub_batch) == 1:
                raise
            mid_b = len(sub_batch) // 2
            return generate_safe(sub_batch[:mid_b]) + generate_safe(sub_batch[mid_b:])

    t0 = time.time()
    batches_done = 0
    for b_start in range(processed, total, batch_size):
        b_end = min(b_start + batch_size, total)
        batch = rows[b_start:b_end]
        responses = generate_safe(batch)

        for row, resp in zip(batch, responses):
            match = NUMBER_PATTERN.match(resp)
            if match is None:
                continue
            pred = float(match.group(1))
            target = float(
                row.get("target_energy_hartree", row["messages"][-1]["content"])
            )
            if not math.isfinite(pred) or not math.isfinite(target):
                continue
            err = (pred - target) * HARTREE_TO_KCAL_PER_MOL
            sum_abs_err += abs(err)
            sum_sq_err += err * err
            parsed_count += 1

        processed = b_end
        batches_done += 1
        if batches_done % save_every_batches == 0 or processed == total:
            elapsed = time.time() - t0
            rate = (batches_done * batch_size) / max(elapsed, 1e-6)
            mae = sum_abs_err / parsed_count if parsed_count else float("nan")
            state = {
                "gpu_id": gpu_id,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "examples": total,
                "processed_examples": processed,
                "valid_numeric_predictions": parsed_count,
                "sum_absolute_error": sum_abs_err,
                "sum_squared_error": sum_sq_err,
                "running_mae_kcal_per_mol": mae,
            }
            shard_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
            hf_cp_upload(shard_file, remote_shard)
            print(
                f"[GPU {gpu_id}] {processed}/{total} ({100.0 * processed / total:.1f}%) | "
                f"rate={rate:.2f} ex/s | parsed={parsed_count}/{processed} | MAE={mae:.2f} kcal/mol",
                flush=True,
            )


def main() -> None:
    hf_token = get_hf_token()

    from huggingface_hub import hf_hub_download

    test_path = hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        revision=DATASET_REVISION,
        filename=TEST_FILENAME,
        token=hf_token,
    )
    with open(test_path, "rb") as f:
        total_rows = sum(1 for _ in f)
    print(f"Downloaded pinned test split: {total_rows} rows", flush=True)

    # Load existing 11,200-example cursor from HF bucket
    base_prog_path = WORK_DIR / "checkpoint_20000_progress.json"
    base_processed = 0
    base_parsed = 0
    base_abs = 0.0
    base_sq = 0.0
    if hf_cp_optional(REMOTE_BASE_PROGRESS, base_prog_path):
        bp = json.loads(base_prog_path.read_text(encoding="utf-8"))
        base_processed = int(bp.get("processed_examples", 0))
        base_parsed = int(bp.get("valid_numeric_predictions", 0))
        base_abs = float(bp.get("sum_absolute_error", 0.0))
        base_sq = float(bp.get("sum_squared_error", 0.0))
        print(
            f"Loaded existing HF cursor: {base_processed}/{total_rows} "
            f"(parsed={base_parsed}, MAE={base_abs / max(base_parsed, 1):.2f} kcal/mol)",
            flush=True,
        )

    import torch

    n_gpus = torch.cuda.device_count()
    print(f"Detected {n_gpus} CUDA GPU(s)", flush=True)
    if n_gpus < 1:
        raise RuntimeError("No GPU detected! Enable Accelerator -> GPU T4 x2 in Kaggle Settings.")

    remaining = total_rows - base_processed
    if n_gpus >= 2:
        mid = base_processed + remaining // 2
        ranges = [(0, base_processed, mid), (1, mid, total_rows)]
    else:
        ranges = [(0, base_processed, total_rows)]

    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(
            target=worker_eval,
            args=(gpu_id, s, e, test_path, hf_token, 4, 100),
        )
        for gpu_id, s, e in ranges
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker process exited with code {p.exitcode}")

    # Combine base cursor + all shards
    total_ex = base_processed
    total_parsed = base_parsed
    total_abs = base_abs
    total_sq = base_sq
    shard_summaries = []
    for gpu_id, _, _ in ranges:
        sf = WORK_DIR / f"kaggle_t4x2_shard_{gpu_id}.json"
        sd = json.loads(sf.read_text(encoding="utf-8"))
        shard_summaries.append(sd)
        total_ex += int(sd["processed_examples"])
        total_parsed += int(sd["valid_numeric_predictions"])
        total_abs += float(sd["sum_absolute_error"])
        total_sq += float(sd["sum_squared_error"])

    complete = total_parsed == total_ex and total_ex == total_rows
    metrics = {
        "model": ADAPTER_REPO,
        "base_model": "google/gemma-4-E2B-it",
        "dataset": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "split": "test",
        "examples": total_ex,
        "valid_numeric_predictions": total_parsed,
        "parse_rate": total_parsed / total_ex,
        "mae_kcal_per_mol": total_abs / total_ex if complete else None,
        "rmse_kcal_per_mol": math.sqrt(total_sq / total_ex) if complete else None,
        "parsed_subset_mae_kcal_per_mol": (
            total_abs / total_parsed if total_parsed else None
        ),
        "parsed_subset_rmse_kcal_per_mol": (
            math.sqrt(total_sq / total_parsed) if total_parsed else None
        ),
        "base_cursor_examples": base_processed,
        "shards": shard_summaries,
    }
    out_path = WORK_DIR / "checkpoint_20000_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("FINAL METRICS:\n" + json.dumps(metrics, indent=2), flush=True)
    hf_cp_upload(out_path, REMOTE_FINAL_METRICS)
    print(f"Uploaded final metrics to {REMOTE_FINAL_METRICS}", flush=True)


if __name__ == "__main__":
    main()
