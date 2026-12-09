import argparse
import json
import math
import os
import re
import subprocess
import sys
import io
from pathlib import Path
from typing import Any

# Redirect stdout/stderr to suppress all output that might cause encoding issues
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='ignore')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='ignore')

# Fix encoding issues at the very beginning
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['DATASETS_DISABLE_PROGRESS_BAR'] = 'true'
os.environ['HF_DATASETS_DISABLE_PROGRESS_BAR'] = 'true'
os.environ['LANG'] = 'C.UTF-8'
os.environ['LC_ALL'] = 'C.UTF-8'

import torch
from datasets import load_dataset, disable_progress_bar
disable_progress_bar()
from huggingface_hub import file_exists
from peft import PeftConfig, PeftModel
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor


HARTREE_TO_KCAL_PER_MOL = 627.509474
NUMBER_PATTERN = re.compile(
    r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score Gemma energy predictions against a SPICE test split."
    )
    parser.add_argument("--model", required=True, help="Base model or PEFT adapter")
    parser.add_argument(
        "--dataset",
        required=True,
        help="Local JSONL file/directory or Hugging Face dataset repository",
    )
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-examples", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--progress-file",
        type=Path,
        help="Persist batch progress here and resume automatically if the file exists",
    )
    parser.add_argument(
        "--save-progress-every",
        type=int,
        default=25,
        help="Save resumable progress after this many batches",
    )
    return parser.parse_args()


def load_evaluation_rows(dataset_reference: str, split: str) -> Any:
    local_path = Path(dataset_reference)
    if local_path.is_file():
        return load_dataset(
            "json",
            data_files={split: str(local_path)},
            split=split,
        )
    if local_path.is_dir():
        split_path = local_path / f"{split}.jsonl"
        if not split_path.is_file():
            raise FileNotFoundError(f"Dataset split does not exist: {split_path}")
        return load_dataset(
            "json",
            data_files={split: str(split_path)},
            split=split,
        )
    return load_dataset(dataset_reference, split=split)


def load_model(model_reference: str) -> tuple[Any, Any, str]:
    local_model_path = Path(model_reference)
    if local_model_path.is_dir():
        adapter = (local_model_path / "adapter_config.json").is_file()
    else:
        adapter = file_exists(repo_id=model_reference, filename="adapter_config.json")

    base_model_reference = model_reference
    if adapter:
        adapter_config = PeftConfig.from_pretrained(model_reference)
        base_model_reference = adapter_config.base_model_name_or_path

    processor = AutoProcessor.from_pretrained(base_model_reference)
    model_config = AutoConfig.from_pretrained(base_model_reference)
    model = AutoModelForImageTextToText.from_pretrained(
        base_model_reference,
        config=model_config,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    if adapter:
        model = PeftModel.from_pretrained(model, model_reference)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    processor.tokenizer.padding_side = "left"
    return model, processor, device


def load_progress(
    progress_file: Path | None,
    signature: dict[str, object],
    batch_size: int,
    total: int,
) -> dict[str, object]:
    state: dict[str, object] = {
        "version": 1,
        "signature": signature,
        "processed_examples": 0,
        "valid_numeric_predictions": 0,
        "sum_absolute_error": 0.0,
        "sum_squared_error": 0.0,
    }
    if progress_file is None or not progress_file.is_file():
        return state

    saved = json.loads(progress_file.read_text(encoding="utf-8"))
    saved_signature = saved.get("signature")
    comparable_saved = (
        {key: value for key, value in saved_signature.items() if key != "dataset_fingerprint"}
        if isinstance(saved_signature, dict)
        else None
    )
    comparable_current = {
        key: value for key, value in signature.items() if key != "dataset_fingerprint"
    }
    if saved.get("version") != 1 or comparable_saved != comparable_current:
        raise ValueError(
            f"Progress file does not match this evaluation: {progress_file}"
        )
    if saved_signature.get("dataset_fingerprint") != signature.get("dataset_fingerprint"):
        print("Dataset fingerprint changed across runtimes; resuming against the same pinned dataset and evaluation signature.")
    saved["signature"] = signature

    processed = saved.get("processed_examples")
    parsed = saved.get("valid_numeric_predictions")
    if (
        not isinstance(processed, int)
        or not 0 <= processed <= total
        or (processed != total and processed % batch_size != 0)
        or not isinstance(parsed, int)
        or not 0 <= parsed <= processed
    ):
        raise ValueError(f"Invalid progress state in {progress_file}")

    state.update(saved)
    return state


def save_progress(progress_file: Path, state: dict[str, object]) -> None:
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    temporary_file = progress_file.with_name(progress_file.name + ".tmp")
    temporary_file.write_text(json.dumps(state), encoding="utf-8")
    os.replace(temporary_file, progress_file)
    remote_progress = os.environ.get("HF_PROGRESS_URI")
    if remote_progress:
        result = subprocess.run(
            ["hf", "cp", str(progress_file), remote_progress],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to sync evaluation progress to Hugging Face: {result.stderr.strip()}"
            )


def score(
    model: Any,
    processor: Any,
    rows: Any,
    batch_size: int,
    device: str,
    progress_file: Path | None = None,
    save_progress_every: int = 25,
    model_reference: str = "",
    dataset_reference: str = "",
    split: str = "",
) -> dict[str, object]:
    total = len(rows)
    signature = {
        "model": model_reference,
        "dataset": dataset_reference,
        "dataset_fingerprint": getattr(rows, "_fingerprint", None),
        "split": split,
        "examples": total,
        "batch_size": batch_size,
    }
    state = load_progress(progress_file, signature, batch_size, total)
    processed_examples = int(state["processed_examples"])
    parsed_count = int(state["valid_numeric_predictions"])
    sum_absolute_error = float(state["sum_absolute_error"])
    sum_squared_error = float(state["sum_squared_error"])
    print(f"Evaluation progress: {processed_examples}/{total} examples")

    for batch_number, batch_start in enumerate(
        range(processed_examples, total, batch_size), start=1
    ):
        batch_end = min(batch_start + batch_size, total)
        batch = [rows[index] for index in range(batch_start, batch_end)]
        prompts = [
            processor.apply_chat_template(
                row["messages"][:1],
                tokenize=False,
                add_generation_prompt=True,
            )
            for row in batch
        ]
        inputs = processor(text=prompts, return_tensors="pt", padding=True).to(device)
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=16,
            )

        prompt_length = inputs["input_ids"].shape[1]
        for row, output_ids in zip(batch, generated_ids[:, prompt_length:]):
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
            error = (prediction - target) * HARTREE_TO_KCAL_PER_MOL
            sum_absolute_error += abs(error)
            sum_squared_error += error * error
            parsed_count += 1

        processed_examples = batch_end
        state.update(
            {
                "processed_examples": processed_examples,
                "valid_numeric_predictions": parsed_count,
                "sum_absolute_error": sum_absolute_error,
                "sum_squared_error": sum_squared_error,
            }
        )
        if progress_file is not None and (
            batch_number % save_progress_every == 0 or processed_examples == total
        ):
            save_progress(progress_file, state)
            print(f"Evaluation progress: {processed_examples}/{total} examples")

    complete = parsed_count == total
    return {
        "examples": total,
        "valid_numeric_predictions": parsed_count,
        "parse_rate": parsed_count / total,
        "mae_kcal_per_mol": sum_absolute_error / total if complete else None,
        "rmse_kcal_per_mol": math.sqrt(sum_squared_error / total)
        if complete
        else None,
        "parsed_subset_mae_kcal_per_mol": (
            sum_absolute_error / parsed_count if parsed_count else None
        ),
    }


def main() -> None:
    args = parse_arguments()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least one")
    if args.save_progress_every < 1:
        raise ValueError("--save-progress-every must be at least one")

    rows = load_evaluation_rows(args.dataset, args.split)
    if args.max_examples is not None:
        if args.max_examples < 1:
            raise ValueError("--max-examples must be positive")
        rows = rows.select(range(min(len(rows), args.max_examples)))
    if len(rows) == 0:
        raise ValueError(f"No evaluation examples found for split {args.split!r}")

    model, processor, device = load_model(args.model)
    result = {
        "model": args.model,
        "dataset": args.dataset,
        "split": args.split,
        **score(
            model,
            processor,
            rows,
            args.batch_size,
            device,
            progress_file=args.progress_file,
            save_progress_every=args.save_progress_every,
            model_reference=args.model,
            dataset_reference=args.dataset,
            split=args.split,
        ),
    }
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
