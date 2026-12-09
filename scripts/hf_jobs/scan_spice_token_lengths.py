import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from transformers import AutoConfig, AutoProcessor, GenerationConfig

from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.turn_markers import reject_unusable_response_marker, resolve_eos_token_ids


MODEL_ID = "google/gemma-4-E2B-it"
ASSISTANT_TEMPLATE = "<|turn>model\n"
SPLITS = {
    "train": Path("training/train.jsonl"),
    "validation": Path("training/validation.jsonl"),
    "test": Path("evaluation/test.jsonl"),
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure Gemma 4 chat-token lengths using Halo's SFT row renderer."
    )
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument(
        "--limit-per-split",
        type=int,
        help="Optional per-split cap for a short validation run",
    )
    parser.add_argument("--progress-every", type=int, default=50000)
    return parser.parse_args()


def percentile(sorted_lengths: list[int], fraction: float) -> int:
    index = math.ceil(fraction * (len(sorted_lengths) - 1))
    return sorted_lengths[index]


def scan_split(
    split: str,
    path: Path,
    tokenizer: Any,
    eos_token_ids: frozenset[int],
    max_length: int,
    limit: int | None,
    progress_every: int,
) -> dict[str, Any]:
    lengths = []
    started = time.monotonic()
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if limit is not None and len(lengths) >= limit:
                break
            row = json.loads(line)
            if not isinstance(row.get("messages"), list):
                raise ValueError(f"{path}:{line_number} has no messages list")
            tokenized = tokenize_training_row(
                row,
                tokenizer,
                eos_token_ids,
                conversation_field="messages",
                system_prompt=None,
                model_supports_system_role=True,
                interleaved_thinking=False,
                tools_field=None,
                reasoning_effort_field=None,
            )
            lengths.append(len(tokenized["input_ids"]))
            if progress_every > 0 and len(lengths) % progress_every == 0:
                elapsed = time.monotonic() - started
                print(
                    f"{split}: scanned {len(lengths):,} rows in {elapsed:.0f}s",
                    flush=True,
                )

    if not lengths:
        raise ValueError(f"No rows found in {path}")

    ordered = sorted(lengths)
    token_sum = sum(lengths)
    count_over_limit = sum(length > max_length for length in lengths)
    return {
        "rows_scanned": len(lengths),
        "total_tokens": token_sum,
        "mean_tokens": token_sum / len(lengths),
        "max_tokens": ordered[-1],
        "rows_over_max_length": count_over_limit,
        "over_max_length_fraction": count_over_limit / len(lengths),
        "percentiles": {
            "p50": percentile(ordered, 0.50),
            "p90": percentile(ordered, 0.90),
            "p95": percentile(ordered, 0.95),
            "p99": percentile(ordered, 0.99),
            "p99_9": percentile(ordered, 0.999),
        },
        "elapsed_seconds": time.monotonic() - started,
    }


def main() -> None:
    args = parse_arguments()
    if args.max_length < 1:
        raise ValueError("--max-length must be positive")
    if args.limit_per_split is not None and args.limit_per_split < 1:
        raise ValueError("--limit-per-split must be positive")
    if args.progress_every < 0:
        raise ValueError("--progress-every cannot be negative")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    tokenizer = processor.tokenizer
    reject_unusable_response_marker(
        tokenizer,
        ASSISTANT_TEMPLATE,
        train_on_completions_only=True,
        subject="SPICE energy length scan",
    )
    model_config = AutoConfig.from_pretrained(MODEL_ID)
    generation_config = GenerationConfig.from_pretrained(MODEL_ID)
    eos_token_ids = resolve_eos_token_ids(tokenizer, model_config, generation_config)

    results = {}
    for split, relative_path in SPLITS.items():
        path = args.dataset_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Dataset split does not exist: {path}")
        results[split] = scan_split(
            split,
            path,
            tokenizer,
            eos_token_ids,
            args.max_length,
            args.limit_per_split,
            args.progress_every,
        )

    print(
        json.dumps(
            {
                "model": MODEL_ID,
                "assistant_message_template": ASSISTANT_TEMPLATE,
                "max_length": args.max_length,
                "splits": results,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
