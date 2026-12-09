"""Resumable parallel client for scoring SPICE 2.0.1 test split via Baseten deployment."""

import argparse
import concurrent.futures
import json
import math
import subprocess
import time
from pathlib import Path

TOTAL_EXAMPLES = 194350
REMOTE_METRICS_URI = (
    "hf://buckets/ponnamudi/jobs-artifacts/checkpoint_20000_metrics.json"
)
REMOTE_PROGRESS_URI = (
    "hf://buckets/ponnamudi/jobs-artifacts/checkpoint_20000_progress.json"
)


def call_baseten_chunk(
    baseten_exe: str,
    model_name: str,
    start_idx: int,
    end_idx: int,
    batch_size: int,
) -> dict:
    payload = json.dumps(
        {"start_idx": start_idx, "end_idx": end_idx, "batch_size": batch_size}
    )
    proc = subprocess.run(
        [
            baseten_exe,
            "model",
            "predict",
            "--model-name",
            model_name,
            "--environment",
            "production",
            "--data",
            payload,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseten-exe", default="baseten")
    parser.add_argument("--hf-exe", default="hf")
    parser.add_argument("--model-name", default="gemma-spice-energy-eval")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--state-file",
        type=Path,
        default=Path("baseten_eval_chunks_state.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoint_20000_metrics.json"),
    )
    args = parser.parse_args()

    completed_chunks: dict[str, dict] = {}
    if args.state_file.is_file():
        completed_chunks = json.loads(args.state_file.read_text(encoding="utf-8"))

    chunks = [
        (s, min(s + args.chunk_size, TOTAL_EXAMPLES))
        for s in range(0, TOTAL_EXAMPLES, args.chunk_size)
    ]
    pending = [c for c in chunks if f"{c[0]}:{c[1]}" not in completed_chunks]
    print(
        f"Total chunks: {len(chunks)}, already done: {len(completed_chunks)}, pending: {len(pending)}",
        flush=True,
    )

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {
            pool.submit(
                call_baseten_chunk,
                args.baseten_exe,
                args.model_name,
                s,
                e,
                args.batch_size,
            ): (s, e)
            for s, e in pending
        }
        for fut in concurrent.futures.as_completed(future_map):
            s, e = future_map[fut]
            res = fut.result()
            completed_chunks[f"{s}:{e}"] = res
            args.state_file.write_text(
                json.dumps(completed_chunks, indent=2), encoding="utf-8"
            )
            done_ex = sum(int(v["examples"]) for v in completed_chunks.values())
            done_parsed = sum(
                int(v["valid_numeric_predictions"]) for v in completed_chunks.values()
            )
            done_abs = sum(
                float(v["sum_absolute_error"]) for v in completed_chunks.values()
            )
            mae = done_abs / done_parsed if done_parsed else float("nan")
            elapsed = time.time() - t0
            print(
                f"Chunk [{s}:{e}] done | total {done_ex}/{TOTAL_EXAMPLES} "
                f"({100.0 * done_ex / TOTAL_EXAMPLES:.1f}%) | "
                f"parsed={done_parsed}/{done_ex} | MAE={mae:.2f} kcal/mol | "
                f"elapsed={elapsed:.0f}s",
                flush=True,
            )

    total_ex = sum(int(v["examples"]) for v in completed_chunks.values())
    total_parsed = sum(
        int(v["valid_numeric_predictions"]) for v in completed_chunks.values()
    )
    total_abs = sum(float(v["sum_absolute_error"]) for v in completed_chunks.values())
    total_sq = sum(float(v["sum_squared_error"]) for v in completed_chunks.values())
    complete = total_parsed == total_ex

    metrics = {
        "model": "ponnamudi/gemma-spice-energy",
        "base_model": "google/gemma-4-E2B-it",
        "dataset": "ponnamudi/spice-energy-full",
        "dataset_revision": "380f2a7b46d873a5a854437ad763ab8ea5893e70",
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
    }
    args.output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print("FINAL METRICS:\n" + json.dumps(metrics, indent=2), flush=True)
    subprocess.run(
        [args.hf_exe, "cp", str(args.output), REMOTE_METRICS_URI], check=True
    )
    print(f"Uploaded final metrics to {REMOTE_METRICS_URI}", flush=True)


if __name__ == "__main__":
    main()
