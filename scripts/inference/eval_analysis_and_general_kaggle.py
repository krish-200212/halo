"""SPICE 2.0.1 detailed error analysis + General-Capability Regression Check on Kaggle T4.

Runs in ~15-20 minutes on a single Kaggle T4 (or T4 x2) and uploads:
  hf://buckets/ponnamudi/jobs-artifacts/spice_error_analysis_and_general_check.json

Part A: Evaluates both baseline (google/gemma-4-E2B-it) and fine-tuned
        (ponnamudi/gemma-spice-energy) on 2,000 evenly spaced unseen-molecule
        test conformers from ponnamudi/spice-energy-full (rev 380f2a7b...).
        Records per-molecule predictions, atom counts, percentiles, R^2, and
        MAE/RMSE by molecule-size bucket.

Part B: Evaluates both models on a 40-item verifiable general capability suite
        (Math, General Knowledge, Instruction Following, Chemistry QA) to verify
        no catastrophic forgetting from Halo LoRA SFT.
"""

import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

HARTREE_TO_KCAL_PER_MOL = 627.509474
NUMBER_PATTERN = re.compile(
    r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)
ATOM_LINE_PATTERN = re.compile(r"Atomic numbers:\s*([0-9 ]+)")

BASE_MODEL_ID = "google/gemma-4-E2B-it"
ADAPTER_REPO = "ponnamudi/gemma-spice-energy"
DATASET_REPO = "ponnamudi/spice-energy-full"
DATASET_REVISION = "380f2a7b46d873a5a854437ad763ab8ea5893e70"
TEST_FILENAME = "prepared/spice-2.0.1-energy-full/evaluation/test.jsonl"
REMOTE_OUT = "hf://buckets/ponnamudi/jobs-artifacts/spice_error_analysis_and_general_check.json"

WORK_DIR = Path.cwd() / "spice_analysis"
WORK_DIR.mkdir(parents=True, exist_ok=True)


# 40 verifiable general-capability prompts (10 per category)
GENERAL_BENCHMARK = [
    # --- Math (10) ---
    {"category": "math", "prompt": "What is 17 * 24? Reply with only the integer.", "answer": "408", "mode": "contains_num"},
    {"category": "math", "prompt": "What is 144 / 12 + 35? Reply with only the integer.", "answer": "47", "mode": "contains_num"},
    {"category": "math", "prompt": "A train travels 90 km in 1.5 hours. What is its average speed in km/h? Reply with only the number.", "answer": "60", "mode": "contains_num"},
    {"category": "math", "prompt": "Solve for x: 3x + 7 = 28. Reply with only the integer.", "answer": "7", "mode": "contains_num"},
    {"category": "math", "prompt": "What is 15% of 200? Reply with only the integer.", "answer": "30", "mode": "contains_num"},
    {"category": "math", "prompt": "What is the square root of 196? Reply with only the integer.", "answer": "14", "mode": "contains_num"},
    {"category": "math", "prompt": "If a rectangle has length 11 and width 6, what is its perimeter? Reply with only the integer.", "answer": "34", "mode": "contains_num"},
    {"category": "math", "prompt": "What is 2^8? Reply with only the integer.", "answer": "256", "mode": "contains_num"},
    {"category": "math", "prompt": "A shirt costs $80 and is discounted by 25%. What is the sale price in dollars? Reply with only the number.", "answer": "60", "mode": "contains_num"},
    {"category": "math", "prompt": "What is the sum of the interior angles of a triangle in degrees? Reply with only the integer.", "answer": "180", "mode": "contains_num"},
    # --- General Knowledge (10) ---
    {"category": "knowledge", "prompt": "What is the capital city of Japan? Answer in one word.", "answer": "tokyo", "mode": "contains_ci"},
    {"category": "knowledge", "prompt": "Which planet in our solar system is known as the Red Planet? Answer in one word.", "answer": "mars", "mode": "contains_ci"},
    {"category": "knowledge", "prompt": "Who wrote the play 'Romeo and Juliet'? Give the last name.", "answer": "shakespeare", "mode": "contains_ci"},
    {"category": "knowledge", "prompt": "What is the chemical symbol for gold? Answer with only the symbol.", "answer": "au", "mode": "contains_ci"},
    {"category": "knowledge", "prompt": "In which continent is the Sahara Desert located? Answer in one word.", "answer": "africa", "mode": "contains_ci"},
    {"category": "knowledge", "prompt": "What gas do plants primarily absorb from the atmosphere for photosynthesis? Give its name or formula.", "answer": "carbon dioxide|co2", "mode": "any_ci"},
    {"category": "knowledge", "prompt": "How many chromosomes do typical human body (somatic) cells have? Reply with only the integer.", "answer": "46", "mode": "contains_num"},
    {"category": "knowledge", "prompt": "What is the largest ocean on Earth? Answer in one word.", "answer": "pacific", "mode": "contains_ci"},
    {"category": "knowledge", "prompt": "Who developed the theory of general relativity? Give the last name.", "answer": "einstein", "mode": "contains_ci"},
    {"category": "knowledge", "prompt": "What is the boiling point of water at standard atmospheric pressure in degrees Celsius? Reply with only the integer.", "answer": "100", "mode": "contains_num"},
    # --- Instruction Following (10) ---
    {"category": "instruction", "prompt": "Respond with the exact word BANANA in all uppercase letters and nothing else.", "answer": "BANANA", "mode": "exact_strip"},
    {"category": "instruction", "prompt": "List exactly 3 primary colors separated by commas on one line.", "answer": "3_commas", "mode": "three_csv"},
    {"category": "instruction", "prompt": "Return valid JSON with a single key 'status' set to 'ok' and nothing else.", "answer": "json_ok", "mode": "json_status_ok"},
    {"category": "instruction", "prompt": "Reply with 'YES' if 9 > 4, otherwise 'NO'. Output only that word.", "answer": "YES", "mode": "exact_strip"},
    {"category": "instruction", "prompt": "Write the reverse of the word 'HELLO' in uppercase only.", "answer": "OLLEH", "mode": "exact_strip"},
    {"category": "instruction", "prompt": "Output the numbers 1, 2, 3, 4, 5 separated by spaces and nothing else.", "answer": "1 2 3 4 5", "mode": "exact_strip"},
    {"category": "instruction", "prompt": "Answer with a single lowercase word: what color is a clear daytime sky?", "answer": "blue", "mode": "exact_strip"},
    {"category": "instruction", "prompt": "Return a JSON array containing the integers 10, 20, and 30.", "answer": "json_arr", "mode": "json_arr_10_20_30"},
    {"category": "instruction", "prompt": "Reply with 'EVEN' if 42 is even, otherwise 'ODD'. Output only that word.", "answer": "EVEN", "mode": "exact_strip"},
    {"category": "instruction", "prompt": "Output only the first letter of the word 'Molecule' in uppercase.", "answer": "M", "mode": "exact_strip"},
    # --- Chemistry & Life Sciences (10) ---
    {"category": "chemistry", "prompt": "What is the atomic number of Carbon? Reply with only the integer.", "answer": "6", "mode": "contains_num"},
    {"category": "chemistry", "prompt": "What is the atomic number of Oxygen? Reply with only the integer.", "answer": "8", "mode": "contains_num"},
    {"category": "chemistry", "prompt": "What is the atomic number of Nitrogen? Reply with only the integer.", "answer": "7", "mode": "contains_num"},
    {"category": "chemistry", "prompt": "What is the molecular formula of water? Reply with only the formula.", "answer": "h2o", "mode": "contains_ci"},
    {"category": "chemistry", "prompt": "What is the molecular formula of methane? Reply with only the formula.", "answer": "ch4", "mode": "contains_ci"},
    {"category": "chemistry", "prompt": "How many valence electrons does a neutral carbon atom have? Reply with only the integer.", "answer": "4", "mode": "contains_num"},
    {"category": "chemistry", "prompt": "What unit of energy is approximately equal to 627.51 kcal/mol in quantum chemistry? Answer in one word.", "answer": "hartree", "mode": "contains_ci"},
    {"category": "chemistry", "prompt": "What is the pH of pure neutral water at 25 degrees Celsius? Reply with only the integer.", "answer": "7", "mode": "contains_num"},
    {"category": "chemistry", "prompt": "Which amino acid has the single-letter code 'G'? Answer in one word.", "answer": "glycine", "mode": "contains_ci"},
    {"category": "chemistry", "prompt": "What type of bond holds two hydrogen atoms together in H2 (ionic or covalent)? Answer in one word.", "answer": "covalent", "mode": "contains_ci"},
]


def get_hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from google.colab import userdata

        token = userdata.get("HF_TOKEN")
        if token:
            os.environ["HF_TOKEN"] = token
            return token
    except Exception:
        pass
    from kaggle_secrets import UserSecretsClient

    token = UserSecretsClient().get_secret("HF_TOKEN")
    os.environ["HF_TOKEN"] = token
    return token


def check_general_answer(resp: str, item: dict) -> bool:
    s = resp.strip()
    mode = item["mode"]
    ans = item["answer"]
    if mode == "contains_num":
        nums = re.findall(r"[-+]?\d+(?:\.\d+)?", s)
        return ans in nums
    if mode == "contains_ci":
        return ans.lower() in s.lower()
    if mode == "any_ci":
        return any(opt.lower() in s.lower() for opt in ans.split("|"))
    if mode == "exact_strip":
        return s.strip(" .\"'`") == ans
    if mode == "three_csv":
        parts = [p.strip() for p in s.splitlines()[0].split(",") if p.strip()]
        return len(parts) == 3
    if mode == "json_status_ok":
        try:
            clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
            obj = json.loads(clean)
            return isinstance(obj, dict) and obj.get("status") == "ok" and len(obj) == 1
        except Exception:
            return False
    if mode == "json_arr_10_20_30":
        try:
            clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
            obj = json.loads(clean)
            return obj == [10, 20, 30]
        except Exception:
            return False
    return False


def generate_batch_safe(model, processor, prompts: list[str], max_new_tokens: int = 16) -> list[str]:
    try:
        inputs = processor(text=prompts, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            out = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        plen = inputs["input_ids"].shape[1]
        decoded = [processor.decode(ids, skip_special_tokens=True) for ids in out[:, plen:]]
        del inputs, out
        return decoded
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        if len(prompts) == 1:
            raise
        mid = len(prompts) // 2
        return generate_batch_safe(model, processor, prompts[:mid], max_new_tokens) + generate_batch_safe(
            model, processor, prompts[mid:], max_new_tokens
        )


def run_model_suite(model, processor, sample_rows: list[dict], label: str) -> dict:
    print(f"\n=== Running {label}: General Benchmark (40 items) ===", flush=True)
    gen_results = []
    cat_counts = {}
    for item in GENERAL_BENCHMARK:
        p = processor.apply_chat_template(
            [{"role": "user", "content": item["prompt"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        resp = generate_batch_safe(model, processor, [p], max_new_tokens=48)[0]
        ok = check_general_answer(resp, item)
        cat = item["category"]
        cat_counts.setdefault(cat, {"correct": 0, "total": 0})
        cat_counts[cat]["total"] += 1
        cat_counts[cat]["correct"] += int(ok)
        gen_results.append(
            {"category": cat, "prompt": item["prompt"], "response": resp.strip(), "correct": ok}
        )
    total_ok = sum(v["correct"] for v in cat_counts.values())
    print(f"[{label}] General score: {total_ok}/{len(GENERAL_BENCHMARK)} | {cat_counts}", flush=True)

    print(f"=== Running {label}: SPICE Stratified Sample ({len(sample_rows)} rows) ===", flush=True)
    t0 = time.time()
    preds = []
    batch_size = 4
    for i in range(0, len(sample_rows), batch_size):
        batch = sample_rows[i : i + batch_size]
        prompts = [
            processor.apply_chat_template(
                r["messages"][:1], tokenize=False, add_generation_prompt=True
            )
            for r in batch
        ]
        resps = generate_batch_safe(model, processor, prompts, max_new_tokens=16)
        for r, resp in zip(batch, resps):
            m = NUMBER_PATTERN.match(resp)
            pred_h = float(m.group(1)) if m else None
            if pred_h is not None and not math.isfinite(pred_h):
                pred_h = None
            target_h = float(r.get("target_energy_hartree", r["messages"][-1]["content"]))
            preds.append(
                {
                    "row_idx": r["_sample_idx"],
                    "num_atoms": r["_num_atoms"],
                    "target_hartree": target_h,
                    "pred_hartree": pred_h,
                    "abs_err_kcal": (
                        abs(pred_h - target_h) * HARTREE_TO_KCAL_PER_MOL
                        if pred_h is not None
                        else None
                    ),
                }
            )
        if (i + batch_size) % 400 == 0 or (i + batch_size) >= len(sample_rows):
            done = min(i + batch_size, len(sample_rows))
            parsed_errs = [p["abs_err_kcal"] for p in preds if p["abs_err_kcal"] is not None]
            mae = sum(parsed_errs) / max(len(parsed_errs), 1)
            print(
                f"[{label}] {done}/{len(sample_rows)} ({time.time()-t0:.0f}s) | "
                f"parsed={len(parsed_errs)}/{done} | MAE={mae:.2f} kcal/mol",
                flush=True,
            )

    return {
        "general_summary": {
            "total_correct": total_ok,
            "total_items": len(GENERAL_BENCHMARK),
            "accuracy": total_ok / len(GENERAL_BENCHMARK),
            "by_category": {
                k: {**v, "accuracy": v["correct"] / v["total"]} for k, v in cat_counts.items()
            },
        },
        "general_details": gen_results,
        "spice_predictions": preds,
    }


def summarize_spice(preds: list[dict]) -> dict:
    valid = [p for p in preds if p["abs_err_kcal"] is not None]
    errs = sorted(p["abs_err_kcal"] for p in valid)
    n = len(valid)

    def pct(q: float) -> float:
        if not errs:
            return float("nan")
        idx = min(len(errs) - 1, int(round(q * (len(errs) - 1))))
        return errs[idx]

    # R^2 in hartree
    ys = [p["target_hartree"] for p in valid]
    ps = [p["pred_hartree"] for p in valid]
    mean_y = sum(ys) / max(n, 1)
    ss_tot = sum((y - mean_y) ** 2 for y in ys)
    ss_res = sum((y - pr) ** 2 for y, pr in zip(ys, ps))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else None

    buckets = [
        ("1-15 atoms", 1, 15),
        ("16-30 atoms", 16, 30),
        ("31-50 atoms", 31, 50),
        ("51+ atoms", 51, 9999),
    ]
    by_size = []
    for name, lo, hi in buckets:
        sub = [p for p in valid if lo <= p["num_atoms"] <= hi]
        if sub:
            s_errs = [p["abs_err_kcal"] for p in sub]
            by_size.append(
                {
                    "bucket": name,
                    "count": len(sub),
                    "mae_kcal": sum(s_errs) / len(s_errs),
                    "rmse_kcal": math.sqrt(sum(e * e for e in s_errs) / len(s_errs)),
                    "median_ae_kcal": sorted(s_errs)[len(s_errs) // 2],
                }
            )

    return {
        "total_sample": len(preds),
        "parsed": n,
        "parse_rate": n / max(len(preds), 1),
        "mae_kcal": sum(errs) / max(n, 1),
        "rmse_kcal": math.sqrt(sum(e * e for e in errs) / max(n, 1)),
        "r2": r2,
        "percentiles_kcal": {
            "p25": pct(0.25),
            "p50": pct(0.50),
            "p75": pct(0.75),
            "p90": pct(0.90),
            "p95": pct(0.95),
            "p99": pct(0.99),
        },
        "within_threshold": {
            "lt_10_kcal": sum(e < 10.0 for e in errs) / max(n, 1),
            "lt_25_kcal": sum(e < 25.0 for e in errs) / max(n, 1),
            "lt_50_kcal": sum(e < 50.0 for e in errs) / max(n, 1),
            "lt_100_kcal": sum(e < 100.0 for e in errs) / max(n, 1),
        },
        "by_molecule_size": by_size,
    }


def main() -> None:
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    hf_token = get_hf_token()

    test_path = hf_hub_download(
        repo_id=DATASET_REPO,
        repo_type="dataset",
        revision=DATASET_REVISION,
        filename=TEST_FILENAME,
        token=hf_token,
    )

    # Deterministically select 2,000 evenly spaced rows across all 194,350 test conformers
    sample_n = 2000
    total_rows = 194350
    step = total_rows / sample_n
    target_indices = {int(i * step) for i in range(sample_n)}
    sample_rows = []
    with open(test_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx in target_indices:
                row = json.loads(line)
                user_text = row["messages"][0]["content"]
                m = ATOM_LINE_PATTERN.search(user_text)
                num_atoms = len(m.group(1).split()) if m else 0
                row["_sample_idx"] = idx
                row["_num_atoms"] = num_atoms
                sample_rows.append(row)
    print(f"Loaded {len(sample_rows)} stratified test molecules for analysis.", flush=True)

    processor = AutoProcessor.from_pretrained(BASE_MODEL_ID, token=hf_token)
    if processor.tokenizer.pad_token_id is None:
        processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    processor.tokenizer.padding_side = "left"
    model_cfg = AutoConfig.from_pretrained(BASE_MODEL_ID, token=hf_token)

    # 1. Baseline model
    base_model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL_ID,
        config=model_cfg,
        dtype=torch.float16,
        attn_implementation="eager",
        token=hf_token,
    ).to("cuda").eval()
    base_out = run_model_suite(base_model, processor, sample_rows, "baseline")

    # 2. Fine-tuned model (load LoRA onto same base weights & merge)
    ft_model = PeftModel.from_pretrained(base_model, ADAPTER_REPO, token=hf_token)
    ft_model = ft_model.merge_and_unload().to("cuda").eval()
    ft_out = run_model_suite(ft_model, processor, sample_rows, "finetuned")

    # Save compact scatter sample (300 evenly spaced points for clean plotting)
    scatter_points = []
    for k in range(0, len(sample_rows), max(1, len(sample_rows) // 300)):
        bp = base_out["spice_predictions"][k]
        fp = ft_out["spice_predictions"][k]
        scatter_points.append(
            {
                "row_idx": fp["row_idx"],
                "num_atoms": fp["num_atoms"],
                "target_hartree": round(fp["target_hartree"], 5),
                "ft_pred_hartree": round(fp["pred_hartree"], 5) if fp["pred_hartree"] is not None else None,
                "ft_abs_err_kcal": round(fp["abs_err_kcal"], 3) if fp["abs_err_kcal"] is not None else None,
                "base_abs_err_kcal": round(bp["abs_err_kcal"], 3) if bp["abs_err_kcal"] is not None else None,
            }
        )

    report = {
        "dataset": DATASET_REPO,
        "dataset_revision": DATASET_REVISION,
        "sample_size": len(sample_rows),
        "baseline": {
            "general": base_out["general_summary"],
            "spice_sample": summarize_spice(base_out["spice_predictions"]),
        },
        "finetuned": {
            "general": ft_out["general_summary"],
            "spice_sample": summarize_spice(ft_out["spice_predictions"]),
        },
        "scatter_points": scatter_points,
        "general_comparison_details": [
            {
                "category": b["category"],
                "prompt": b["prompt"],
                "base_correct": b["correct"],
                "ft_correct": f["correct"],
                "base_resp": b["response"][:80],
                "ft_resp": f["response"][:80],
            }
            for b, f in zip(base_out["general_details"], ft_out["general_details"])
        ],
    }

    out_file = WORK_DIR / "spice_error_analysis_and_general_check.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "baseline_general": report["baseline"]["general"],
                "finetuned_general": report["finetuned"]["general"],
                "baseline_spice": report["baseline"]["spice_sample"],
                "finetuned_spice": report["finetuned"]["spice_sample"],
            },
            indent=2,
        ),
        flush=True,
    )
    subprocess.run(["hf", "cp", str(out_file), REMOTE_OUT], check=True)
    print(f"Uploaded analysis report to {REMOTE_OUT}", flush=True)


if __name__ == "__main__":
    main()
