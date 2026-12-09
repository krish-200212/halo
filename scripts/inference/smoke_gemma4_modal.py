import json
import math
import re
from pathlib import Path

import modal


MODEL_ID = "google/gemma-4-E2B-it"
DATA_DIRECTORY = Path("/mnt/spice/prepared/spice-2.0.1-energy-full")
VALIDATION_PATH = DATA_DIRECTORY / "training" / "validation.jsonl"
RESULT_PATH = Path("/mnt/spice/evaluations/gemma4-e2b-validation-pilot.json")
TOKEN_LENGTH_RESULT_PATH = Path("/mnt/spice/evaluations/gemma4-e2b-token-lengths.json")
MAX_SEQUENCE_LENGTH = 4096
SAMPLE_COUNT = 32
HARTREE_TO_KCAL_PER_MOL = 627.509474
NUMBER_PATTERN = re.compile(
    r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)

app = modal.App("halo-gemma4-readiness")
volume = modal.Volume.from_name("halo-spice-data", create_if_missing=False, version=2)
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0")
    .entrypoint([])
    .env({"HF_HOME": "/mnt/spice/hf"})
)


@app.function(
    image=image,
    cpu=4,
    memory=16384,
    volumes={"/mnt/spice": volume},
    timeout=2 * 60 * 60,
)
def measure_sequence_lengths() -> dict[str, object]:
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    split_paths = {
        "train": DATA_DIRECTORY / "training" / "train.jsonl",
        "validation": VALIDATION_PATH,
        "test": DATA_DIRECTORY / "evaluation" / "test.jsonl",
    }
    summary: dict[str, object] = {
        "model": MODEL_ID,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "splits": {},
    }
    for split_name, path in split_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Dataset split does not exist: {path}")
        example_count = 0
        oversized_count = 0
        longest_sequence = 0
        with path.open(encoding="utf-8") as split_file:
            for line_number, line in enumerate(split_file, start=1):
                row = json.loads(line)
                token_ids = processor.apply_chat_template(
                    row["messages"],
                    tokenize=True,
                    add_generation_prompt=False,
                )
                sequence_length = len(token_ids)
                if sequence_length > MAX_SEQUENCE_LENGTH:
                    oversized_count += 1
                longest_sequence = max(longest_sequence, sequence_length)
                example_count += 1

        summary["splits"][split_name] = {
            "examples": example_count,
            "longest_sequence": longest_sequence,
            "over_max_length": oversized_count,
        }

    TOKEN_LENGTH_RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_LENGTH_RESULT_PATH.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    volume.commit()
    print(json.dumps(summary, indent=2))
    return summary


@app.function(
    image=image,
    gpu="H100",
    cpu=4,
    memory=24576,
    volumes={"/mnt/spice": volume},
    timeout=30 * 60,
)
def score_base_model() -> dict[str, object]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available():
        raise RuntimeError("The readiness function requires its requested CUDA GPU")

    rows = [
        json.loads(line)
        for line in VALIDATION_PATH.read_text(encoding="utf-8").splitlines()
    ][:SAMPLE_COUNT]
    if not rows:
        raise ValueError(f"No validation rows found in {VALIDATION_PATH}")

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to("cuda")
    model.eval()

    absolute_errors = []
    squared_errors = []
    parsed_count = 0
    for row in rows:
        messages = row["messages"]
        prompt = processor.apply_chat_template(
            messages[:1],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = processor(text=prompt, return_tensors="pt").to("cuda")
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=16,
            )
        response_ids = generated_ids[0, inputs["input_ids"].shape[1] :]
        response = processor.decode(response_ids, skip_special_tokens=True)
        match = NUMBER_PATTERN.match(response)
        if match is None:
            continue

        prediction = float(match.group(1))
        target = float(row["messages"][-1]["content"])
        if not math.isfinite(prediction):
            continue
        error = (prediction - target) * HARTREE_TO_KCAL_PER_MOL
        absolute_errors.append(abs(error))
        squared_errors.append(error * error)
        parsed_count += 1

    summary: dict[str, object] = {
        "model": MODEL_ID,
        "split": "validation",
        "examples": len(rows),
        "parsed_numeric_outputs": parsed_count,
        "parse_rate": parsed_count / len(rows),
        "mae_kcal_per_mol": (
            sum(absolute_errors) / parsed_count if parsed_count else None
        ),
        "rmse_kcal_per_mol": (
            math.sqrt(sum(squared_errors) / parsed_count) if parsed_count else None
        ),
        "note": "32-row pre-training readiness pilot; not a competition result",
    }

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(json.dumps(summary, indent=2))
    return summary


@app.local_entrypoint()
def main() -> None:
    score_base_model.remote()
