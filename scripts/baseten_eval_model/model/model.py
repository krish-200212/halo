import json
import math
import os
import re
import time
from typing import Any

import torch
from huggingface_hub import hf_hub_download
from peft import PeftConfig, PeftModel
from transformers import AutoConfig, AutoModelForImageTextToText, AutoProcessor

HARTREE_TO_KCAL_PER_MOL = 627.509474
NUMBER_PATTERN = re.compile(
    r"^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)"
)

ADAPTER_REPO = "ponnamudi/gemma-spice-energy"
DATASET_REPO = "ponnamudi/spice-energy-full"
DATASET_REVISION = "380f2a7b46d873a5a854437ad763ab8ea5893e70"
TEST_FILENAME = "prepared/spice-2.0.1-energy-full/evaluation/test.jsonl"


class Model:
    def __init__(self, **kwargs):
        self._secrets = kwargs.get("secrets", {})
        self.model = None
        self.processor = None
        self.rows: list[dict[str, Any]] = []

    def load(self):
        hf_token = self._secrets.get("hf_access_token")
        if hf_token:
            os.environ["HF_TOKEN"] = hf_token

        adapter_cfg = PeftConfig.from_pretrained(ADAPTER_REPO, token=hf_token)
        base_model_id = adapter_cfg.base_model_name_or_path

        self.processor = AutoProcessor.from_pretrained(base_model_id, token=hf_token)
        model_cfg = AutoConfig.from_pretrained(base_model_id, token=hf_token)
        base_model = AutoModelForImageTextToText.from_pretrained(
            base_model_id,
            config=model_cfg,
            dtype=torch.bfloat16,
            attn_implementation="eager",
            token=hf_token,
        )
        peft_model = PeftModel.from_pretrained(base_model, ADAPTER_REPO, token=hf_token)
        self.model = peft_model.merge_and_unload().to("cuda")
        self.model.eval()

        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token_id = self.processor.tokenizer.eos_token_id
        self.processor.tokenizer.padding_side = "left"

        local_test_path = hf_hub_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            revision=DATASET_REVISION,
            filename=TEST_FILENAME,
            token=hf_token,
        )
        with open(local_test_path, "r", encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f]

    def predict(self, model_input: dict[str, Any]) -> dict[str, Any]:
        if "start_idx" in model_input:
            start_idx = int(model_input["start_idx"])
            end_idx = min(int(model_input["end_idx"]), len(self.rows))
            batch_size = int(model_input.get("batch_size", 32))
            return self._score_range(start_idx, end_idx, batch_size)

        if "info" in model_input:
            return {
                "adapter_repo": ADAPTER_REPO,
                "dataset_repo": DATASET_REPO,
                "dataset_revision": DATASET_REVISION,
                "total_test_rows": len(self.rows),
            }

        prompts_in = model_input.get("prompts")
        if prompts_in is None and "prompt" in model_input:
            prompts_in = [model_input["prompt"]]
        if not prompts_in:
            return {"error": "Provide 'start_idx'/'end_idx', 'prompt', 'prompts', or 'info'"}

        templated = [
            self.processor.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in prompts_in
        ]
        inputs = self.processor(text=templated, return_tensors="pt", padding=True).to("cuda")
        with torch.inference_mode():
            generated_ids = self.model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=16,
            )
        prompt_len = inputs["input_ids"].shape[1]
        outputs = []
        for out_ids in generated_ids[:, prompt_len:]:
            text = self.processor.decode(out_ids, skip_special_tokens=True)
            match = NUMBER_PATTERN.match(text)
            val = float(match.group(1)) if match else None
            outputs.append(
                {
                    "raw": text.strip(),
                    "energy_hartree": val,
                    "energy_kcal_per_mol": val * HARTREE_TO_KCAL_PER_MOL if val is not None else None,
                }
            )
        return {"predictions": outputs}

    def _score_range(self, start_idx: int, end_idx: int, batch_size: int) -> dict[str, Any]:
        t0 = time.time()
        parsed_count = 0
        sum_abs_err = 0.0
        sum_sq_err = 0.0
        total = max(0, end_idx - start_idx)

        for b_start in range(start_idx, end_idx, batch_size):
            b_end = min(b_start + batch_size, end_idx)
            batch = self.rows[b_start:b_end]
            prompts = [
                self.processor.apply_chat_template(
                    row["messages"][:1],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for row in batch
            ]
            inputs = self.processor(text=prompts, return_tensors="pt", padding=True).to("cuda")
            with torch.inference_mode():
                generated_ids = self.model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=16,
                )
            prompt_len = inputs["input_ids"].shape[1]
            for row, out_ids in zip(batch, generated_ids[:, prompt_len:]):
                response = self.processor.decode(out_ids, skip_special_tokens=True)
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

        elapsed = time.time() - t0
        return {
            "start_idx": start_idx,
            "end_idx": end_idx,
            "examples": total,
            "valid_numeric_predictions": parsed_count,
            "sum_absolute_error": sum_abs_err,
            "sum_squared_error": sum_sq_err,
            "elapsed_sec": elapsed,
        }
