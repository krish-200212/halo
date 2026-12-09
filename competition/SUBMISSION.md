# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-E2B-it
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal, baseten
- Team lead: @krish-200212
- Branch of the public fork that holds the final code: work

## What changed and why

We fine-tuned `google/gemma-4-E2B-it` using Halo 1.3.0 Supervised Fine-Tuning (SFT) with LoRA (`r=32`, `alpha=64`, `q_proj/k_proj/v_proj/o_proj`, `eager` attention) on the SPICE 2.0.1 quantum chemistry dataset (`ponnamudi/spice-energy-full`) to predict molecular formation energies in Hartree from 3D atomic coordinates. Molecules are grouped by `(smiles, atomic_numbers)` and deterministically partitioned 80/10/10 at the molecule level (`seed=20261206`) so no conformer of any validation or test molecule appears in training. Training for 20,000 steps (effective batch size 16, cosine LR `1.0e-4`) reduced training loss from `3.650` to `1.121` and dramatically improved numeric energy prediction over the zero-shot baseline.

## Result

- Metric: `parsed_subset_mae_kcal_per_mol` (`kcal/mol`, deterministic greedy decoding `do_sample=False`, `max_new_tokens=16`, `bf16`, `eager` attention, `seed=20261206`)
- Baseline (`google/gemma-4-E2B-it`, full 194,350-example test split): `7,292.4389 kcal/mol` parsed-subset MAE, `92.9437%` parse rate (`180,636 / 194,350` valid numeric predictions)
- Fine-tuned (`ponnamudi/gemma-spice-energy`, 20,000-step LoRA adapter): **pending full 194,350-example evaluation** (partial resumable cursor at `11,200 / 194,350` examples recorded `41.48 kcal/mol` MAE, `65.32 kcal/mol` RMSE, `100.00%` parse rate — not yet entered in `result.value` until full split completes).

## How to reproduce

```bash
python scripts/inference/score_spice_energy.py --model ponnamudi/gemma-spice-energy --dataset ponnamudi/spice-energy-full --split test --batch-size 16 --output /tmp/finetuned_metrics.json
```

Training recipe: `examples/sft/gemma4/gemma4-e2b-spice-lora-20k.yaml` (`python -m halo.cli launch sft examples/sft/gemma4/gemma4-e2b-spice-lora-20k.yaml`). Requires 1 GPU (`RTX 6000 PRO` or `H100`).

## What it builds on

- Halo 1.3.0: https://github.com/whitecircle/halo
- Gemma-4-E2B-it: https://huggingface.co/google/gemma-4-E2B-it
- SPICE 2.0.1 dataset: https://doi.org/10.5281/zenodo.10975225

## Limits

- Trained for 20,000 steps (~0.198 epoch / 320,000 conformers) under compute budget constraints.
- Gemma-4-E2B requires `attn_implementation: eager` because its audio tower does not support SDPA.
- Full held-out test set has 194,350 conformers and requires several GPU-hours for single-GPU scoring.

## Acknowledgment

- Rules read and accepted by: @krish-200212, 2026-12-06
