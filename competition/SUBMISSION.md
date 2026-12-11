# Submission

## Track

- Track: ft-gemma
- Model: google/gemma-4-E2B-it
- Category (optimization tracks): none
- Reference row (optimization tracks): none
- Best-use tracks: modal
- Team lead: @krish-200212
- Branch of the public fork that holds the final code: work

## What changed and why

We fine-tuned `google/gemma-4-E2B-it` using Halo 1.3.0 Supervised Fine-Tuning (SFT) with LoRA (`r=32`, `alpha=64`, `q_proj/k_proj/v_proj/o_proj`, `eager` attention) on the SPICE 2.0.1 quantum chemistry dataset (`ponnamudi/spice-energy-full`) to predict molecular formation energies in Hartree from 3D atomic coordinates. Molecules are grouped by `(smiles, atomic_numbers)` and deterministically partitioned 80/10/10 at the molecule level (`seed=20261206`) so no conformer of any validation or test molecule appears in training. Training for 20,000 steps (effective batch size 16, cosine LR `1.0e-4`) reduced training loss from `3.650` to `1.121` and achieved a **187.1× reduction in MAE** and **181.1× reduction in RMSE** across all 194,350 held-out unseen-molecule test conformers.

## Result

- Metric: `parsed_subset_mae_kcal_per_mol` (`kcal/mol`, deterministic greedy decoding `do_sample=False`, `max_new_tokens=16`, `eager` attention, `seed=20261206`, full 194,350-example held-out test split of `ponnamudi/spice-energy-full` rev `380f2a7b46d873a5a854437ad763ab8ea5893e70`)
- SPICE 2.0.1 test parsed-subset MAE (kcal/mol): baseline `7,612.5097` → fine-tuned `40.6844` (**187.1× improvement / 99.47% error reduction**; earlier RTX 6000 PRO bf16 baseline was `7,292.4389`)
- SPICE 2.0.1 test parsed-subset RMSE (kcal/mol): baseline `10,584.5377` → fine-tuned `58.4421` (**181.1× improvement / 99.45% error reduction**)
- SPICE 2.0.1 test parse rate: baseline `0.9299` (`180,734 / 194,350`) → fine-tuned `1.0000` (`194,350 / 194,350`)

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

- Specialized 3D equivariant ML interatomic potentials (e.g., MACE-OFF23/24, AIMNet2) achieve ~0.5–1.5 kcal/mol MAE by explicitly encoding $E(3)$ symmetry; this work measures how far a 2B general-purpose text LLM can be pushed on raw 3D coordinates via Halo LoRA SFT.
- Trained for 20,000 steps (~0.198 epoch / 320,000 conformers) under compute budget constraints.
- Gemma-4-E2B requires `attn_implementation: eager` because its audio tower does not support SDPA.

## Acknowledgment

- Rules read and accepted by: @krish-200212, 2026-12-06
