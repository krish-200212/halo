#!/usr/bin/env bash
set -euo pipefail

: "${HF_TOKEN:?HF_TOKEN must be configured as the Baseten secret hf_access_token}"

PROGRESS_FILE=/outputs/checkpoint_20000_progress.json
METRICS_FILE=/outputs/checkpoint_20000_metrics.json
REMOTE_PROGRESS=hf://buckets/ponnamudi/jobs-artifacts/checkpoint_20000_progress.json
REMOTE_METRICS=hf://buckets/ponnamudi/jobs-artifacts/checkpoint_20000_metrics.json
MODEL_DIR=/mnt/outputs/gemma4-e2b-spice-lora-20k/checkpoint-20000
DATA_FILE=/mnt/dataset/prepared/spice-2.0.1-energy-full/evaluation/test.jsonl

python -m pip install --no-cache-dir \
  'transformers>=5.24.1,<5.25.0' \
  'datasets>=5.0.1,<6.0.0' \
  'huggingface_hub>=1.0.0,<2.0.0' \
  'peft>=0.22.0,<0.23.0' \
  'accelerate>=1.11.0,<1.12.0'

mkdir -p "$MODEL_DIR" "$(dirname "$DATA_FILE")" /outputs
hf cp hf://buckets/ponnamudi/halo-outputs/gemma4-e2b-spice-lora-20k/checkpoint-20000/adapter_config.json "$MODEL_DIR/adapter_config.json"
hf cp hf://buckets/ponnamudi/halo-outputs/gemma4-e2b-spice-lora-20k/checkpoint-20000/adapter_model.safetensors "$MODEL_DIR/adapter_model.safetensors"
hf download ponnamudi/spice-energy-full --type dataset --revision 380f2a7b46d873a5a854437ad763ab8ea5893e70 --local-dir /mnt/dataset prepared/spice-2.0.1-energy-full/evaluation/test.jsonl
hf cp "$REMOTE_PROGRESS" "$PROGRESS_FILE"

export HF_PROGRESS_URI="$REMOTE_PROGRESS"
python -u score_spice_energy.py \
  --model "$MODEL_DIR" \
  --dataset "$DATA_FILE" \
  --split test \
  --batch-size 16 \
  --progress-file "$PROGRESS_FILE" \
  --save-progress-every 25 \
  --output "$METRICS_FILE" \
  2> /outputs/evaluation.stderr.log | tee /outputs/evaluation.stdout.log
hf cp "$PROGRESS_FILE" "$REMOTE_PROGRESS"
hf cp "$METRICS_FILE" "$REMOTE_METRICS"
