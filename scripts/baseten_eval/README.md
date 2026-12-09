# Baseten SPICE evaluation

This Baseten Training Job runs the existing Gemma/SPICE evaluator on one A100. It downloads the 20,000-step adapter and held-out test JSONL from Hugging Face from inside the remote job, resumes from `checkpoint_20000_progress.json`, and periodically syncs progress back to `ponnamudi/jobs-artifacts`.

## Required account setup

1. Install the official Baseten CLI and authenticate (`baseten auth login`). Training Jobs must be enabled for the Baseten organization.
2. In Baseten workspace settings, create a secret named `hf_access_token`. It must be a Hugging Face token that can read the Gemma model and read/write the two private Hugging Face buckets (`ponnamudi/halo-outputs` and `ponnamudi/jobs-artifacts`). Do not put either token in this project or share it in chat.
3. From this directory, submit with `baseten train push --config config.py --job-name gemma-spice-eval-20k`.

The job writes progress to the HF bucket every 30 seconds. Final metrics are uploaded as `checkpoint_20000_metrics.json`. The scorer uses the same model, dataset, split, and batch-size signature as the saved HF progress state so it can continue from its cursor.

## Monitoring

Use `baseten train job list --project gemma-spice-energy-evaluation`, then `baseten train job logs --job-id <job-id> --tail` and `baseten train job describe --job-id <job-id>`.