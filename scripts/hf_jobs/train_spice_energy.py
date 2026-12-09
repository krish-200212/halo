#!/usr/bin/env python
"""Run Halo SFT in an HF Job and upload the adapter to a private model repo."""

import argparse
import json
import os
import sys
import io
import subprocess
from pathlib import Path

# Fix encoding issues at the very beginning
os.environ['PYTHONIOENCODING'] = 'utf-8'
os.environ['DATASETS_DISABLE_PROGRESS_BAR'] = 'true'
os.environ['HF_DATASETS_DISABLE_PROGRESS_BAR'] = 'true'
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import yaml
from huggingface_hub import HfApi
from datasets import load_dataset as hf_load_dataset
from pathlib import Path as PathLib
import importlib

# Monkey patch halo's load_dataset_from_source to handle directories with JSONL files
def patch_halo_loading():
    try:
        from halo.data.sources import loading
        original_load_dataset_from_source = loading.load_dataset_from_source
        
        def patched_load_dataset_from_source(path, *, split=None, config=None):
            # If path is a directory and doesn't end with known extensions, try loading as JSONL
            if not any(path.endswith(ext) for ext in ['.jsonl', '.json', '.parquet', '.arrow', '.csv']):
                # Check if it's a directory with JSONL files
                path_obj = PathLib(path)
                if path_obj.is_dir():
                    jsonl_files = list(path_obj.glob('*.jsonl'))
                    if jsonl_files:
                        # Try to load as a directory with JSONL files
                        try:
                            return hf_load_dataset(path, keep_in_memory=False)
                        except Exception:
                            pass
            # Fall back to original function
            return original_load_dataset_from_source(path, split=split, config=config)
        
        loading.load_dataset_from_source = patched_load_dataset_from_source
        print("Successfully patched halo loading function", flush=True)
    except Exception as e:
        print(f"Failed to patch halo loading: {e}", flush=True)

# Apply the patch
patch_halo_loading()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Gemma on SPICE with Halo and save the adapter privately."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-repo", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("The HF Job must receive HF_TOKEN as a secret")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dataset_directory = Path(config["dataset"])
    
    # Check if this is a prepared HuggingFace dataset (has dataset_dict.json)
    is_prepared_dataset = (dataset_directory / "dataset_dict.json").is_file()
    
    if is_prepared_dataset:
        # For prepared datasets, skip the manifest and file validation
        # Just verify the dataset can be loaded
        from datasets import load_from_disk
        try:
            ds = load_from_disk(str(dataset_directory))
            train_examples = len(ds.get("train", []))
            validation_examples = len(ds.get("validation", []))
            test_examples = len(ds.get("test", []))
            print(
                f"Loaded prepared dataset: train={train_examples:,}, validation={validation_examples:,}, "
                f"test={test_examples:,} examples",
                flush=True,
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load prepared dataset: {e}")
    else:
        # Original validation for raw JSONL files
        manifest_path = dataset_directory.parent / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Full-corpus manifest is missing: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("selection") != "all eligible molecules and conformers; no size caps":
            raise ValueError("The mounted SPICE dataset is not the uncapped full-corpus preparation")
        if any(
            manifest.get(limit) is not None
            for limit in ("max_molecules", "max_conformers_per_molecule", "max_atoms")
        ):
            raise ValueError("The mounted SPICE manifest declares a dataset cap")

        split_paths = {
            "train": dataset_directory / "train.jsonl",
            "validation": dataset_directory / "validation.jsonl",
            "test": dataset_directory.parent / "evaluation" / "test.jsonl",
        }
        for split_name, split_path in split_paths.items():
            if not split_path.is_file():
                raise FileNotFoundError(f"Required SPICE split is missing: {split_path}")
            expected_size = manifest["file_sizes_bytes"][split_name]
            if split_path.stat().st_size != expected_size:
                raise ValueError(
                    f"{split_name} split size {split_path.stat().st_size} does not match "
                    f"manifest size {expected_size}"
                )
        train_examples = manifest["splits"]["train"]["examples"]
        validation_examples = manifest["splits"]["validation"]["examples"]
        test_examples = manifest["splits"]["test"]["examples"]
        print(
            "Verified full SPICE corpus from manifest: "
            f"train={train_examples:,}, validation={validation_examples:,}, "
            f"test={test_examples:,} examples",
            flush=True,
        )

    api = HfApi(token=token)
    try:
        repository = api.repo_info(args.model_repo, repo_type="model")
    except Exception:
        # Repo doesn't exist, create it
        api.create_repo(
            repo_id=args.model_repo,
            repo_type="model",
            private=True,
            exist_ok=True,
        )
        repository = api.repo_info(args.model_repo, repo_type="model")
    
    if not repository.private:
        raise PermissionError(
            f"Refusing to train for public repository {args.model_repo}"
        )

    output_directory = Path(config["output_dir"])
    if not output_directory.is_absolute():
        raise ValueError("The HF Job output_dir must be an absolute path")

    # Run halo command with encoding-safe environment
    env = os.environ.copy()
    env['PYTHONIOENCODING'] = 'utf-8'
    env['LANG'] = 'C.UTF-8'
    env['LC_ALL'] = 'C.UTF-8'
    # Call halo launch sft directly with encoding-safe environment
    halo_cmd = ["halo", "launch", "sft", str(args.config)]
    subprocess.run(
        halo_cmd,
        check=True,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding='utf-8',
        errors='replace',
    )
    if not output_directory.is_dir():
        raise FileNotFoundError(
            f"Halo completed without creating output_dir: {output_directory}"
        )
    checkpoints = [
        path for path in output_directory.glob("checkpoint-*") if path.is_dir()
    ]
    if not checkpoints:
        raise FileNotFoundError(
            f"Halo completed without writing a checkpoint under {output_directory}"
        )
    checkpoint_directory = max(
        checkpoints,
        key=lambda path: int(path.name.removeprefix("checkpoint-")),
    )
    if not (checkpoint_directory / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"Checkpoint is missing adapter_config.json: {checkpoint_directory}"
        )
    if not any(
        (checkpoint_directory / filename).is_file()
        for filename in ("adapter_model.safetensors", "adapter_model.bin")
    ):
        raise FileNotFoundError(
            f"Checkpoint is missing adapter weights: {checkpoint_directory}"
        )

    commit = api.upload_folder(
        repo_id=args.model_repo,
        repo_type="model",
        folder_path=str(checkpoint_directory),
        allow_patterns=[
            "adapter_config.json",
            "adapter_model.safetensors",
            "adapter_model.bin",
        ],
        commit_message="Upload final Gemma SPICE energy adapter",
    )
    print(
        f"Adapter checkpoint {checkpoint_directory.name} uploaded privately: "
        f"{commit.commit_url}"
    )


if __name__ == "__main__":
    main()
