import hashlib
import json
import math
from pathlib import Path

import h5py
import modal
import numpy as np


DATASET_PATH = Path("/mnt/spice/SPICE-2.0.1.hdf5")
OUTPUT_DIRECTORY = Path("/mnt/spice/prepared/spice-2.0.1-energy-full")
SEED = 20261206

app = modal.App("halo-spice-dataset")
volume = modal.Volume.from_name("halo-spice-data", create_if_missing=False, version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install("h5py", "numpy")


def decode_text(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError("Expected a scalar SPICE text field")
        scalar = value.reshape(-1)[0]
        if hasattr(scalar, "item"):
            scalar = scalar.item()
        return decode_text(scalar)
    return str(value)


def stable_rank(*parts: str) -> bytes:
    payload = "\0".join(parts).encode("utf-8")
    return hashlib.sha256(payload).digest()


def render_prompt(atomic_numbers: np.ndarray, coordinates: np.ndarray) -> str:
    atom_line = " ".join(str(int(number)) for number in atomic_numbers)
    coordinate_lines = "\n".join(
        f"{x:.5f} {y:.5f} {z:.5f}" for x, y, z in coordinates
    )
    return (
        "Predict the molecular formation energy in hartree. "
        "Atomic numbers and coordinate rows use the same atom order.\n"
        f"Atomic numbers: {atom_line}\n"
        "Cartesian coordinates in bohr (x y z per row):\n"
        f"{coordinate_lines}\n"
        "Return only one numeric value in hartree."
    )


def prepare_dataset(source_path: Path, output_directory: Path) -> dict[str, object]:
    manifest_path = output_directory / "manifest.json"
    if output_directory.exists():
        prepared_files = (
            output_directory / "training" / "train.jsonl",
            output_directory / "training" / "validation.jsonl",
            output_directory / "evaluation" / "test.jsonl",
        )
        if manifest_path.is_file() and all(path.is_file() for path in prepared_files):
            return json.loads(manifest_path.read_text(encoding="utf-8"))
        raise FileExistsError(
            f"Incomplete output directory exists: {output_directory}"
        )

    molecules: dict[str, list[str]] = {}
    with h5py.File(source_path, "r") as source:
        for group_name in source:
            group = source[group_name]
            required = ("atomic_numbers", "conformations", "formation_energy", "smiles")
            if any(name not in group for name in required):
                continue

            atomic_numbers = np.asarray(group["atomic_numbers"], dtype=np.int64)
            conformations = group["conformations"]
            energies = group["formation_energy"]
            if (
                atomic_numbers.ndim != 1
                or atomic_numbers.size < 1
                or conformations.ndim != 3
                or conformations.shape[1:] != (atomic_numbers.size, 3)
                or energies.ndim != 1
                or conformations.shape[0] != energies.shape[0]
            ):
                continue

            smiles = decode_text(group["smiles"][()])
            identity = smiles + "\0" + ",".join(map(str, atomic_numbers.tolist()))
            molecules.setdefault(identity, []).append(group_name)

        if len(molecules) < 3:
            raise ValueError(f"Only {len(molecules)} eligible molecule groups found")

        ordered_molecules = sorted(
            molecules,
            key=lambda identity: stable_rank(str(SEED), identity),
        )
        if len(ordered_molecules) < 3:
            raise ValueError("At least three eligible molecules are required")

        train_end = max(1, int(len(ordered_molecules) * 0.8))
        validation_count = max(1, int(len(ordered_molecules) * 0.1))
        if train_end + validation_count >= len(ordered_molecules):
            train_end = len(ordered_molecules) - 2
            validation_count = 1
        validation_end = train_end + validation_count
        splits = {
            "train": ordered_molecules[:train_end],
            "validation": ordered_molecules[train_end:validation_end],
            "test": ordered_molecules[validation_end:],
        }

        output_directory.mkdir(parents=True, exist_ok=False)
        (output_directory / "training").mkdir()
        (output_directory / "evaluation").mkdir()
        split_counts: dict[str, dict[str, int]] = {}
        for split_name, identities in splits.items():
            if split_name == "train":
                path = output_directory / "training" / "train.jsonl"
            elif split_name == "validation":
                path = output_directory / "training" / "validation.jsonl"
            else:
                path = output_directory / "evaluation" / "test.jsonl"
            example_count = 0
            with path.open("w", encoding="utf-8", newline="\n") as output:
                for identity in identities:
                    candidates: list[tuple[bytes, str, int]] = []
                    for group_name in molecules[identity]:
                        energies = np.asarray(source[group_name]["formation_energy"])
                        candidates.extend(
                            (
                                stable_rank(
                                    str(SEED),
                                    identity,
                                    group_name,
                                    str(index),
                                ),
                                group_name,
                                index,
                            )
                            for index, energy in enumerate(energies)
                            if math.isfinite(float(energy))
                        )

                    for _, group_name, index in sorted(candidates):
                        group = source[group_name]
                        atomic_numbers = np.asarray(
                            group["atomic_numbers"], dtype=np.int64
                        )
                        coordinates = np.asarray(
                            group["conformations"][index], dtype=np.float64
                        )
                        energy = float(group["formation_energy"][index])
                        if not np.isfinite(coordinates).all() or not math.isfinite(energy):
                            continue

                        record: dict[str, object] = {
                            "messages": [
                                {
                                    "role": "user",
                                    "content": render_prompt(atomic_numbers, coordinates),
                                },
                                {
                                    "role": "assistant",
                                    "content": f"{energy:.8f}",
                                },
                            ]
                        }
                        if split_name == "test":
                            record["target_energy_hartree"] = energy
                            record["molecule_id"] = hashlib.sha256(
                                identity.encode("utf-8")
                            ).hexdigest()[:16]
                        output.write(json.dumps(record, separators=(",", ":")) + "\n")
                        example_count += 1
            split_counts[split_name] = {
                "molecules": len(identities),
                "examples": example_count,
            }

    manifest = {
        "dataset": "SPICE 2.0.1",
        "source": "https://doi.org/10.5281/zenodo.10975225",
        "license": "CC0-1.0",
        "source_md5": "bfba2224b6540e1390a579569b475510",
        "target": "formation_energy",
        "energy_unit": "hartree",
        "coordinate_unit": "bohr",
        "grouping": "canonical SMILES and atomic-number sequence",
        "selection": "all eligible molecules and conformers; no size caps",
        "split_seed": SEED,
        "max_molecules": None,
        "max_conformers_per_molecule": None,
        "max_atoms": None,
        "halo_dataset_path": str(output_directory / "training"),
        "evaluation_path": str(output_directory / "evaluation" / "test.jsonl"),
        "halo_validation_uses": "validation.jsonl as the training dataset test split",
        "splits": split_counts,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


@app.function(
    image=image,
    volumes={"/mnt/spice": volume},
    cpu=2,
    memory=8192,
    timeout=2 * 60 * 60,
)
def prepare() -> dict[str, object]:
    result = prepare_dataset(DATASET_PATH, OUTPUT_DIRECTORY)
    prepared_files = {
        "train": OUTPUT_DIRECTORY / "training" / "train.jsonl",
        "validation": OUTPUT_DIRECTORY / "training" / "validation.jsonl",
        "test": OUTPUT_DIRECTORY / "evaluation" / "test.jsonl",
    }
    file_sizes = {
        split: path.stat().st_size for split, path in prepared_files.items()
    }
    result["file_sizes_bytes"] = file_sizes
    result["prepared_size_bytes"] = sum(file_sizes.values())
    manifest_path = OUTPUT_DIRECTORY / "manifest.json"
    manifest_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    print(json.dumps(result, indent=2))
    return result


@app.local_entrypoint()
def main() -> None:
    prepare.remote()
