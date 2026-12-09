import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

import h5py
import modal


DATA_DIRECTORY = Path("/mnt/spice")
DATASET_PATH = DATA_DIRECTORY / "SPICE-2.0.1.hdf5"
PARTIAL_PATH = DATA_DIRECTORY / "SPICE-2.0.1.hdf5.partial"
DATASET_URL = "https://zenodo.org/api/records/10975225/files/SPICE-2.0.1.hdf5/content"
EXPECTED_SIZE = 37_479_271_148
EXPECTED_MD5 = "bfba2224b6540e1390a579569b475510"

app = modal.App("halo-spice-data")
volume = modal.Volume.from_name("halo-spice-data", create_if_missing=False, version=2)
image = modal.Image.debian_slim(python_version="3.12").pip_install("h5py")


@app.function(
    image=image,
    volumes={"/mnt/spice": volume},
    cpu=2,
    memory=4096,
    timeout=3 * 60 * 60,
)
def download_and_inspect() -> dict[str, object]:
    DATA_DIRECTORY.mkdir(parents=True, exist_ok=True)

    if DATASET_PATH.exists():
        dataset_size = DATASET_PATH.stat().st_size
        if dataset_size == EXPECTED_SIZE:
            digest = hashlib.md5(usedforsecurity=False)
            with DATASET_PATH.open("rb") as dataset_file:
                for block in iter(lambda: dataset_file.read(16 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() == EXPECTED_MD5:
                return inspect_dataset()
        DATASET_PATH.unlink()

    PARTIAL_PATH.unlink(missing_ok=True)
    request = Request(DATASET_URL, headers={"User-Agent": "halo-spice-preparation/1.0"})
    digest = hashlib.md5(usedforsecurity=False)
    downloaded = 0

    with urlopen(request, timeout=120) as response, PARTIAL_PATH.open("wb") as output:
        content_length = response.headers.get("Content-Length")
        if content_length is not None and int(content_length) != EXPECTED_SIZE:
            raise RuntimeError(
                f"Zenodo reported {content_length} bytes; expected {EXPECTED_SIZE}"
            )
        while block := response.read(16 * 1024 * 1024):
            output.write(block)
            digest.update(block)
            downloaded += len(block)
            if downloaded % (1024**3) < 16 * 1024 * 1024:
                print(f"Downloaded {downloaded:,} of {EXPECTED_SIZE:,} bytes")

    if downloaded != EXPECTED_SIZE:
        raise RuntimeError(f"Downloaded {downloaded} bytes; expected {EXPECTED_SIZE}")
    if digest.hexdigest() != EXPECTED_MD5:
        raise RuntimeError(f"SPICE MD5 mismatch: {digest.hexdigest()}")

    PARTIAL_PATH.replace(DATASET_PATH)
    volume.commit()
    return inspect_dataset()


def inspect_dataset() -> dict[str, object]:
    with h5py.File(DATASET_PATH, "r") as dataset:
        group_names = list(dataset.keys())
        samples = []
        for group_name in group_names[:3]:
            group = dataset[group_name]
            samples.append(
                {
                    "group": group_name,
                    "datasets": {
                        name: list(group[name].shape)
                        for name in (
                            "atomic_numbers",
                            "conformations",
                            "formation_energy",
                            "dft_total_energy",
                        )
                        if name in group
                    },
                }
            )

    summary = {
        "path": str(DATASET_PATH),
        "size_bytes": DATASET_PATH.stat().st_size,
        "md5": EXPECTED_MD5,
        "top_level_molecule_groups": len(group_names),
        "sample_groups": samples,
    }
    print(json.dumps(summary, indent=2))
    return summary


@app.local_entrypoint()
def main() -> None:
    download_and_inspect.remote()
