"""Verify and unpack author/torchvision archives for the external PE sweep."""

import argparse
import gzip
import hashlib
import shutil
import tarfile
import tempfile
import zipfile
from pathlib import Path

from datasets.external_pe_data import EXTERNAL_DATASETS, build_splits


DTD = ("dtd-r1.0.1.tar.gz", "fff73e5086ae6bdbea199a49dfb8a4c1")
EUROSAT = (
    ("EuroSAT_RGB.zip", "f46e308c4d50d4bf32fedad2d3d62f3b"),
    ("EuroSAT_torchgeo.zip", "c8fa014336c82ac7804f0398fcb19387"),
)
PCAM = {
    "train_x": "1571f514728f59376b705fc836ff4b63",
    "train_y": "35c2d7259d906cfc8143347bb8e05be7",
    "valid_x": "d8c2d60d490dbd479f8199bdfa0cf6ec",
    "valid_y": "60a7035772fbdb7f34eb86d4420cf66a",
    "test_x": "d5b63470df7cfa627aeec8b9dc0c066e",
    "test_y": "2b85f58b927af9964a4c15b8f7e8f179",
}


def verify(path, expected):
    observed = archive_md5(path)
    if observed != expected:
        raise ValueError(f"Archive checksum mismatch: {path} ({observed}, expected {expected})")


def archive_md5(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def extract_folder(root, dataset, archive, expected):
    verify(archive, expected)
    destination = root / dataset
    if destination.exists():
        return  # build_splits checks the prepared dataset, without replacing it.
    with tempfile.TemporaryDirectory(prefix=f"_{dataset}_", dir=root) as name:
        stage = Path(name) / "extracted"
        stage.mkdir()
        if dataset == "dtd":
            with tarfile.open(archive) as handle:
                handle.extractall(stage, filter="data")
        else:
            with zipfile.ZipFile(archive) as handle:
                for item in handle.infolist():
                    if not (stage / item.filename).resolve().is_relative_to(stage.resolve()):
                        raise ValueError(f"Unexpected EuroSAT archive path: {item.filename}")
                handle.extractall(stage)
        stage.rename(destination)


def prepare(root, dataset):
    if dataset == "dtd" and not (root / "dtd" / "dtd" / "labels").is_dir():
        name, digest = DTD
        extract_folder(root, dataset, root / name, digest)
    elif dataset == "eurosat" and not (root / "eurosat").is_dir():
        errors = []
        for name, digest in EUROSAT:
            try:
                extract_folder(root, dataset, root / name, digest)
                break
            except (FileNotFoundError, ValueError) as exc:
                errors.append(str(exc))
        else:
            raise ValueError("No valid EuroSAT archive: " + "; ".join(errors))
    elif dataset == "pcam":
        mirror = root / "pcam" / "zenodo"
        verified_mirror = {}
        for part, digest in PCAM.items():
            destination = root / "pcam" / f"camelyonpatch_level_2_split_{part}.h5"
            if not destination.is_file():
                archive = destination.with_suffix(".h5.gz")
                if archive.is_file():
                    verify(archive, digest)
                else:
                    # The author's Zenodo mirror interchanges the val/test
                    # filenames. Use the author's original checksums as the
                    # authoritative split assignment for both images and labels.
                    if not verified_mirror:
                        verified_mirror = {archive_md5(p): p for p in sorted(mirror.glob("*.h5.gz"))}
                        if set(verified_mirror) != set(PCAM.values()):
                            raise ValueError(f"PCam mirror does not match the six author checksums: {mirror}")
                    archive = verified_mirror[digest]
                    print(f"PCam official {part}: using verified {archive.name}", flush=True)
                staging = destination.with_suffix(".h5.part")
                with gzip.open(archive, "rb") as source, staging.open("wb") as target:
                    shutil.copyfileobj(source, target, length=8 * 1024 * 1024)
                staging.rename(destination)
    parts, signature = build_splits(root, dataset, split_seed=42, image_size=64)
    print(f"{dataset}: train/val/test {tuple(map(len, parts))}; split SHA256 {signature}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=tuple(EXTERNAL_DATASETS))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    for name in args.datasets:
        prepare(args.data_dir, name)


if __name__ == "__main__":
    main()
