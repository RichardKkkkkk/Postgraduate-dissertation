"""Fixed train/validation/test inputs for the external PE benchmark."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .cifar10_data import make_subset


EXTERNAL_DATASETS = {
    "dtd": ("DTD", 47, (1880, 1880, 1880)),
    "eurosat": ("EuroSAT RGB", 10, (18900, 2700, 5400)),
    "pcam": ("PatchCamelyon", 2, (262144, 32768, 32768)),
}
SPLIT_PROTOCOLS = {
    "dtd": "official_partition_1",
    "eurosat": "stratified_image_level_70_10_20_v1",
    "pcam": "official_wsi_disjoint",
}
# Observed in the six checksum-verified original author archives. Only train
# is exactly half positive; both held-out splits are near-balanced.
PCAM_CLASS_COUNTS = ((131072, 131072), (16391, 16377), (16399, 16369))
EUROSAT_CLASSES = {
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
}


def stratified_eurosat_split(targets, seed):
    """Use largest remainders to preserve exact held-out sizes across classes."""
    labels = np.asarray(targets)
    groups = [np.flatnonzero(labels == label) for label in np.unique(labels)]
    rng = np.random.default_rng(seed)

    def allocate(pools, fraction, total):
        expected = np.asarray([len(group) for group in groups]) * fraction
        counts = np.floor(expected).astype(int)
        order = np.argsort(-(expected - counts), kind="stable")
        for i in order[:total - counts.sum()]:
            counts[i] += 1
        if any(count > len(pool) for count, pool in zip(counts, pools)):
            raise ValueError("Stratified allocation exceeds available examples")
        return ([pool[:count] for count, pool in zip(counts, pools)],
                [pool[count:] for count, pool in zip(counts, pools)])

    shuffled = [rng.permutation(group) for group in groups]
    test, rest = allocate(shuffled, 0.2, int(len(labels) * 0.2))
    val, train = allocate(rest, 0.1, int(len(labels) * 0.1))
    return tuple(np.sort(np.concatenate(part)).tolist() for part in (train, val, test))


class PCamH5(Dataset):
    """Stream image tiles with one lazy HDF5 handle per Windows loader worker."""

    classes = ("Non-metastatic", "Metastatic")

    def __init__(self, root, split, transform=None):
        import h5py

        prefix = Path(root) / "pcam" / f"camelyonpatch_level_2_split_{split}"
        self.image_file = Path(f"{prefix}_x.h5")
        self.transform = transform
        self._images = None
        with h5py.File(Path(f"{prefix}_y.h5"), "r") as labels:
            self.targets = labels["y"][:].reshape(-1)
        with h5py.File(self.image_file, "r") as images:
            if images["x"].shape != (len(self.targets), 96, 96, 3):
                raise ValueError(f"Unexpected PCam image shape in {self.image_file}")
        if not np.isin(self.targets, (0, 1)).all():
            raise ValueError(f"Non-binary PCam labels in {prefix}")

    def __getstate__(self):
        return {**vars(self), "_images": None}

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        if self._images is None:
            import h5py

            self._images = h5py.File(self.image_file, "r")
        image = Image.fromarray(self._images["x"][index])
        return self.transform(image) if self.transform else image, int(self.targets[index])


def build_splits(root, dataset, split_seed, image_size):
    root = Path(root)
    # Fixed [0,1] RGB -> [-1,1]. No directional or geometric augmentation, so
    # flips/rotations cannot silently alter the signal being compared.
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    digest = hashlib.sha256()
    if dataset == "dtd":
        parts = tuple(datasets.DTD(root=root, split=split, partition=1, transform=transform)
                      for split in ("train", "val", "test"))
        seen = set()
        for split, part in zip(("train", "val", "test"), parts):
            lines = (root / "dtd" / "dtd" / "labels" / f"{split}1.txt").read_text().splitlines()
            if len(lines) != len(set(lines)) or seen.intersection(lines):
                raise ValueError("Overlapping or duplicate DTD samples")
            seen.update(lines)
            digest.update((split + "\n" + "\n".join(lines)).encode())
        if any(part.classes != parts[0].classes for part in parts):
            raise ValueError("DTD class mappings differ across splits")
    elif dataset == "eurosat":
        parent = root / "eurosat"
        candidates = [p for p in (parent, parent / "2750", parent / "EuroSAT_RGB")
                      if p.is_dir() and EUROSAT_CLASSES <= {x.name for x in p.iterdir() if x.is_dir()}]
        if len(candidates) != 1:
            raise ValueError(f"Expected one EuroSAT RGB class directory under {parent}, found {candidates}")
        base = datasets.ImageFolder(candidates[0], transform=transform)
        if set(base.classes) != EUROSAT_CLASSES:
            raise ValueError(f"Unexpected EuroSAT classes: {base.classes}")
        groups = stratified_eurosat_split(base.targets, split_seed)
        for group in groups:
            digest.update(b"split\n")
            for i in group:
                path, label = base.samples[i]
                digest.update(f"{Path(path).relative_to(candidates[0]).as_posix()}:{label}\n".encode())
        parts = tuple(Subset(base, indices) for indices in groups)
    elif dataset == "pcam":
        parts = tuple(PCamH5(root, split, transform) for split in ("train", "valid", "test"))
        for part, expected_counts in zip(parts, PCAM_CLASS_COUNTS):
            counts = tuple(np.bincount(part.targets, minlength=2))
            if counts != expected_counts:
                raise ValueError(f"PCam label counts for {part.image_file}: {counts}, expected {expected_counts}")
            digest.update(part.image_file.name.encode())
            digest.update(part.targets.tobytes())
    else:
        raise ValueError(f"Unsupported external dataset: {dataset}")
    expected = EXTERNAL_DATASETS[dataset][2]
    if tuple(map(len, parts)) != expected:
        raise ValueError(f"{dataset}: expected sizes {expected}, got {tuple(map(len, parts))}")
    return parts, digest.hexdigest()


def build_external_dataloaders(args, image_size):
    # Never derive membership from a training seed. Keep EuroSAT's allocation
    # explicit rather than silently interpreting the generic --val-ratio.
    split_seed = 42 if args.split_seed is None else args.split_seed
    if args.val_ratio != 0.1:
        raise ValueError("External PE benchmarks use fixed splits; leave --val-ratio at 0.1")
    parts, signature = build_splits(args.data_dir, args.dataset, split_seed, image_size)
    args.dataset_split_protocol = SPLIT_PROTOCOLS[args.dataset]
    args.dataset_split_fingerprint = signature
    args.dataset_preprocessing = "rgb_bilinear_antialias_minus1_to_1_no_augmentation_v1"
    sizes = args.train_subset, args.val_subset, args.test_subset
    return tuple(
        DataLoader(make_subset(part, size, args.seed), batch_size=args.batch_size,
                   shuffle=(i == 0), num_workers=args.num_workers,
                   persistent_workers=args.num_workers > 0, pin_memory=torch.cuda.is_available())
        for i, (part, size) in enumerate(zip(parts, sizes))
    )
