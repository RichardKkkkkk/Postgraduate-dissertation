"""Dataset metadata and dispatch. Transforms and splits live in each *_data module."""

from .cadb_data import (
    CADB_ELEMENT_LABELS,
    build_cadb_elements_multilabel_dataloaders,
    build_cadb_orientation_dataloaders,
    build_cadb_scene_dataloaders,
)
from .cifar10_data import build_resnet_dataloaders, build_vit_dataloaders
from .cifar100_data import (
    build_resnet_dataloaders as build_cifar100_resnet_dataloaders,
    build_vit_dataloaders as build_cifar100_vit_dataloaders,
)
from .svhn_data import (
    build_resnet_dataloaders as build_svhn_resnet_dataloaders,
    build_vit_dataloaders as build_svhn_vit_dataloaders,
)
from .external_pe_data import EXTERNAL_DATASETS, build_external_dataloaders
from .synthetic_orientation_data import (
    build_synthetic_col_code_dataloaders,
    build_synthetic_orientation_clean_dataloaders,
    build_synthetic_orientation_hard_dataloaders,
    build_synthetic_orientation_dataloaders,
    build_synthetic_row_code_dataloaders,
)

# Display name, number of output labels, default input size.
_DATASETS = {
    "cifar10": ("CIFAR-10", 10, 32),
    "cifar100": ("CIFAR-100", 100, 32),
    "svhn": ("SVHN", 10, 32),
    "synthetic_orientation": ("Synthetic Orientation", 2, 32),
    "synthetic_orientation_clean": ("Synthetic Orientation Clean", 2, 32),
    "synthetic_orientation_hard": ("Synthetic Orientation Hard", 2, 32),
    "synthetic_row_code": ("Synthetic Row-Code", 2, 32),
    "synthetic_col_code": ("Synthetic Column-Code", 2, 32),
    "cadb_orientation": ("CADB Orientation", 2, 96),
    "cadb_scene": ("CADB Scene Categories", 10, 96),
    "cadb_elements": ("CADB Composition Elements", len(CADB_ELEMENT_LABELS), 96),
    **{key: (title, classes, 64) for key, (title, classes, _) in EXTERNAL_DATASETS.items()},
}
SUPPORTED_DATASETS = tuple(_DATASETS)
DATASET_DISPLAY_NAMES = {k: spec[0] for k, spec in _DATASETS.items()}
DATASET_NUM_CLASSES = {k: spec[1] for k, spec in _DATASETS.items()}
DATASET_DEFAULT_IMAGE_SIZE = {k: spec[2] for k, spec in _DATASETS.items()}

NATIVE_VIT_LOADERS = {
    "cifar10": build_vit_dataloaders,
    "cifar100": build_cifar100_vit_dataloaders,
    "svhn": build_svhn_vit_dataloaders,
}
_RESNET_LOADERS = {
    "cifar10": build_resnet_dataloaders,
    "cifar100": build_cifar100_resnet_dataloaders,
    "svhn": build_svhn_resnet_dataloaders,
}
_SYNTHETIC = {
    "synthetic_orientation": build_synthetic_orientation_dataloaders,
    "synthetic_orientation_clean": build_synthetic_orientation_clean_dataloaders,
    "synthetic_orientation_hard": build_synthetic_orientation_hard_dataloaders,
    "synthetic_row_code": build_synthetic_row_code_dataloaders,
    "synthetic_col_code": build_synthetic_col_code_dataloaders,
}
_CADB = {
    "cadb_orientation": build_cadb_orientation_dataloaders,
    "cadb_scene": build_cadb_scene_dataloaders,
    "cadb_elements": build_cadb_elements_multilabel_dataloaders,
}


def get_dataset_num_classes(dataset_name):
    return DATASET_NUM_CLASSES[dataset_name]


def get_dataset_image_size(args):
    return DATASET_DEFAULT_IMAGE_SIZE[args.dataset] if args.image_size is None else args.image_size


def get_dataset_display_name(dataset_name):
    return DATASET_DISPLAY_NAMES[dataset_name]


def _load(args, family):
    name = args.dataset
    pretrained = family == "resnet18_imagenet"
    vit = family == "vit"
    size = (args.image_size or 224) if pretrained else get_dataset_image_size(args)
    if vit and name in EXTERNAL_DATASETS:
        return build_external_dataloaders(args, size)

    options = dict(
        batch_size=args.batch_size, train_subset=args.train_subset,
        val_subset=args.val_subset, test_subset=args.test_subset,
        num_workers=args.num_workers, seed=args.seed,
    )
    if name in NATIVE_VIT_LOADERS:
        options.update(data_dir=args.data_dir, split_seed=args.split_seed, val_ratio=args.val_ratio)
        if vit:
            return NATIVE_VIT_LOADERS[name](**options)
        return _RESNET_LOADERS[name](**options, image_size=size, use_imagenet_norm=pretrained)

    if name in _SYNTHETIC and not pretrained:
        if name.startswith("synthetic_orientation"):
            options.update(line_width=args.synthetic_line_width, max_stripes=args.synthetic_max_stripes)
        return _SYNTHETIC[name](
            **options, image_size=size, noise_std=args.synthetic_noise_std,
            train_size=args.synthetic_train_size, val_size=args.synthetic_val_size,
            test_size=args.synthetic_test_size,
        )

    if name in _CADB and not (pretrained and name == "cadb_elements"):
        if name != "cadb_elements":
            options["test_ratio"] = args.cadb_test_ratio
        if name == "cadb_orientation":
            options.update(label_mode=args.cadb_label_mode, balance_mode=args.cadb_balance_mode)
        return _CADB[name](
            **options, cadb_root=args.cadb_root or (args.data_dir / "CADB_Dataset"),
            image_size=size, val_ratio=args.val_ratio, use_imagenet_norm=vit or pretrained,
        )
    raise ValueError(f"{family} does not support dataset {name}")


def build_vit_family_dataloaders(args):
    return _load(args, "vit")


def build_resnet18_scratch_dataloaders(args):
    return _load(args, "resnet18_scratch")


def build_resnet18_imagenet_dataloaders(args):
    return _load(args, "resnet18_imagenet")
