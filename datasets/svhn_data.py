import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .cifar10_data import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    make_subset,
    split_train_val_indices,
)


# Statistics computed from the official SVHN training split. They are fixed
# before model training and are used only for the non-ImageNet-normalised path.
SVHN_MEAN = (0.4377, 0.4438, 0.4728)
SVHN_STD = (0.1980, 0.2010, 0.1970)
SVHN_CLASSES = tuple(str(index) for index in range(10))


class SVHNWithClasses(datasets.SVHN):
    """Torchvision SVHN with explicit class names for shared reporting code."""

    classes = SVHN_CLASSES


def build_vit_transforms():
    """Return SVHN transforms without semantically invalid horizontal flips."""

    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.ToTensor(),
            transforms.Normalize(SVHN_MEAN, SVHN_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(SVHN_MEAN, SVHN_STD),
        ]
    )
    return train_transform, eval_transform


def build_vit_dataloaders(
    data_dir,
    batch_size,
    train_subset,
    val_subset,
    test_subset,
    num_workers,
    seed,
    val_ratio,
    split_seed=None,
):
    train_transform, eval_transform = build_vit_transforms()
    return build_svhn_split_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        train_subset=train_subset,
        val_subset=val_subset,
        test_subset=test_subset,
        num_workers=num_workers,
        seed=seed,
        split_seed=split_seed,
        val_ratio=val_ratio,
        train_transform=train_transform,
        eval_transform=eval_transform,
    )


def build_resnet_dataloaders(
    data_dir,
    batch_size,
    train_subset,
    val_subset,
    test_subset,
    num_workers,
    seed,
    val_ratio,
    split_seed,
    image_size,
    use_imagenet_norm,
):
    mean = IMAGENET_MEAN if use_imagenet_norm else SVHN_MEAN
    std = IMAGENET_STD if use_imagenet_norm else SVHN_STD
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomCrop(image_size, padding=max(1, image_size // 8)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return build_svhn_split_loaders(
        data_dir=data_dir,
        batch_size=batch_size,
        train_subset=train_subset,
        val_subset=val_subset,
        test_subset=test_subset,
        num_workers=num_workers,
        seed=seed,
        split_seed=split_seed,
        val_ratio=val_ratio,
        train_transform=train_transform,
        eval_transform=eval_transform,
    )


def build_svhn_split_loaders(
    data_dir,
    batch_size,
    train_subset,
    val_subset,
    test_subset,
    num_workers,
    seed,
    split_seed,
    val_ratio,
    train_transform,
    eval_transform,
):
    # The optional SVHN ``extra`` split is intentionally excluded. The official
    # training split is divided deterministically into train and validation;
    # the official test split remains a final holdout.
    full_train_dataset = SVHNWithClasses(
        root=data_dir,
        split="train",
        download=True,
        transform=train_transform,
    )
    full_val_dataset = SVHNWithClasses(
        root=data_dir,
        split="train",
        download=False,
        transform=eval_transform,
    )
    test_dataset = SVHNWithClasses(
        root=data_dir,
        split="test",
        download=True,
        transform=eval_transform,
    )

    effective_split_seed = seed if split_seed is None else split_seed
    train_indices, val_indices = split_train_val_indices(
        dataset_size=len(full_train_dataset),
        val_ratio=val_ratio,
        seed=effective_split_seed,
    )
    train_dataset = Subset(full_train_dataset, train_indices)
    val_dataset = Subset(full_val_dataset, val_indices)

    train_dataset = make_subset(train_dataset, train_subset, seed)
    val_dataset = make_subset(val_dataset, val_subset, seed)
    test_dataset = make_subset(test_dataset, test_subset, seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, test_loader
