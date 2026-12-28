import unittest
from argparse import Namespace
from unittest.mock import patch

import torch
from torch.utils.data import Dataset
from torchvision import transforms

from datasets.svhn_data import (
    SVHN_CLASSES,
    SVHN_MEAN,
    SVHN_STD,
    build_vit_dataloaders,
    build_vit_transforms,
)
from models.registry import (
    DATASET_DEFAULT_IMAGE_SIZE,
    DATASET_NUM_CLASSES,
    SUPPORTED_DATASETS,
    build_vit_learnable_position_model,
)


class SvhnRegistrationTests(unittest.TestCase):
    def test_dataset_metadata(self):
        self.assertIn("svhn", SUPPORTED_DATASETS)
        self.assertEqual(DATASET_NUM_CLASSES["svhn"], 10)
        self.assertEqual(DATASET_DEFAULT_IMAGE_SIZE["svhn"], 32)
        self.assertEqual(SVHN_CLASSES, tuple(str(index) for index in range(10)))
        self.assertEqual(len(SVHN_MEAN), 3)
        self.assertEqual(len(SVHN_STD), 3)

    def test_vit_classifier_has_ten_outputs(self):
        args = Namespace(
            dataset="svhn",
            image_size=None,
            embedding_dropout=0.0,
            attention_dropout=0.0,
            projection_dropout=0.0,
            mlp_dropout=0.0,
        )
        model, config = build_vit_learnable_position_model(args)
        logits = model(torch.zeros(2, 3, 32, 32))
        self.assertEqual(config["num_classes"], 10)
        self.assertEqual(tuple(logits.shape), (2, 10))

    def test_training_transform_does_not_flip_digits(self):
        train_transform, eval_transform = build_vit_transforms()
        self.assertTrue(
            any(isinstance(transform, transforms.RandomCrop) for transform in train_transform.transforms)
        )
        self.assertFalse(
            any(
                isinstance(transform, transforms.RandomHorizontalFlip)
                for transform in train_transform.transforms
            )
        )
        self.assertFalse(
            any(
                isinstance(transform, transforms.RandomHorizontalFlip)
                for transform in eval_transform.transforms
            )
        )

    def test_fixed_split_is_shared_across_training_seeds(self):
        class FakeSVHN(Dataset):
            classes = SVHN_CLASSES

            def __init__(self, root, split, download, transform):
                self.transform = transform
                self.length = 100 if split == "train" else 20

            def __len__(self):
                return self.length

            def __getitem__(self, index):
                return torch.zeros(3, 32, 32), index % 10

        loader_kwargs = {
            "data_dir": "unused",
            "batch_size": 16,
            "train_subset": None,
            "val_subset": None,
            "test_subset": None,
            "num_workers": 0,
            "val_ratio": 0.1,
            "split_seed": 42,
        }
        with patch("datasets.svhn_data.SVHNWithClasses", FakeSVHN):
            train_a, val_a, test_a = build_vit_dataloaders(seed=42, **loader_kwargs)
            train_b, val_b, test_b = build_vit_dataloaders(seed=46, **loader_kwargs)

        self.assertEqual(len(train_a.dataset), 90)
        self.assertEqual(len(val_a.dataset), 10)
        self.assertEqual(len(test_a.dataset), 20)
        self.assertEqual(train_a.dataset.indices, train_b.dataset.indices)
        self.assertEqual(val_a.dataset.indices, val_b.dataset.indices)
        self.assertEqual(len(test_b.dataset), 20)


if __name__ == "__main__":
    unittest.main()
