"""Shared CLI contract for one run and a seed sweep.

The two entry points deliberately retain their historical epoch and stopping
defaults. The keys below also drive subprocess forwarding and resume checks.
"""
from pathlib import Path

from datasets.registry import SUPPORTED_DATASETS
from experiment_utils import EARLY_STOPPING_METRICS


TRAIN_OPTIONS = {
    "dataset": dict(choices=SUPPORTED_DATASETS, default="cifar10"),
    "epochs": dict(type=int, default=5),
    "batch_size": dict(type=int),
    "lr": dict(type=float),
    "weight_decay": dict(type=float),
    "split_seed": dict(type=int, help="Fixed split for CIFAR/SVHN or EuroSAT."),
    "train_subset": dict(type=int),
    "val_subset": dict(type=int),
    "test_subset": dict(type=int),
    "val_ratio": dict(type=float, default=0.1),
    "num_workers": dict(type=int, default=2),
    "image_size": dict(type=int),
    "embedding_dropout": dict(type=float, default=0.0),
    "attention_dropout": dict(type=float, default=0.0),
    "projection_dropout": dict(type=float, default=0.0),
    "mlp_dropout": dict(type=float, default=0.0),
    "rope_base": dict(type=float, default=10000.0),
    "early_stopping_patience": dict(type=int),
    "early_stopping_min_delta": dict(type=float, default=0.0),
    "early_stopping_metric": dict(choices=EARLY_STOPPING_METRICS, default="val_acc"),
    "lr_plateau_patience": dict(type=int, default=5),
    "lr_plateau_factor": dict(type=float, default=0.5),
    "lr_plateau_min_lr": dict(type=float, default=1e-6),
}


def add_training_options(parser, *, sweep=False):
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--experiment-name")
    for name, options in TRAIN_OPTIONS.items():
        parser.add_argument("--" + name.replace("_", "-"), **options)
    if sweep:
        parser.set_defaults(epochs=20, early_stopping_patience=5, early_stopping_min_delta=0.001)
