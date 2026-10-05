import argparse
from dataclasses import dataclass, field
from typing import Any, Callable

import torch.nn as nn
from torchvision import models

from datasets.cadb_data import (
    CADB_ELEMENT_LABELS,
    build_cadb_elements_multilabel_dataloaders,
    build_cadb_orientation_dataloaders,
    build_cadb_scene_dataloaders,
)
from datasets.cifar10_data import build_resnet_dataloaders, build_vit_dataloaders
from datasets.cifar100_data import (
    build_resnet_dataloaders as build_cifar100_resnet_dataloaders,
    build_vit_dataloaders as build_cifar100_vit_dataloaders,
)
from datasets.synthetic_orientation_data import (
    build_synthetic_col_code_dataloaders,
    build_synthetic_orientation_clean_dataloaders,
    build_synthetic_orientation_hard_dataloaders,
    build_synthetic_orientation_dataloaders,
    build_synthetic_row_code_dataloaders,
)
from .vit import ViT
from .vit_axis_sinusoidal import (
    ViTAdditiveSinusoidal,
    ViTAdditiveSinusoidalShifted,
    ViTColSinusoidal,
    ViTLearnableMultiplicativeSinusoidal,
    ViTMultiplicativeSinusoidal,
    ViTMultiplicativeSinusoidalShifted,
    ViTRadialSinusoidal,
    ViTRowColCrossAttentionFusion,
    ViTRowColCrossAttentionMLPHeadFusion,
    ViTRowColLatentFusion,
    ViTRowColMeanFusion,
    ViTRowColMeanMLPFusion,
    ViTRowSinusoidal,
    ViTSequenceSinusoidal,
    ViTSquaredMultiplicativeSinusoidal,
    ViTSquaredMultiplicativeSinusoidalShifted,
)
from .vit_baseline import ViTBaseline
from .vit_rope import ViTRoPE
from .vit_rope_2d import ViTRoPE2D


@dataclass(frozen=True)
class ExperimentSpec:
    model_name: str
    architecture: str
    variant: str
    plot_title_prefix: str
    defaults: dict[str, Any]
    build_model: Callable[[argparse.Namespace], tuple[nn.Module, dict[str, Any]]]
    build_dataloaders: Callable[[argparse.Namespace], tuple[Any, Any, Any]]
    extra_summary_fields: dict[str, Any] = field(default_factory=dict)


EXPERIMENT_REGISTRY: dict[str, ExperimentSpec] = {}
SUPPORTED_DATASETS = (
    "cifar10",
    "cifar100",
    "synthetic_orientation",
    "synthetic_orientation_clean",
    "synthetic_orientation_hard",
    "synthetic_row_code",
    "synthetic_col_code",
    "cadb_orientation",
    "cadb_scene",
    "cadb_elements",
)
DATASET_NUM_CLASSES = {
    "cifar10": 10,
    "cifar100": 100,
    "synthetic_orientation": 2,
    "synthetic_orientation_clean": 2,
    "synthetic_orientation_hard": 2,
    "synthetic_row_code": 2,
    "synthetic_col_code": 2,
    "cadb_orientation": 2,
    "cadb_scene": 10,
    "cadb_elements": len(CADB_ELEMENT_LABELS),
}
DATASET_DEFAULT_IMAGE_SIZE = {
    "cifar10": 32,
    "cifar100": 32,
    "synthetic_orientation": 32,
    "synthetic_orientation_clean": 32,
    "synthetic_orientation_hard": 32,
    "synthetic_row_code": 32,
    "synthetic_col_code": 32,
    "cadb_orientation": 96,
    "cadb_scene": 96,
    "cadb_elements": 96,
}
DATASET_DISPLAY_NAMES = {
    "cifar10": "CIFAR-10",
    "cifar100": "CIFAR-100",
    "synthetic_orientation": "Synthetic Orientation",
    "synthetic_orientation_clean": "Synthetic Orientation Clean",
    "synthetic_orientation_hard": "Synthetic Orientation Hard",
    "synthetic_row_code": "Synthetic Row-Code",
    "synthetic_col_code": "Synthetic Column-Code",
    "cadb_orientation": "CADB Orientation",
    "cadb_scene": "CADB Scene Categories",
    "cadb_elements": "CADB Composition Elements",
}


def register_experiment(spec: ExperimentSpec):
    if spec.model_name in EXPERIMENT_REGISTRY:
        raise ValueError(f"Duplicate experiment model name: {spec.model_name}")
    EXPERIMENT_REGISTRY[spec.model_name] = spec


def get_dataset_num_classes(dataset_name):
    return DATASET_NUM_CLASSES[dataset_name]


def get_dataset_image_size(args):
    return args.image_size or DATASET_DEFAULT_IMAGE_SIZE[args.dataset]


def get_dataset_display_name(dataset_name):
    return DATASET_DISPLAY_NAMES[dataset_name]


def build_vit_model_config(args):
    return {
        "img_size": get_dataset_image_size(args),
        "patch_size": 4,
        "in_channels": 3,
        "num_classes": get_dataset_num_classes(args.dataset),
        "embed_dim": 128,
        "num_blocks": 4,
        "num_heads": 4,
        "mlp_hidden_dim": 512,
        "embedding_dropout": args.embedding_dropout,
        "attention_dropout": args.attention_dropout,
        "projection_dropout": args.projection_dropout,
        "mlp_dropout": args.mlp_dropout,
    }


def build_vit_model_config_with_unfolding(args, unfolding):
    model_config = build_vit_model_config(args)
    model_config["unfolding"] = unfolding
    return model_config


def build_vit_fixed_pe_config(args, unfolding, position_assignment="sequence_slot"):
    model_config = build_vit_model_config_with_unfolding(args, unfolding)
    model_config["position_assignment"] = position_assignment
    return model_config


def build_vit_learnable_position_model(args):
    model_config = build_vit_model_config(args)
    return ViT(**model_config), model_config


def build_vit_baseline_model(args):
    model_config = build_vit_model_config(args)
    return ViTBaseline(**model_config), model_config


def build_vit_rope_model(args):
    model_config = build_vit_model_config(args)
    model_config["rope_base"] = args.rope_base
    return ViTRoPE(**model_config), model_config


def build_vit_rope_2d_model(args):
    model_config = build_vit_model_config(args)
    model_config["rope_base"] = args.rope_base
    return ViTRoPE2D(**model_config), model_config


def build_vit_row_sinusoidal_model(args):
    model_config = build_vit_model_config(args)
    return ViTRowSinusoidal(**model_config), model_config


def build_vit_col_sinusoidal_model(args):
    model_config = build_vit_model_config(args)
    return ViTColSinusoidal(**model_config), model_config


def build_vit_radial_sinusoidal_model(args):
    model_config = build_vit_model_config(args)
    return ViTRadialSinusoidal(**model_config), model_config


def build_vit_additive_sinusoidal_model(args):
    model_config = build_vit_model_config(args)
    return ViTAdditiveSinusoidal(**model_config), model_config


def build_vit_additive_sinusoidal_shifted_model(args):
    model_config = build_vit_model_config(args)
    return ViTAdditiveSinusoidalShifted(**model_config), model_config


def build_vit_multiplicative_sinusoidal_model(args):
    model_config = build_vit_model_config(args)
    return ViTMultiplicativeSinusoidal(**model_config), model_config


def build_vit_multiplicative_sinusoidal_shifted_model(args):
    model_config = build_vit_model_config(args)
    return ViTMultiplicativeSinusoidalShifted(**model_config), model_config


def build_vit_squared_multiplicative_sinusoidal_model(args):
    model_config = build_vit_model_config(args)
    return ViTSquaredMultiplicativeSinusoidal(**model_config), model_config


def build_vit_squared_multiplicative_sinusoidal_shifted_model(args):
    model_config = build_vit_model_config(args)
    return ViTSquaredMultiplicativeSinusoidalShifted(**model_config), model_config


def build_vit_normal_col_learnable_multiplicative_sinusoidal_model(args):
    model_config = build_vit_model_config_with_unfolding(args, "normal_col")
    return ViTLearnableMultiplicativeSinusoidal(**model_config), model_config


def build_vit_row_col_latent_fusion_model(args):
    model_config = build_vit_model_config(args)
    return ViTRowColLatentFusion(**model_config), model_config


def build_vit_row_col_mean_fusion_model(args):
    model_config = build_vit_model_config(args)
    return ViTRowColMeanFusion(**model_config), model_config


def build_vit_row_col_mean_mlp_fusion_model(args):
    model_config = build_vit_model_config(args)
    return ViTRowColMeanMLPFusion(**model_config), model_config


def build_vit_row_col_cross_attention_fusion_model(args):
    model_config = build_vit_model_config(args)
    return ViTRowColCrossAttentionFusion(**model_config), model_config


def build_vit_row_col_cross_attention_mlp_head_fusion_model(args):
    model_config = build_vit_model_config(args)
    return ViTRowColCrossAttentionMLPHeadFusion(**model_config), model_config


UNFOLDING_MODEL_CLASSES = {
    "baseline": {
        "class": ViTBaseline,
        "variant": "baseline",
        "plot_title": "ViT Baseline (No Pos)",
        "position_encoding": "none",
    },
    "learnable_position": {
        "class": ViT,
        "variant": "learnable_position",
        "plot_title": "ViT Learnable Position",
        "position_encoding": "absolute",
    },
    "row_sinusoidal": {
        "class": ViTRowSinusoidal,
        "variant": "row_sinusoidal",
        "plot_title": "ViT Row-wise Sinusoidal",
        "position_encoding": "row_sinusoidal",
    },
    "col_sinusoidal": {
        "class": ViTColSinusoidal,
        "variant": "col_sinusoidal",
        "plot_title": "ViT Column-wise Sinusoidal",
        "position_encoding": "col_sinusoidal",
    },
    "multiplicative_sinusoidal": {
        "class": ViTMultiplicativeSinusoidal,
        "variant": "multiplicative_sinusoidal",
        "plot_title": "ViT Multiplicative Sinusoidal",
        "position_encoding": "multiplicative_sinusoidal",
    },
}


COORDINATE_ALIGNED_UNFOLDING_MODEL_CLASSES = {
    "row_sinusoidal": UNFOLDING_MODEL_CLASSES["row_sinusoidal"],
    "col_sinusoidal": UNFOLDING_MODEL_CLASSES["col_sinusoidal"],
    "additive_sinusoidal": {
        "class": ViTAdditiveSinusoidal,
        "variant": "additive_sinusoidal",
        "plot_title": "ViT Additive Sinusoidal",
        "position_encoding": "additive_sinusoidal",
    },
    "multiplicative_sinusoidal": UNFOLDING_MODEL_CLASSES["multiplicative_sinusoidal"],
    "radial_sinusoidal": {
        "class": ViTRadialSinusoidal,
        "variant": "radial_sinusoidal",
        "plot_title": "ViT Radial Sinusoidal",
        "position_encoding": "radial_sinusoidal",
    },
}


UNFOLDING_DISPLAY_NAMES = {
    "normal_col": "Normal Column",
    "proper_row": "Proper Row",
    "proper_col": "Proper Column",
}


def make_unfolding_model_builder(model_class, unfolding):
    def build_model(args):
        model_config = build_vit_model_config_with_unfolding(args, unfolding)
        return model_class(**model_config), model_config

    return build_model


def make_coordinate_aligned_unfolding_model_builder(model_class, unfolding):
    def build_model(args):
        model_config = build_vit_fixed_pe_config(
            args,
            unfolding,
            position_assignment="coordinate_aligned",
        )
        return model_class(**model_config), model_config

    return build_model


def build_vit_family_dataloaders(args):
    if args.dataset == "cifar10":
        return build_vit_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            split_seed=args.split_seed,
            val_ratio=args.val_ratio,
        )
    if args.dataset == "cifar100":
        return build_cifar100_vit_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            split_seed=args.split_seed,
            val_ratio=args.val_ratio,
        )
    if args.dataset == "synthetic_orientation":
        return build_synthetic_orientation_dataloaders(
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            train_size=args.synthetic_train_size,
            val_size=args.synthetic_val_size,
            test_size=args.synthetic_test_size,
            image_size=get_dataset_image_size(args),
            line_width=args.synthetic_line_width,
            noise_std=args.synthetic_noise_std,
            max_stripes=args.synthetic_max_stripes,
        )
    if args.dataset == "synthetic_orientation_clean":
        return build_synthetic_orientation_clean_dataloaders(
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            train_size=args.synthetic_train_size,
            val_size=args.synthetic_val_size,
            test_size=args.synthetic_test_size,
            image_size=get_dataset_image_size(args),
            line_width=args.synthetic_line_width,
            noise_std=args.synthetic_noise_std,
            max_stripes=args.synthetic_max_stripes,
        )
    if args.dataset == "synthetic_orientation_hard":
        return build_synthetic_orientation_hard_dataloaders(
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            train_size=args.synthetic_train_size,
            val_size=args.synthetic_val_size,
            test_size=args.synthetic_test_size,
            image_size=get_dataset_image_size(args),
            line_width=args.synthetic_line_width,
            noise_std=args.synthetic_noise_std,
            max_stripes=args.synthetic_max_stripes,
        )
    if args.dataset == "synthetic_row_code":
        return build_synthetic_row_code_dataloaders(
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            train_size=args.synthetic_train_size,
            val_size=args.synthetic_val_size,
            test_size=args.synthetic_test_size,
            image_size=get_dataset_image_size(args),
            noise_std=args.synthetic_noise_std,
        )
    if args.dataset == "synthetic_col_code":
        return build_synthetic_col_code_dataloaders(
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            train_size=args.synthetic_train_size,
            val_size=args.synthetic_val_size,
            test_size=args.synthetic_test_size,
            image_size=get_dataset_image_size(args),
            noise_std=args.synthetic_noise_std,
        )
    if args.dataset == "cadb_orientation":
        return build_cadb_orientation_dataloaders(
            cadb_root=args.cadb_root or (args.data_dir / "CADB_Dataset"),
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            val_ratio=args.val_ratio,
            test_ratio=args.cadb_test_ratio,
            image_size=get_dataset_image_size(args),
            label_mode=args.cadb_label_mode,
            balance_mode=args.cadb_balance_mode,
            use_imagenet_norm=True,
        )
    if args.dataset == "cadb_scene":
        return build_cadb_scene_dataloaders(
            cadb_root=args.cadb_root or (args.data_dir / "CADB_Dataset"),
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            val_ratio=args.val_ratio,
            test_ratio=args.cadb_test_ratio,
            image_size=get_dataset_image_size(args),
            use_imagenet_norm=True,
        )
    if args.dataset == "cadb_elements":
        return build_cadb_elements_multilabel_dataloaders(
            cadb_root=args.cadb_root or (args.data_dir / "CADB_Dataset"),
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            val_ratio=args.val_ratio,
            image_size=get_dataset_image_size(args),
            use_imagenet_norm=True,
        )
    raise ValueError(f"Unsupported dataset for ViT family: {args.dataset}")


def build_resnet18_model(weights_name, num_classes=10):
    if weights_name == "imagenet":
        weights = models.ResNet18_Weights.DEFAULT
    else:
        weights = None

    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_resnet18_scratch_model(args):
    image_size = get_dataset_image_size(args)
    num_classes = get_dataset_num_classes(args.dataset)
    model = build_resnet18_model("none", num_classes=num_classes)
    model_config = {
        "architecture": "resnet18",
        "variant": "scratch",
        "weights": "none",
        "image_size": image_size,
        "num_classes": num_classes,
    }
    return model, model_config


def build_resnet18_imagenet_model(args):
    image_size = args.image_size or 224
    num_classes = get_dataset_num_classes(args.dataset)
    model = build_resnet18_model("imagenet", num_classes=num_classes)
    model_config = {
        "architecture": "resnet18",
        "variant": "imagenet",
        "weights": "imagenet",
        "image_size": image_size,
        "num_classes": num_classes,
    }
    return model, model_config


def build_resnet18_scratch_dataloaders(args):
    image_size = get_dataset_image_size(args)
    if args.dataset == "cifar10":
        return build_resnet_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            split_seed=args.split_seed,
            val_ratio=args.val_ratio,
            image_size=image_size,
            use_imagenet_norm=False,
        )
    if args.dataset == "cifar100":
        return build_cifar100_resnet_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            split_seed=args.split_seed,
            val_ratio=args.val_ratio,
            image_size=image_size,
            use_imagenet_norm=False,
        )
    if args.dataset == "synthetic_orientation":
        return build_synthetic_orientation_dataloaders(
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            train_size=args.synthetic_train_size,
            val_size=args.synthetic_val_size,
            test_size=args.synthetic_test_size,
            image_size=image_size,
            line_width=args.synthetic_line_width,
            noise_std=args.synthetic_noise_std,
            max_stripes=args.synthetic_max_stripes,
        )
    if args.dataset == "synthetic_orientation_clean":
        return build_synthetic_orientation_clean_dataloaders(
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            train_size=args.synthetic_train_size,
            val_size=args.synthetic_val_size,
            test_size=args.synthetic_test_size,
            image_size=image_size,
            line_width=args.synthetic_line_width,
            noise_std=args.synthetic_noise_std,
            max_stripes=args.synthetic_max_stripes,
        )
    if args.dataset == "synthetic_orientation_hard":
        return build_synthetic_orientation_hard_dataloaders(
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            train_size=args.synthetic_train_size,
            val_size=args.synthetic_val_size,
            test_size=args.synthetic_test_size,
            image_size=image_size,
            line_width=args.synthetic_line_width,
            noise_std=args.synthetic_noise_std,
            max_stripes=args.synthetic_max_stripes,
        )
    if args.dataset == "synthetic_row_code":
        return build_synthetic_row_code_dataloaders(
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            train_size=args.synthetic_train_size,
            val_size=args.synthetic_val_size,
            test_size=args.synthetic_test_size,
            image_size=image_size,
            noise_std=args.synthetic_noise_std,
        )
    if args.dataset == "synthetic_col_code":
        return build_synthetic_col_code_dataloaders(
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            train_size=args.synthetic_train_size,
            val_size=args.synthetic_val_size,
            test_size=args.synthetic_test_size,
            image_size=image_size,
            noise_std=args.synthetic_noise_std,
        )
    if args.dataset == "cadb_orientation":
        return build_cadb_orientation_dataloaders(
            cadb_root=args.cadb_root or (args.data_dir / "CADB_Dataset"),
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            val_ratio=args.val_ratio,
            test_ratio=args.cadb_test_ratio,
            image_size=image_size,
            label_mode=args.cadb_label_mode,
            balance_mode=args.cadb_balance_mode,
            use_imagenet_norm=False,
        )
    if args.dataset == "cadb_scene":
        return build_cadb_scene_dataloaders(
            cadb_root=args.cadb_root or (args.data_dir / "CADB_Dataset"),
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            val_ratio=args.val_ratio,
            test_ratio=args.cadb_test_ratio,
            image_size=image_size,
            use_imagenet_norm=False,
        )
    if args.dataset == "cadb_elements":
        return build_cadb_elements_multilabel_dataloaders(
            cadb_root=args.cadb_root or (args.data_dir / "CADB_Dataset"),
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            val_ratio=args.val_ratio,
            image_size=image_size,
            use_imagenet_norm=False,
        )
    raise ValueError(f"Unsupported dataset for ResNet18 scratch: {args.dataset}")


def build_resnet18_imagenet_dataloaders(args):
    image_size = args.image_size or 224
    if args.dataset == "cifar100":
        return build_cifar100_resnet_dataloaders(
            data_dir=args.data_dir,
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            split_seed=args.split_seed,
            val_ratio=args.val_ratio,
            image_size=image_size,
            use_imagenet_norm=True,
        )
    if args.dataset == "cadb_orientation":
        return build_cadb_orientation_dataloaders(
            cadb_root=args.cadb_root or (args.data_dir / "CADB_Dataset"),
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            val_ratio=args.val_ratio,
            test_ratio=args.cadb_test_ratio,
            image_size=image_size,
            label_mode=args.cadb_label_mode,
            balance_mode=args.cadb_balance_mode,
            use_imagenet_norm=True,
        )
    if args.dataset == "cadb_scene":
        return build_cadb_scene_dataloaders(
            cadb_root=args.cadb_root or (args.data_dir / "CADB_Dataset"),
            batch_size=args.batch_size,
            train_subset=args.train_subset,
            val_subset=args.val_subset,
            test_subset=args.test_subset,
            num_workers=args.num_workers,
            seed=args.seed,
            val_ratio=args.val_ratio,
            test_ratio=args.cadb_test_ratio,
            image_size=image_size,
            use_imagenet_norm=True,
        )
    if args.dataset == "cadb_elements":
        raise ValueError("resnet18_imagenet is not enabled for the CADB multi-label elements task yet.")
    if args.dataset in {"synthetic_orientation", "synthetic_orientation_clean", "synthetic_orientation_hard", "synthetic_row_code", "synthetic_col_code"}:
        raise ValueError("resnet18_imagenet currently supports only cifar10, cadb_orientation, and cadb_scene.")
    if args.dataset != "cifar10":
        raise ValueError(
            "resnet18_imagenet currently supports only cifar10, cifar100, "
            "cadb_orientation, and cadb_scene."
        )
    return build_resnet_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        train_subset=args.train_subset,
        val_subset=args.val_subset,
        test_subset=args.test_subset,
        num_workers=args.num_workers,
        seed=args.seed,
        split_seed=args.split_seed,
        val_ratio=args.val_ratio,
        image_size=image_size,
        use_imagenet_norm=True,
    )


register_experiment(
    ExperimentSpec(
        model_name="vit_baseline",
        architecture="vit",
        variant="baseline",
        plot_title_prefix="ViT Baseline (No Pos)",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_baseline_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={"position_encoding": "none", "unfolding": "normal_row"},
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_learnable_position",
        architecture="vit",
        variant="learnable_position",
        plot_title_prefix="ViT Learnable Position",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_learnable_position_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={"position_encoding": "absolute", "unfolding": "normal_row"},
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_rope",
        architecture="vit",
        variant="rope",
        plot_title_prefix="ViT RoPE",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_rope_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={"position_encoding": "rope"},
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_row_sinusoidal",
        architecture="vit",
        variant="row_sinusoidal",
        plot_title_prefix="ViT Row-wise Sinusoidal",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_row_sinusoidal_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={
            "position_encoding": "row_sinusoidal",
            "unfolding": "normal_row",
            "position_assignment": "sequence_slot",
        },
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_col_sinusoidal",
        architecture="vit",
        variant="col_sinusoidal",
        plot_title_prefix="ViT Column-wise Sinusoidal",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_col_sinusoidal_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={
            "position_encoding": "col_sinusoidal",
            "unfolding": "normal_row",
            "position_assignment": "sequence_slot",
        },
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_radial_sinusoidal",
        architecture="vit",
        variant="radial_sinusoidal",
        plot_title_prefix="ViT Radial Sinusoidal",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_radial_sinusoidal_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={
            "position_encoding": "radial_sinusoidal",
            "unfolding": "normal_row",
            "position_assignment": "sequence_slot",
        },
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_additive_sinusoidal",
        architecture="vit",
        variant="additive_sinusoidal",
        plot_title_prefix="ViT Additive Sinusoidal",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_additive_sinusoidal_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={
            "position_encoding": "additive_sinusoidal",
            "unfolding": "normal_row",
            "position_assignment": "sequence_slot",
        },
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_additive_sinusoidal_shifted",
        architecture="vit",
        variant="additive_sinusoidal_shifted",
        plot_title_prefix="ViT Additive Sinusoidal Shifted",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_additive_sinusoidal_shifted_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={"position_encoding": "additive_sinusoidal_shifted"},
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_multiplicative_sinusoidal",
        architecture="vit",
        variant="multiplicative_sinusoidal",
        plot_title_prefix="ViT Multiplicative Sinusoidal",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_multiplicative_sinusoidal_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={
            "position_encoding": "multiplicative_sinusoidal",
            "unfolding": "normal_row",
            "position_assignment": "sequence_slot",
        },
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_multiplicative_sinusoidal_shifted",
        architecture="vit",
        variant="multiplicative_sinusoidal_shifted",
        plot_title_prefix="ViT Multiplicative Sinusoidal Shifted",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_multiplicative_sinusoidal_shifted_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={"position_encoding": "multiplicative_sinusoidal_shifted"},
    )
)

for order_name, unfolding_name in (("row", "normal_row"), ("col", "normal_col")):
    register_experiment(
        ExperimentSpec(
            model_name=f"vit_{order_name}_major_sinusoidal_1d",
            architecture="vit",
            variant=f"{order_name}_major_sinusoidal_1d",
            plot_title_prefix=f"ViT {'Row' if order_name == 'row' else 'Column'}-major 1D Sinusoidal",
            defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
            build_model=make_unfolding_model_builder(ViTSequenceSinusoidal, unfolding_name),
            build_dataloaders=build_vit_family_dataloaders,
            extra_summary_fields={
                "position_encoding": "sinusoidal_1d",
                "unfolding": unfolding_name,
                "position_assignment": "sequence_slot",
                "positional_parameters_trainable": False,
                "position_index_base": 0,
                "sinusoidal_base": 10000.0,
                "cls_position_encoding": "zero",
            },
        )
    )


for unfolding_name, unfolding_display_name in UNFOLDING_DISPLAY_NAMES.items():
    for model_suffix, model_info in UNFOLDING_MODEL_CLASSES.items():
        register_experiment(
            ExperimentSpec(
                model_name=f"vit_{unfolding_name}_{model_suffix}",
                architecture="vit",
                variant=f"{unfolding_name}_{model_info['variant']}",
                plot_title_prefix=model_info["plot_title"].replace(
                    "ViT ", f"ViT {unfolding_display_name} ", 1
                ),
                defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
                build_model=make_unfolding_model_builder(model_info["class"], unfolding_name),
                build_dataloaders=build_vit_family_dataloaders,
                extra_summary_fields={
                    "position_encoding": model_info["position_encoding"],
                    "unfolding": unfolding_name,
                    "position_assignment": "sequence_slot",
                },
            )
        )


for unfolding_name in ("normal_row", "normal_col", "proper_row", "proper_col"):
    unfolding_display_name = {
        "normal_row": "Normal Row",
        "normal_col": "Normal Column",
        "proper_row": "Proper Row",
        "proper_col": "Proper Column",
    }[unfolding_name]
    for model_suffix, model_info in COORDINATE_ALIGNED_UNFOLDING_MODEL_CLASSES.items():
        register_experiment(
            ExperimentSpec(
                model_name=f"vit_ca_{unfolding_name}_{model_suffix}",
                architecture="vit",
                variant=f"coordinate_aligned_{unfolding_name}_{model_info['variant']}",
                plot_title_prefix=model_info["plot_title"].replace(
                    "ViT ", f"ViT Coordinate-Aligned {unfolding_display_name} ", 1
                ),
                defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
                build_model=make_coordinate_aligned_unfolding_model_builder(
                    model_info["class"], unfolding_name
                ),
                build_dataloaders=build_vit_family_dataloaders,
                extra_summary_fields={
                    "position_encoding": model_info["position_encoding"],
                    "unfolding": unfolding_name,
                    "position_assignment": "coordinate_aligned",
                },
            )
        )

register_experiment(
    ExperimentSpec(
        model_name="vit_squared_multiplicative_sinusoidal",
        architecture="vit",
        variant="squared_multiplicative_sinusoidal",
        plot_title_prefix="ViT Squared Multiplicative Sinusoidal",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_squared_multiplicative_sinusoidal_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={"position_encoding": "squared_multiplicative_sinusoidal"},
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_squared_multiplicative_sinusoidal_shifted",
        architecture="vit",
        variant="squared_multiplicative_sinusoidal_shifted",
        plot_title_prefix="ViT Squared Multiplicative Sinusoidal Shifted",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_squared_multiplicative_sinusoidal_shifted_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={"position_encoding": "squared_multiplicative_sinusoidal_shifted"},
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_normal_col_learnable_multiplicative_sinusoidal",
        architecture="vit",
        variant="normal_col_learnable_multiplicative_sinusoidal",
        plot_title_prefix="ViT Normal Column Learnable + Multiplicative Sinusoidal",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_normal_col_learnable_multiplicative_sinusoidal_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={
            "position_encoding": "learnable_plus_multiplicative_sinusoidal",
            "unfolding": "normal_col",
        },
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_row_col_latent_fusion",
        architecture="vit",
        variant="row_col_latent_fusion",
        plot_title_prefix="ViT Row/Column Latent Fusion",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_row_col_latent_fusion_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={
            "position_encoding": "row_col_latent_fusion",
            "fusion": "concat_mlp",
            "unfolding": "normal_row",
        },
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_row_col_mean_fusion",
        architecture="vit",
        variant="row_col_mean_fusion",
        plot_title_prefix="ViT Row/Column Mean Fusion",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_row_col_mean_fusion_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={
            "position_encoding": "row_col_mean_fusion",
            "fusion": "mean",
            "unfolding": "normal_row",
        },
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_row_col_mean_mlp_fusion",
        architecture="vit",
        variant="row_col_mean_mlp_fusion",
        plot_title_prefix="ViT Row/Column Mean MLP Fusion",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_row_col_mean_mlp_fusion_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={
            "position_encoding": "row_col_mean_mlp_fusion",
            "fusion": "mean_mlp",
            "unfolding": "normal_row",
        },
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_row_col_cross_attention_fusion",
        architecture="vit",
        variant="row_col_cross_attention_fusion",
        plot_title_prefix="ViT Row/Column Cross-Attention Fusion",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_row_col_cross_attention_fusion_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={
            "position_encoding": "row_col_cross_attention_fusion",
            "fusion": "bidirectional_cross_attention",
            "unfolding": "normal_row",
        },
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_row_col_cross_attention_mlp_head_fusion",
        architecture="vit",
        variant="row_col_cross_attention_mlp_head_fusion",
        plot_title_prefix="ViT Row/Column Cross-Attention MLP-Head Fusion",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_row_col_cross_attention_mlp_head_fusion_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={
            "position_encoding": "row_col_cross_attention_mlp_head_fusion",
            "fusion": "bidirectional_cross_attention_mlp_head",
            "unfolding": "normal_row",
        },
    )
)

register_experiment(
    ExperimentSpec(
        model_name="vit_rope_2d",
        architecture="vit",
        variant="rope_2d",
        plot_title_prefix="ViT RoPE 2D",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build_vit_rope_2d_model,
        build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields={"position_encoding": "rope_2d"},
    )
)

register_experiment(
    ExperimentSpec(
        model_name="resnet18_scratch",
        architecture="resnet18",
        variant="scratch",
        plot_title_prefix="ResNet18 Scratch",
        defaults={"batch_size": 64, "lr": 1e-4, "weight_decay": 0.01},
        build_model=build_resnet18_scratch_model,
        build_dataloaders=build_resnet18_scratch_dataloaders,
        extra_summary_fields={"position_encoding": None},
    )
)

register_experiment(
    ExperimentSpec(
        model_name="resnet18_imagenet",
        architecture="resnet18",
        variant="imagenet",
        plot_title_prefix="ResNet18 ImageNet",
        defaults={"batch_size": 64, "lr": 1e-4, "weight_decay": 0.01},
        build_model=build_resnet18_imagenet_model,
        build_dataloaders=build_resnet18_imagenet_dataloaders,
        extra_summary_fields={"position_encoding": None},
    )
)


def resolve_experiment(args):
    spec = EXPERIMENT_REGISTRY[args.model]
    if args.batch_size is None:
        args.batch_size = spec.defaults["batch_size"]
    if args.lr is None:
        args.lr = spec.defaults["lr"]
    if args.weight_decay is None:
        args.weight_decay = spec.defaults["weight_decay"]
    return spec


def build_selected_experiment(args, spec):
    model, model_config = spec.build_model(args)
    train_loader, val_loader, test_loader = spec.build_dataloaders(args)
    metadata = {
        "architecture": spec.architecture,
        "variant": spec.variant,
        "plot_title_prefix": spec.plot_title_prefix,
        "task_type": "single_label",
        **spec.extra_summary_fields,
    }
    if args.dataset == "cadb_elements":
        metadata["task_type"] = "multilabel"
        metadata["label_names"] = list(CADB_ELEMENT_LABELS)
    return model, model_config, train_loader, val_loader, test_loader, metadata
