"""Model catalogue. Use EXPERIMENT_REGISTRY[name] for training and replay."""

import argparse
from dataclasses import dataclass, field
from typing import Any, Callable

import torch.nn as nn
from torchvision import models

# Keep dataset metadata importable here for existing scripts and notebooks.
from datasets.registry import (
    CADB_ELEMENT_LABELS,
    DATASET_DEFAULT_IMAGE_SIZE,
    DATASET_DISPLAY_NAMES,
    DATASET_NUM_CLASSES,
    EXTERNAL_DATASETS,
    NATIVE_VIT_LOADERS,
    SUPPORTED_DATASETS,
    build_resnet18_imagenet_dataloaders,
    build_resnet18_scratch_dataloaders,
    build_vit_family_dataloaders,
    get_dataset_display_name,
    get_dataset_image_size,
    get_dataset_num_classes,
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
    ViTRowColFusionAblation,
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
DEFAULT_MODELS = ["vit_baseline", "vit_learnable_position", "vit_rope"]


def register_experiment(spec: ExperimentSpec):
    if spec.model_name in EXPERIMENT_REGISTRY:
        raise ValueError(f"Duplicate experiment model name: {spec.model_name}")
    EXPERIMENT_REGISTRY[spec.model_name] = spec


def build_vit_model_config(args):
    size = get_dataset_image_size(args)
    patch = 8 if args.dataset in EXTERNAL_DATASETS else 4
    if size <= 0 or size % patch:
        raise ValueError(f"Image size {size} must be a positive multiple of patch size {patch}")
    if args.dataset in NATIVE_VIT_LOADERS and size != DATASET_DEFAULT_IMAGE_SIZE[args.dataset]:
        raise ValueError(f"{args.dataset} ViT loaders use native 32px images; omit --image-size")
    return {
        "img_size": size,
        "patch_size": patch,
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


def _vit(name, model_class, title, *, config=None, variant=None, **metadata):
    """Register a compact ViT. Only config is passed to the constructor."""
    def build(args):
        options = build_vit_model_config(args)
        if model_class in (ViTRoPE, ViTRoPE2D):
            options["rope_base"] = args.rope_base
        options.update(config or {})
        return model_class(**options), options

    metadata.setdefault("position_encoding", name)
    register_experiment(ExperimentSpec(
        model_name=f"vit_{name}", architecture="vit", variant=variant or name,
        plot_title_prefix=f"ViT {title}",
        defaults={"batch_size": 128, "lr": 3e-4, "weight_decay": 0.05},
        build_model=build, build_dataloaders=build_vit_family_dataloaders,
        extra_summary_fields=metadata,
    ))


# Keep registration order stable for --all-models and historical plot ordering.
_vit("baseline", ViTBaseline, "Baseline (No Pos)", position_encoding="none", unfolding="normal_row")
_vit("learnable_position", ViT, "Learnable Position", position_encoding="absolute", unfolding="normal_row")
_vit("rope", ViTRoPE, "RoPE")

_FIXED_GRID = {
    "row_sinusoidal": ViTRowSinusoidal,
    "col_sinusoidal": ViTColSinusoidal,
    "radial_sinusoidal": ViTRadialSinusoidal,
    "additive_sinusoidal": ViTAdditiveSinusoidal,
    "multiplicative_sinusoidal": ViTMultiplicativeSinusoidal,
}


def _grid(name, title):
    _vit(name, _FIXED_GRID[name], title, unfolding="normal_row", position_assignment="sequence_slot")


_grid("row_sinusoidal", "Row-wise Sinusoidal")
_grid("col_sinusoidal", "Column-wise Sinusoidal")
_grid("radial_sinusoidal", "Radial Sinusoidal")
_grid("additive_sinusoidal", "Additive Sinusoidal")
_vit("additive_sinusoidal_shifted", ViTAdditiveSinusoidalShifted, "Additive Sinusoidal Shifted")
_grid("multiplicative_sinusoidal", "Multiplicative Sinusoidal")
_vit("multiplicative_sinusoidal_shifted", ViTMultiplicativeSinusoidalShifted, "Multiplicative Sinusoidal Shifted")

# Full-index baselines are different from the single-axis ablations above.
for axis, label in (("row", "Row"), ("col", "Column")):
    order = f"normal_{axis}"
    _vit(
        f"{axis}_major_sinusoidal_1d", ViTSequenceSinusoidal, f"{label}-major 1D Sinusoidal",
        config={"unfolding": order}, position_encoding="sinusoidal_1d",
        unfolding=order, position_assignment="sequence_slot", positional_parameters_trainable=False,
        position_index_base=0, sinusoidal_base=10000.0, cls_position_encoding="zero",
    )


def _unfoldings(classes, *, aligned):
    orders = {
        "normal_row": "Normal Row", "normal_col": "Normal Column",
        "proper_row": "Proper Row", "proper_col": "Proper Column",
    }
    for order, label in orders.items():
        if not aligned and order == "normal_row":
            continue  # Already registered under the original model name.
        for suffix, cls in classes.items():
            base = EXPERIMENT_REGISTRY[f"vit_{suffix}"]
            name = f"{order}_{suffix}"
            title = f"{label} {base.plot_title_prefix.removeprefix('ViT ')}"
            config = {"unfolding": order}
            if aligned:
                config["position_assignment"] = "coordinate_aligned"
            _vit(
                f"ca_{name}" if aligned else name, cls,
                f"Coordinate-Aligned {title}" if aligned else title,
                variant=f"coordinate_aligned_{name}" if aligned else name,
                config=config, position_encoding=base.extra_summary_fields["position_encoding"],
                unfolding=order, position_assignment=config.get("position_assignment", "sequence_slot"),
            )


_unfoldings({
    "baseline": ViTBaseline, "learnable_position": ViT,
    "row_sinusoidal": ViTRowSinusoidal, "col_sinusoidal": ViTColSinusoidal,
    "multiplicative_sinusoidal": ViTMultiplicativeSinusoidal,
}, aligned=False)
_unfoldings({name: _FIXED_GRID[name] for name in (
    "row_sinusoidal", "col_sinusoidal", "additive_sinusoidal",
    "multiplicative_sinusoidal", "radial_sinusoidal",
)}, aligned=True)

_vit("squared_multiplicative_sinusoidal", ViTSquaredMultiplicativeSinusoidal, "Squared Multiplicative Sinusoidal")
_vit("squared_multiplicative_sinusoidal_shifted", ViTSquaredMultiplicativeSinusoidalShifted,
     "Squared Multiplicative Sinusoidal Shifted")
_vit("normal_col_learnable_multiplicative_sinusoidal", ViTLearnableMultiplicativeSinusoidal,
     "Normal Column Learnable + Multiplicative Sinusoidal", config={"unfolding": "normal_col"},
     position_encoding="learnable_plus_multiplicative_sinusoidal", unfolding="normal_col")

# Fusion heads and their two encoder conventions.
_vit("row_col_latent_fusion", ViTRowColLatentFusion, "Row/Column Latent Fusion",
     fusion="concat_mlp", unfolding="normal_row")
for scheme, head, label in (
    ("axis", "direct", "Axis Direct"),
    ("full_index", "mlp", "Full-Index MLP"),
    ("full_index", "direct", "Full-Index Direct"),
):
    _vit(
        f"row_col_{scheme}_{head}_fusion", ViTRowColFusionAblation, f"Row/Column {label} Fusion",
        config={"encoder_scheme": scheme, "fusion_head": head},
        position_encoding="row_col_axis" if scheme == "axis" else "full_index_sequence",
        fusion=f"concat_{head}", encoder_scheme=scheme, row_unfolding="normal_row",
        col_unfolding="normal_row" if scheme == "axis" else "normal_col",
    )

_vit("row_col_mean_fusion", ViTRowColMeanFusion, "Row/Column Mean Fusion",
     fusion="mean", unfolding="normal_row")
_vit("row_col_mean_mlp_fusion", ViTRowColMeanMLPFusion, "Row/Column Mean MLP Fusion",
     fusion="mean_mlp", unfolding="normal_row")
_vit("row_col_cross_attention_fusion", ViTRowColCrossAttentionFusion,
     "Row/Column Cross-Attention Fusion", fusion="bidirectional_cross_attention", unfolding="normal_row")
_vit("row_col_cross_attention_mlp_head_fusion", ViTRowColCrossAttentionMLPHeadFusion,
     "Row/Column Cross-Attention MLP-Head Fusion",
     fusion="bidirectional_cross_attention_mlp_head", unfolding="normal_row")
_vit("rope_2d", ViTRoPE2D, "RoPE 2D")


# Compatibility for existing direct imports. New code should use the catalogue.
build_vit_learnable_position_model = EXPERIMENT_REGISTRY["vit_learnable_position"].build_model
build_vit_baseline_model = EXPERIMENT_REGISTRY["vit_baseline"].build_model
build_vit_rope_model = EXPERIMENT_REGISTRY["vit_rope"].build_model
build_vit_rope_2d_model = EXPERIMENT_REGISTRY["vit_rope_2d"].build_model
build_vit_row_sinusoidal_model = EXPERIMENT_REGISTRY["vit_row_sinusoidal"].build_model
build_vit_col_sinusoidal_model = EXPERIMENT_REGISTRY["vit_col_sinusoidal"].build_model
build_vit_radial_sinusoidal_model = EXPERIMENT_REGISTRY["vit_radial_sinusoidal"].build_model
build_vit_additive_sinusoidal_model = EXPERIMENT_REGISTRY["vit_additive_sinusoidal"].build_model
build_vit_additive_sinusoidal_shifted_model = EXPERIMENT_REGISTRY["vit_additive_sinusoidal_shifted"].build_model
build_vit_multiplicative_sinusoidal_model = EXPERIMENT_REGISTRY["vit_multiplicative_sinusoidal"].build_model
build_vit_multiplicative_sinusoidal_shifted_model = EXPERIMENT_REGISTRY["vit_multiplicative_sinusoidal_shifted"].build_model
build_vit_squared_multiplicative_sinusoidal_model = EXPERIMENT_REGISTRY["vit_squared_multiplicative_sinusoidal"].build_model
build_vit_squared_multiplicative_sinusoidal_shifted_model = EXPERIMENT_REGISTRY["vit_squared_multiplicative_sinusoidal_shifted"].build_model
build_vit_normal_col_learnable_multiplicative_sinusoidal_model = EXPERIMENT_REGISTRY["vit_normal_col_learnable_multiplicative_sinusoidal"].build_model
build_vit_row_col_latent_fusion_model = EXPERIMENT_REGISTRY["vit_row_col_latent_fusion"].build_model
build_vit_row_col_mean_fusion_model = EXPERIMENT_REGISTRY["vit_row_col_mean_fusion"].build_model
build_vit_row_col_mean_mlp_fusion_model = EXPERIMENT_REGISTRY["vit_row_col_mean_mlp_fusion"].build_model
build_vit_row_col_cross_attention_fusion_model = EXPERIMENT_REGISTRY["vit_row_col_cross_attention_fusion"].build_model
build_vit_row_col_cross_attention_mlp_head_fusion_model = EXPERIMENT_REGISTRY["vit_row_col_cross_attention_mlp_head_fusion"].build_model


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
    for key, value in spec.defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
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
