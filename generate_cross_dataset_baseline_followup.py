"""Audit and plot the completed row/column and CIFAR-100 shift follow-up."""

import argparse
import json
from pathlib import Path

import generate_final_test_figures as selected_test
import generate_final_thesis_evidence as epoch_figures
import generate_svhn_fusion_followup as prior


SVHN_OLD = "svhn_core_pe_9models_5seeds_lr3e4"
SVHN_NEW = "svhn_sequence_sinusoidal_2models_5seeds_lr3e4"
C100_OLD = "cifar100_4models_5seeds_lr3e4"
C100_NEW = "cifar100_sequence_shift_ablation_4models_5seeds_lr3e4"
ROW1D = "vit_row_major_sinusoidal_1d"
COL1D = "vit_col_major_sinusoidal_1d"
NEW_SEQUENCE = (ROW1D, COL1D)
C100_NEW_MODELS = (
    ROW1D, COL1D, "vit_additive_sinusoidal", "vit_multiplicative_sinusoidal"
)
C100_MODELS = (
    "vit_baseline", "vit_learnable_position", ROW1D, COL1D,
    "vit_additive_sinusoidal", "vit_additive_sinusoidal_shifted",
    "vit_multiplicative_sinusoidal", "vit_multiplicative_sinusoidal_shifted",
)
SVHN_MODELS = (*selected_test.CORE_MODELS, *NEW_SEQUENCE)
SVHN_GROUPS = (
    ("(a) Single-axis encodings: same row-major patch order", (
        "vit_learnable_position", "vit_row_sinusoidal", "vit_col_sinusoidal",
    )),
    ("(b) Full-index 1D encodings: different patch orders", (
        "vit_learnable_position", ROW1D, COL1D,
    )),
)
C100_GROUPS = (
    ("(a) References and full-index 1D baselines", (
        "vit_baseline", "vit_learnable_position", ROW1D, COL1D,
    )),
    ("(b) Additive and multiplicative shifts", (
        "vit_additive_sinusoidal", "vit_additive_sinusoidal_shifted",
        "vit_multiplicative_sinusoidal", "vit_multiplicative_sinusoidal_shifted",
    )),
)
SVHN_CONTRASTS = (
    ("SVHN", "Column-major 1D minus row-major 1D", COL1D, ROW1D),
    ("SVHN", "Learnable minus column-major 1D", "vit_learnable_position", COL1D),
)
C100_CONTRASTS = (
    ("CIFAR-100", "Column-major 1D minus row-major 1D", COL1D, ROW1D),
    ("CIFAR-100", "Shifted additive minus additive",
     "vit_additive_sinusoidal_shifted", "vit_additive_sinusoidal"),
    ("CIFAR-100", "Shifted multiplicative minus multiplicative",
     "vit_multiplicative_sinusoidal_shifted", "vit_multiplicative_sinusoidal"),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--report-name", default="cross_dataset_baselines_20261030")
    return parser.parse_args()


def check_checkpoints(rows):
    missing = []
    for row in rows:
        summary = json.loads(Path(row["summary_path"]).read_text(encoding="utf-8"))
        checkpoint = Path(summary["selected_model"]["checkpoint_path"])
        if not checkpoint.is_file():
            missing.append(str(checkpoint))
    if missing:
        raise FileNotFoundError(f"Missing selected checkpoints: {missing}")


def build_curves(rows, models, metric, report_dir, stem):
    specs = epoch_figures.specs_for_models(rows, models, condition="comparison")
    curves = epoch_figures.aggregate_epoch_curves(specs, metric)
    selected_test.write_csv(report_dir / f"{stem}_{metric}_epoch_mean_ci95.csv", curves)
    return curves


def main():
    args = parse_args()
    report_dir = args.results_dir / "reports" / args.report_name
    figures_dir = report_dir / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)

    svhn_old, svhn_old_config, _ = selected_test.load_experiment(
        args.results_dir, SVHN_OLD, selected_test.CORE_MODELS
    )
    svhn_new, svhn_new_config, _ = selected_test.load_experiment(
        args.results_dir, SVHN_NEW, NEW_SEQUENCE
    )
    c100_old, c100_old_config, _ = selected_test.load_experiment(
        args.results_dir, C100_OLD, selected_test.CIFAR100_MODELS
    )
    c100_new, c100_new_config, _ = selected_test.load_experiment(
        args.results_dir, C100_NEW, C100_NEW_MODELS
    )
    for name, configs in (
        (SVHN_OLD, svhn_old_config), (SVHN_NEW, svhn_new_config),
        (C100_OLD, c100_old_config), (C100_NEW, c100_new_config),
    ):
        selected_test.validate_uniform_config(name, configs)
    svhn_fields = prior.check_cross_experiment_config(
        svhn_old_config, svhn_new_config, "SVHN old/new"
    )
    c100_fields = prior.check_cross_experiment_config(
        c100_old_config, c100_new_config, "CIFAR-100 old/new"
    )
    svhn_rows = svhn_old + svhn_new
    c100_rows = c100_old + c100_new
    svhn_arch = prior.check_shared_architecture(svhn_rows)
    c100_arch = prior.check_shared_architecture(c100_rows)
    check_checkpoints(svhn_rows + c100_rows)

    figures = {}
    for tag, rows, models, groups, dataset in (
        ("svhn", svhn_rows, SVHN_MODELS, SVHN_GROUPS, "SVHN"),
        ("cifar100", c100_rows, C100_MODELS, C100_GROUPS, "CIFAR-100"),
    ):
        summary = selected_test.summarise_models(rows, models)
        selected_test.write_csv(report_dir / f"{tag}_selected_test_summary.csv", summary)
        selected_test.write_csv(report_dir / f"{tag}_selected_test_per_seed.csv",
                                selected_test.per_seed_export(rows))
        prior.write_table(report_dir / f"{tag}_selected_test_table.md",
                          f"{dataset}: selected-checkpoint test comparison", summary)
        figures[f"{tag}_selected_test_table"] = prior.plot_selected_test_table(
            summary, f"{dataset}: selected-checkpoint test comparison",
            figures_dir / f"{tag}_selected_test_table.png",
        )
        for metric in ("val_acc", "val_loss"):
            curves = build_curves(rows, tuple(dict.fromkeys(
                model for _, group in groups for model in group
            )), metric, report_dir, tag)
            stem = f"{tag}_validation_{'accuracy' if metric == 'val_acc' else 'loss'}_epoch"
            figures[stem] = prior.plot_epoch_comparison(
                curves, groups, metric,
                f"{dataset}: baseline and positional-encoding validation trajectories",
                figures_dir / f"{stem}.png",
            )

    effects = prior.paired_effects(svhn_rows, SVHN_CONTRASTS)
    effects += prior.paired_effects(c100_rows, C100_CONTRASTS)
    selected_test.write_csv(report_dir / "paired_test_accuracy_effects.csv", effects)
    manifest = {
        "experiments": [SVHN_OLD, SVHN_NEW, C100_OLD, C100_NEW],
        "seeds": list(selected_test.SEEDS),
        "split_seed": 42,
        "test_protocol": "selected_checkpoint_only",
        "svhn_cross_experiment_fields_checked": svhn_fields,
        "cifar100_cross_experiment_fields_checked": c100_fields,
        "svhn_backbone_fields_checked": svhn_arch,
        "cifar100_backbone_fields_checked": c100_arch,
        "selected_checkpoints_verified": len(svhn_rows + c100_rows),
        "notes": [
            "Single-axis row/column PE is not row-/column-major unfolding.",
            "Epoch figures show only validation metrics and pointwise five-seed 95% t intervals.",
            "All final comparisons use selected-checkpoint test metrics; paired CIs use within-seed differences.",
        ],
        "figures": figures,
    }
    (report_dir / "followup_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Wrote {report_dir}; audited {len(svhn_rows)} SVHN and {len(c100_rows)} CIFAR-100 runs")


if __name__ == "__main__":
    main()
