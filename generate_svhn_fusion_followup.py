"""Plot the completed SVHN core-PE and CIFAR-10 fusion follow-up sweeps."""

import argparse
import json
import os
import statistics
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path("results/matplotlib_cache")))

import matplotlib.pyplot as plt

import generate_final_test_figures as selected_test
import generate_final_thesis_evidence as epoch_figures
from paper_plotting import PAPER_TEXT_COLOR, save_figure_pair, setup_paper_plot_style


SVHN_EXPERIMENT = "svhn_core_pe_9models_5seeds_lr3e4"
FUSION_EXPERIMENT = "cifar10_fusion_full_index_ablation_3models_5seeds_lr3e4"
MAIN_EXPERIMENT = "cifar10_final_vit_models_5seeds"
REPORT_NAME = "svhn_fusion_followup_20261027"
NEW_FUSION_MODELS = (
    "vit_row_col_axis_direct_fusion",
    "vit_row_col_full_index_mlp_fusion",
    "vit_row_col_full_index_direct_fusion",
)
AXIS_MLP = "vit_row_col_latent_fusion"
LEARNABLE = "vit_learnable_position"
FUSION_MODELS = (LEARNABLE, AXIS_MLP, *NEW_FUSION_MODELS)
SVHN_GROUPS = (
    ("(a) Reference and single-axis encodings", (
        "vit_baseline", LEARNABLE, "vit_row_sinusoidal",
        "vit_col_sinusoidal", "vit_radial_sinusoidal",
    )),
    ("(b) Combined row-column encodings", (
        "vit_additive_sinusoidal", "vit_additive_sinusoidal_shifted",
        "vit_multiplicative_sinusoidal", "vit_multiplicative_sinusoidal_shifted",
    )),
)
FUSION_GROUPS = (
    ("(a) Concatenate, MLP, predict", (LEARNABLE, AXIS_MLP,
        "vit_row_col_full_index_mlp_fusion")),
    ("(b) Concatenate, predict directly", (LEARNABLE,
        "vit_row_col_axis_direct_fusion", "vit_row_col_full_index_direct_fusion")),
)
PAIR_CONTRASTS = (
    ("SVHN", "Learnable minus no PE", LEARNABLE, "vit_baseline"),
    ("SVHN", "Learnable minus shifted multiplicative", LEARNABLE,
     "vit_multiplicative_sinusoidal_shifted"),
    ("SVHN", "Column minus row", "vit_col_sinusoidal", "vit_row_sinusoidal"),
    ("CIFAR-10 fusion", "Full-index MLP minus axis MLP",
     "vit_row_col_full_index_mlp_fusion", AXIS_MLP),
    ("CIFAR-10 fusion", "Full-index direct minus axis direct",
     "vit_row_col_full_index_direct_fusion", "vit_row_col_axis_direct_fusion"),
    ("CIFAR-10 fusion", "Axis direct minus axis MLP",
     "vit_row_col_axis_direct_fusion", AXIS_MLP),
    ("CIFAR-10 fusion", "Full-index direct minus full-index MLP",
     "vit_row_col_full_index_direct_fusion", "vit_row_col_full_index_mlp_fusion"),
    ("CIFAR-10 fusion", "Learnable minus full-index MLP",
     LEARNABLE, "vit_row_col_full_index_mlp_fusion"),
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--report-name", default=REPORT_NAME)
    return parser.parse_args()


def check_cross_experiment_config(left, right, label):
    """Check common settings, excluding the intentionally different dataset/model."""
    left_config = next(iter(left.values()))
    right_config = next(iter(right.values()))
    fields = (*selected_test.CONFIG_FIELDS, "num_workers")
    mismatches = [field for field in fields
                  if selected_test.config_value(left_config, field)
                  != selected_test.config_value(right_config, field)]
    if mismatches:
        raise ValueError(f"{label}: unmatched protocol fields: {mismatches}")
    return list(fields)


def check_shared_architecture(rows):
    """Verify that model-independent backbone dimensions match in all runs."""
    fields = (
        "img_size", "patch_size", "in_channels", "num_classes", "embed_dim",
        "num_blocks", "num_heads", "mlp_hidden_dim", "embedding_dropout",
        "attention_dropout", "projection_dropout", "mlp_dropout",
    )
    observed = {field: set() for field in fields}
    for row in rows:
        summary_path = Path(row["summary_path"])
        config_path = summary_path.with_name(
            summary_path.name.replace("_summary.json", "_config.json")
        )
        model_config = json.loads(config_path.read_text(encoding="utf-8"))["model"]
        for field in fields:
            observed[field].add(json.dumps(model_config[field], sort_keys=True))
    mismatches = {field: sorted(values) for field, values in observed.items()
                  if len(values) != 1}
    if mismatches:
        raise ValueError(f"Backbone configurations differ: {mismatches}")
    return list(fields)


def write_table(path, title, summaries, include_parameters=False):
    lines = [
        f"# {title}", "",
        "Five seeds (42–46), fixed split seed 42. Test metrics are from the "
        "validation-selected checkpoint only. ± is a 95% t confidence-interval "
        "half-width (df = 4).", "",
    ]
    if include_parameters:
        lines += ["| Variant | Parameters | Test accuracy (%) | Test loss |",
                  "|---|---:|---:|---:|"]
    else:
        lines += ["| Variant | Test accuracy (%) | Test loss |",
                  "|---|---:|---:|"]
    for item in summaries:
        parameters = (f"{item['trainable_parameters']:,} | "
                      if include_parameters else "")
        lines.append(
            f"| {item['model_label']} | {parameters}"
            f"{item['mean_test_acc_pct']:.3f} ± "
            f"{item['ci95_half_width_test_acc_pp']:.3f} | "
            f"{item['mean_test_loss']:.4f} ± "
            f"{item['ci95_half_width_test_loss']:.4f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_cross_dataset_ranks(report_dir, cifar_summary, svhn_summary):
    cifar = {row["model"]: row for row in cifar_summary}
    svhn = {row["model"]: row for row in svhn_summary}
    cifar_rank = {row["model"]: rank for rank, row in enumerate(
        sorted(cifar_summary, key=lambda row: row["mean_test_acc_pct"], reverse=True), 1
    )}
    svhn_rank = {row["model"]: rank for rank, row in enumerate(
        sorted(svhn_summary, key=lambda row: row["mean_test_acc_pct"], reverse=True), 1
    )}
    rows = []
    for model in selected_test.CORE_MODELS:
        rows.append({
            "model": model, "model_label": cifar[model]["model_label"],
            "cifar10_rank": cifar_rank[model],
            "cifar10_test_acc_pct": cifar[model]["mean_test_acc_pct"],
            "cifar10_ci95_half_width_pp": cifar[model]["ci95_half_width_test_acc_pp"],
            "svhn_rank": svhn_rank[model],
            "svhn_test_acc_pct": svhn[model]["mean_test_acc_pct"],
            "svhn_ci95_half_width_pp": svhn[model]["ci95_half_width_test_acc_pp"],
        })
    selected_test.write_csv(report_dir / "core_cross_dataset_ranks.csv", rows)
    lines = [
        "# Core PE ranking across CIFAR-10 and SVHN", "",
        "Rank is computed *within* each dataset from the five-seed mean "
        "selected-checkpoint test accuracy. Absolute accuracies across datasets "
        "should not be compared as if task difficulty and preprocessing were equal. "
        "± denotes the 95% t confidence-interval half-width.", "",
        "| Variant | CIFAR-10 rank | CIFAR-10 test accuracy (%) | SVHN rank | SVHN test accuracy (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model_label']} | {row['cifar10_rank']} | "
            f"{row['cifar10_test_acc_pct']:.3f} ± "
            f"{row['cifar10_ci95_half_width_pp']:.3f} | "
            f"{row['svhn_rank']} | {row['svhn_test_acc_pct']:.3f} ± "
            f"{row['svhn_ci95_half_width_pp']:.3f} |"
        )
    (report_dir / "core_cross_dataset_ranks.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def paired_effects(rows, contrasts):
    by_key = {(row["model"], row["seed"]): row for row in rows}
    result = []
    for dataset, label, first, second in contrasts:
        deltas = [100.0 * (by_key[first, seed]["test_acc"]
                           - by_key[second, seed]["test_acc"])
                  for seed in selected_test.SEEDS]
        mean = statistics.mean(deltas)
        ci = selected_test.ci95(deltas)
        result.append({
            "comparison": dataset, "contrast": label,
            "first_model": first, "second_model": second,
            "mean_difference_pp": mean, "sample_sd_pp": statistics.stdev(deltas),
            "ci95_half_width_pp": ci, "ci95_lower_pp": mean - ci,
            "ci95_upper_pp": mean + ci,
            **{f"seed_{seed}_difference_pp": value
               for seed, value in zip(selected_test.SEEDS, deltas)},
        })
    return result


def plot_epoch_comparison(curves, groups, metric, title, path):
    setup_paper_plot_style()
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.1), sharey=True)
    all_low, all_high = [], []
    for axis, (panel_title, models) in zip(axes, groups):
        for index, model in enumerate(models):
            low, high = epoch_figures.plot_model_curve(
                axis, curves, "comparison", model, index, metric
            )
            all_low.extend(low)
            all_high.extend(high)
        epoch_figures.clean_epoch_axis(axis, metric, panel_title)
        axis.legend(frameon=False, loc="lower right" if metric == "val_acc"
                    else "upper right", fontsize=8)
    lower = min(all_low)
    upper = max(all_high)
    margin = max(0.08 * (upper - lower), 0.02)
    for axis in axes:
        axis.set_ylim(max(0.0, lower - margin), upper + margin)
    figure.suptitle(title, y=1.01)
    paths = save_figure_pair(figure, path)
    plt.close(figure)
    return {key: str(value) for key, value in paths.items()}


def plot_selected_test_table(summaries, title, path, include_parameters=False):
    """Create an attachable visual table; the matching CSV/Markdown stays canonical."""
    setup_paper_plot_style()
    headers = ["Variant"]
    if include_parameters:
        headers.append("Parameters")
    headers += ["Test accuracy (%)", "Test loss"]
    cells = []
    for item in summaries:
        row = [item["model_label"]]
        if include_parameters:
            row.append(f"{item['trainable_parameters']:,}")
        row += [
            f"{item['mean_test_acc_pct']:.3f} ± "
            f"{item['ci95_half_width_test_acc_pp']:.3f}",
            f"{item['mean_test_loss']:.4f} ± "
            f"{item['ci95_half_width_test_loss']:.4f}",
        ]
        cells.append(row)
    figure, axis = plt.subplots(figsize=(10.4, 1.7 + 0.43 * len(cells)))
    axis.axis("off")
    widths = ([0.43, 0.16, 0.22, 0.19] if include_parameters
              else [0.48, 0.28, 0.24])
    table = axis.table(
        cellText=cells, colLabels=headers, colWidths=widths,
        cellLoc="left", colLoc="left", bbox=(0.0, 0.13, 1.0, 0.75)
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.2)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("none")
        cell.set_facecolor("#edf2f7" if row == 0 else
                           ("white" if row % 2 else "#f8fafc"))
        cell.get_text().set_color(PAPER_TEXT_COLOR)
        if row == 0:
            cell.get_text().set_weight("bold")
        if col > 0:
            cell.get_text().set_ha("right")
    axis.plot([0, 1], [0.88, 0.88], transform=axis.transAxes,
              color=PAPER_TEXT_COLOR, linewidth=0.9)
    axis.plot([0, 1], [0.13, 0.13], transform=axis.transAxes,
              color=PAPER_TEXT_COLOR, linewidth=0.9)
    figure.text(0.04, 0.96, title, ha="left", va="top",
                fontsize=12, weight="bold", color=PAPER_TEXT_COLOR)
    figure.text(0.04, 0.035,
                "Five seeds (42–46), fixed split seed 42; validation-selected "
                "checkpoint test. ± = 95% t CI half-width.",
                ha="left", va="bottom", fontsize=8.5, color=PAPER_TEXT_COLOR)
    paths = save_figure_pair(figure, path)
    plt.close(figure)
    return {key: str(value) for key, value in paths.items()}


def main():
    args = parse_args()
    report_dir = args.results_dir / "reports" / args.report_name
    figure_dir = report_dir / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)

    svhn, svhn_configs, _ = selected_test.load_experiment(
        args.results_dir, SVHN_EXPERIMENT, selected_test.CORE_MODELS
    )
    fusion_new, fusion_configs, _ = selected_test.load_experiment(
        args.results_dir, FUSION_EXPERIMENT, NEW_FUSION_MODELS
    )
    main_rows, main_configs, _ = selected_test.load_experiment(
        args.results_dir, MAIN_EXPERIMENT,
        (*selected_test.CORE_MODELS, AXIS_MLP)
    )
    selected_test.validate_uniform_config(SVHN_EXPERIMENT, svhn_configs)
    selected_test.validate_uniform_config(FUSION_EXPERIMENT, fusion_configs)
    selected_test.validate_uniform_config(MAIN_EXPERIMENT, main_configs)
    shared_fields = check_cross_experiment_config(
        main_configs, fusion_configs, "Historical versus new CIFAR-10 fusion"
    )
    architecture_fields = check_shared_architecture(
        svhn + main_rows + fusion_new
    )
    # The CIFAR-10 main suite contains both the reference and the older axis+MLP cell.
    fusion = [row for row in main_rows if row["model"] in (LEARNABLE, AXIS_MLP)]
    fusion.extend(fusion_new)

    svhn_summary = selected_test.summarise_models(svhn, selected_test.CORE_MODELS)
    cifar_summary = selected_test.summarise_models(
        main_rows, selected_test.CORE_MODELS
    )
    fusion_summary = selected_test.summarise_models(
        fusion, FUSION_MODELS, include_parameters=True
    )
    for name, rows in (
        ("svhn_core_selected_test", svhn_summary),
        ("cifar10_core_reference_selected_test", cifar_summary),
        ("cifar10_fusion_selected_test", fusion_summary),
    ):
        selected_test.write_csv(report_dir / f"{name}.csv", rows)
    write_table(report_dir / "svhn_core_selected_test.md",
                "SVHN core positional encodings: selected test", svhn_summary)
    write_table(report_dir / "cifar10_fusion_selected_test.md",
                "CIFAR-10 row/column fusion ablation: selected test",
                fusion_summary, include_parameters=True)
    write_cross_dataset_ranks(report_dir, cifar_summary, svhn_summary)

    paired = paired_effects(svhn, PAIR_CONTRASTS[:3])
    paired += paired_effects(fusion, PAIR_CONTRASTS[3:])
    selected_test.write_csv(report_dir / "paired_test_accuracy_effects.csv", paired)

    figure_paths = {
        "svhn_core_selected_test_table": plot_selected_test_table(
            svhn_summary, "SVHN: core PE selected-checkpoint test comparison",
            figure_dir / "svhn_core_selected_test_table.png"
        ),
        "cifar10_fusion_selected_test_table": plot_selected_test_table(
            fusion_summary, "CIFAR-10: row/column fusion selected-test comparison",
            figure_dir / "cifar10_fusion_selected_test_table.png",
            include_parameters=True,
        ),
    }
    for prefix, rows, groups, title in (
        ("svhn_core", svhn, SVHN_GROUPS,
         "SVHN core positional encodings: validation trajectories"),
        ("cifar10_fusion", fusion, FUSION_GROUPS,
         "CIFAR-10 row/column fusion ablation: validation trajectories"),
    ):
        for metric in ("val_acc", "val_loss"):
            specs = epoch_figures.specs_for_models(
                rows, tuple(dict.fromkeys(model for _, models in groups
                                               for model in models)),
                condition="comparison",
            )
            curves = epoch_figures.aggregate_epoch_curves(specs, metric)
            selected_test.write_csv(
                report_dir / f"{prefix}_{metric}_epoch_mean_ci95.csv", curves
            )
            stem = f"{prefix}_validation_{'accuracy' if metric == 'val_acc' else 'loss'}_epoch"
            figure_paths[stem] = plot_epoch_comparison(
                curves, groups, metric, title,
                figure_dir / f"{stem}.png"
            )

    manifest = {
        "seeds": list(selected_test.SEEDS),
        "split_seed": 42,
        "test_protocol": "selected_checkpoint_only",
        "ci95": "mean ± 2.7764451051977987 × sample_sd / sqrt(5)",
        "svhn_experiment": SVHN_EXPERIMENT,
        "fusion_experiment": FUSION_EXPERIMENT,
        "historical_reference_experiment": MAIN_EXPERIMENT,
        "cross_fusion_protocol_fields_checked": shared_fields,
        "shared_backbone_fields_checked": architecture_fields,
        "svhn_augmentation": "RandomCrop(32,padding=4), no horizontal flip",
        "cifar10_augmentation": "RandomCrop(32,padding=4), RandomHorizontalFlip",
        "notes": [
            "Epoch figures use validation metrics only, over each model's common five-seed epoch range.",
            "Full-index fusion changes both token order and assigned PE semantics; it is not a pure unfolding-order intervention.",
            "The same training seed also affects stochastic training, so seed CIs are not split-to-split generalisation intervals.",
        ],
        "figures": figure_paths,
    }
    (report_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (report_dir / "figure_captions.md").write_text(
        "# Suggested figure captions\n\n"
        "- SVHN core PE validation accuracy/loss: Curves are five-seed means "
        "(seeds 42–46); shading is the pointwise 95% t confidence interval. "
        "Each model ends at its last common epoch across the five runs. "
        "The held-out test set was evaluated only after validation selected "
        "the checkpoint.\n"
        "- CIFAR-10 row/column fusion validation accuracy/loss: Curves use "
        "the same five-seed aggregation. The historical axis+MLP and "
        "single-branch learnable references share the audited training "
        "protocol with the three new fusion variants. Full-index variants "
        "change both token order and assigned positional vectors. Final "
        "model comparisons are reported separately in the selected-test "
        "accuracy/loss table.\n",
        encoding="utf-8",
    )
    print(f"Wrote report to {report_dir}")
    for stem, paths in figure_paths.items():
        print(f"{stem}: {paths['png']}")


if __name__ == "__main__":
    main()
