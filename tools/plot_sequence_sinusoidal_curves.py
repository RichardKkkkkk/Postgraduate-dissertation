"""Plot the completed sequence-PE sweep without changing source results."""
import csv
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from generate_final_thesis_evidence import aggregate_epoch_curves, plot_model_curve, pad_y_limits
from paper_plotting import (
    PAPER_FACET_FIGSIZE, PAPER_EPOCH_PANEL_FIGSIZE,
    setup_paper_plot_style, finish_epoch_axis, save_figure_pair, plt,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-axis-baselines", action="store_true",
                        help="Include the original shared-row and shared-column fixed PEs.")
    args = parser.parse_args()
    experiment = ROOT / "results/cifar10_sequence_sinusoidal_2models_5seeds_lr3e4"
    output = experiment / "reports" / ("epoch_comparison_with_axis" if args.include_axis_baselines else "epoch_comparison")
    output.mkdir(parents=True, exist_ok=True)
    models = ("vit_row_major_sinusoidal_1d", "vit_col_major_sinusoidal_1d")
    labels = ("Row-major 1D PE (new)", "Column-major 1D PE (new)")
    if args.include_axis_baselines:
        models += ("vit_row_sinusoidal", "vit_col_sinusoidal")
        labels += ("Shared-row PE (original)", "Shared-column PE (original)")
    specs, sources = [], []
    reference = json.loads((experiment / "metrics/vit_row_major_sinusoidal_1d/seq1d_vit_row_major_sinusoidal_1d_seed42_config.json").read_text(encoding="utf-8"))
    for model in models:
        for seed in range(42, 47):
            old = model in ("vit_row_sinusoidal", "vit_col_sinusoidal")
            source_experiment = ROOT / "results/cifar10_final_vit_models_5seeds" if old else experiment
            prefix = "cifar10final" if old else "seq1d"
            summary = source_experiment / "metrics" / model / f"{prefix}_{model}_seed{seed}_summary.json"
            assert summary.exists(), summary
            config = json.loads(summary.with_name(summary.name.replace("_summary.json", "_config.json")).read_text(encoding="utf-8"))
            assert config["training"]["seed"] == seed
            for section in ("dataset", "training", "model"):
                for key, value in reference[section].items():
                    if key in ("seed", "unfolding", "data_dir"):
                        continue
                    assert config[section].get(key) == value, (model, seed, section, key)
            specs.append(dict(condition="full", series=model, seed=seed,
                              row=dict(summary_path=str(summary), model=model, seed=seed)))
            sources.append(str(summary.with_name(summary.name.replace("_summary.json", "_metrics.csv"))))
    metrics = ("train_acc", "val_acc", "train_loss", "val_loss")
    curves = {metric: aggregate_epoch_curves(specs, metric) for metric in metrics}
    records = [row for metric in metrics for row in curves[metric]]
    assert all(row["num_seeds"] == 5 for row in records)
    with (output / "epoch_mean_95ci.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    setup_paper_plot_style()
    titles = dict(train_acc="Training accuracy", val_acc="Validation accuracy",
                  train_loss="Training loss", val_loss="Validation loss")
    for name, selected, layout, size in (
        ("sequence_pe_training_curves", metrics, (2, 2), PAPER_FACET_FIGSIZE),
        ("sequence_pe_validation_curves", ("val_acc", "val_loss"), (1, 2), PAPER_EPOCH_PANEL_FIGSIZE),
    ):
        figure, axes = plt.subplots(*layout, figsize=size)
        for axis, metric in zip(axes.flat, selected):
            lower, upper = [], []
            for index, model in enumerate(models):
                lo, hi = plot_model_curve(axis, curves[metric], "full", model, index, metric, labels[index])
                lower.extend(lo)
                upper.extend(hi)
            finish_epoch_axis(axis, metric, titles[metric], show_legend=False)
            pad_y_limits(axis, lower, upper, lower_bound=0)
            axis.set_xlim(left=1)
        handles, legend_labels = axes.flat[0].get_legend_handles_labels()
        figure.legend(handles, legend_labels, loc="lower center", ncol=2, frameon=False,
                      bbox_to_anchor=(0.5, -0.065))
        figure.suptitle("CIFAR-10: fixed positional encodings", fontweight="bold")
        figure.text(0.5, -0.088, "Five-seed mean with 95% CI. Each curve uses only epochs recorded for all five seeds.", ha="center")
        save_figure_pair(figure, output / f"{name}.png")
        plt.close(figure)
    manifest = dict(seeds=list(range(42, 47)), source_csvs=sources,
                    method="Pointwise mean +/- t(0.975,4) * sample SD / sqrt(5). No smoothing or extrapolation.",
                    common_last_epoch={model: max(row["epoch"] for row in records if row["series"] == model) for model in models},
                    models=list(models), labels=list(labels), config_check="Shared dataset, training and backbone fields match, excluding intended unfolding differences.",
                    caption="CIFAR-10 learning curves for fixed positional encodings. New models use distinct sequence-index PEs for row-major or column-major ordering. Original axis baselines, when included, share one PE within each physical row or column. Lines show five-seed means and shading shows pointwise 95% t confidence intervals. Each model is truncated to its five-seed common epoch range. These are training/validation metrics, not test-set performance.")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(dict(output=str(output), common_last_epoch=manifest["common_last_epoch"])))


if __name__ == "__main__":
    main()
