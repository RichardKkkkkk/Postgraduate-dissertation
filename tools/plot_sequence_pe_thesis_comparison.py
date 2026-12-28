"""Add sequence-index PE baselines to the thesis Figure 6/7 comparisons."""
import csv
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from generate_final_thesis_evidence import (
    CORE_GROUPS, SHIFT_MODELS, aggregate_epoch_curves, plot_model_curve,
    clean_epoch_axis, pad_y_limits,
)
from paper_plotting import (
    PAPER_EPOCH_PANEL_FIGSIZE, PAPER_FIGSIZE, get_model_label,
    setup_paper_plot_style, save_figure_pair, plt,
)

NEW = ("vit_row_major_sinusoidal_1d", "vit_col_major_sinusoidal_1d")
EXPERIMENT = ROOT / "results/cifar10_sequence_sinusoidal_2models_5seeds_lr3e4"
OUTPUT = EXPERIMENT / "reports/thesis_figures_6_7_comparison"
LABELS = {
    NEW[0]: "Row-major 1D PE (new)", NEW[1]: "Column-major 1D PE (new)",
    "vit_row_sinusoidal": "Shared-row PE (original)",
    "vit_col_sinusoidal": "Shared-column PE (original)",
}
T = 2.7764451051977987


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    models = tuple(dict.fromkeys([m for _, group in CORE_GROUPS for m in group] + list(NEW)))
    specs, sources, test_rows = [], [], []
    reference = None
    for model in models:
        base = EXPERIMENT if model in NEW else ROOT / "results/cifar10_final_vit_models_5seeds"
        prefix = "seq1d" if model in NEW else "cifar10final"
        for seed in range(42, 47):
            summary_path = base / "metrics" / model / f"{prefix}_{model}_seed{seed}_summary.json"
            config_path = summary_path.with_name(summary_path.name.replace("_summary.json", "_config.json"))
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if reference is None:
                reference = config
            assert config["training"]["seed"] == seed
            for section in ("dataset", "training", "model"):
                for key, value in reference[section].items():
                    if key not in ("seed", "unfolding", "data_dir"):
                        assert config[section].get(key) == value, (model, seed, section, key)
            expected_order = "normal_col" if model == NEW[1] else "normal_row"
            assert config["model"].get("unfolding", "normal_row") == expected_order
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            selected = summary["selected_model"]
            test_rows.append(dict(model=model, seed=seed, selected_epoch=selected["epoch"],
                                  test_accuracy_percent=100 * selected["test_acc"],
                                  test_loss=selected["test_loss"], source_summary=str(summary_path)))
            specs.append(dict(condition="comparison", series=model, seed=seed,
                              row=dict(summary_path=str(summary_path), model=model, seed=seed)))
            sources.append(dict(summary=str(summary_path), config=str(config_path),
                                metrics=str(summary_path).replace("_summary.json", "_metrics.csv")))
    curves = {metric: aggregate_epoch_curves(specs, metric) for metric in ("val_acc", "val_loss")}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "epoch_mean_95ci.csv", curves["val_acc"] + curves["val_loss"])
    write_csv(OUTPUT / "selected_test_per_seed.csv", test_rows)
    test_summary = []
    for model in models:
        record = dict(model=model, label=LABELS.get(model, get_model_label(model)), n=5)
        for metric in ("test_accuracy_percent", "test_loss"):
            values = [row[metric] for row in test_rows if row["model"] == model]
            assert len(values) == 5 and all(math.isfinite(x) for x in values)
            record[f"{metric}_mean"] = statistics.mean(values)
            record[f"{metric}_ci95"] = T * statistics.stdev(values) / math.sqrt(5)
        test_summary.append(record)
    write_csv(OUTPUT / "selected_test_mean_95ci.csv", test_summary)
    setup_paper_plot_style()
    for metric in ("val_acc", "val_loss"):
        for number, groups, size in (
            (6, tuple((title, group + NEW) for title, group in CORE_GROUPS), PAPER_EPOCH_PANEL_FIGSIZE),
            (7, (("Shifted and unshifted PE with new baselines", SHIFT_MODELS + NEW),), PAPER_FIGSIZE),
        ):
            fig, axes = plt.subplots(1, len(groups), figsize=size, squeeze=False, sharey=True)
            for axis, (title, group) in zip(axes.flat, groups):
                lows, highs = [], []
                for index, model in enumerate(group):
                    lo, hi = plot_model_curve(axis, curves[metric], "comparison", model, index, metric,
                                              LABELS.get(model, get_model_label(model)))
                    lows.extend(lo)
                    highs.extend(hi)
                clean_epoch_axis(axis, metric, title)
                pad_y_limits(axis, lows, highs, lower_bound=0)
                axis.set_xlim(left=1)
                axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
            fig.suptitle(f"CIFAR-10: Figure {number} comparison", fontweight="bold")
            save_figure_pair(fig, OUTPUT / f"figure{number}_{metric}_with_sequence_pe.png")
            plt.close(fig)
    manifest = dict(seeds=list(range(42, 47)), split_seed=42, sources=sources,
                    config_audit=f"{len(specs)} runs checked: common data, training and backbone fields match. Intended ordering differences retained.",
                    common_last_epoch={m: max(r["epoch"] for r in curves["val_acc"] if r["series"] == m) for m in models},
                    caption="CIFAR-10 validation trajectories with new row-major and column-major fixed 1D sinusoidal PE baselines added to the original Figure 6/7 model groups. Lines represent five-seed means and shading represents pointwise 95% t confidence intervals (df=4). Each model ends at its five-seed common last epoch. No smoothing, extrapolation or per-epoch test evaluation is used. Final performance must be compared using selected-checkpoint test results, provided in the accompanying table. These fixed sinusoidal baselines are not the original ViT's learned absolute embeddings.")
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(manifest["config_audit"])
    print(json.dumps(test_summary, indent=2))
    print(OUTPUT)


if __name__ == "__main__":
    main()
