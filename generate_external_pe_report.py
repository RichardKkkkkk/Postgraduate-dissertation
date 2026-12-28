"""Export audited positional encoding comparisons and one supervisor PDF."""

import argparse
import json
from pathlib import Path

import generate_final_test_figures as test_results
import generate_final_thesis_evidence as epochs
import generate_svhn_fusion_followup as previous
from datasets.external_pe_data import EXTERNAL_DATASETS, SPLIT_PROTOCOLS
from paper_plotting import (PAPER_FIGSIZE, get_model_label, place_comparison_legend,
                            plt, save_figure_pair, setup_paper_plot_style)
from run_external_pe_benchmark import MODELS, OUTPUT, audit_existing, experiment_name


HISTORICAL = {
    "cifar10": ("CIFAR-10", "cifar10_sequence_sinusoidal_2models_5seeds_lr3e4",
                "cifar10_final_vit_models_5seeds"),
    "svhn": ("SVHN", "svhn_sequence_sinusoidal_2models_5seeds_lr3e4",
             "svhn_core_pe_9models_5seeds_lr3e4"),
}


def load(dataset):
    if dataset in HISTORICAL:
        label, order_suite, other_suite = HISTORICAL[dataset]
        left, left_cfg, _ = test_results.load_experiment(Path("results"), order_suite, MODELS[:2])
        right, right_cfg, _ = test_results.load_experiment(Path("results"), other_suite, MODELS[2:])
        previous.check_cross_experiment_config(left_cfg, right_cfg, dataset)
        sources = [order_suite, other_suite]
        rows, configs = left + right, left_cfg | right_cfg
        notes = "Historical reference: 32 px inputs / 4 px patches; original preprocessing."
    else:
        label, _, sizes = EXTERNAL_DATASETS[dataset]
        if audit_existing(dataset) != len(MODELS) * len(test_results.SEEDS):
            raise ValueError(f"Cannot report an incomplete matrix: {dataset}")
        sources = [experiment_name(dataset)]
        rows, configs, _ = test_results.load_experiment(Path("results"), sources[0], MODELS)
        counts = " / ".join(f"{size:,}" for size in sizes)
        notes = (f"64 px inputs / 8 px patches. Train / validation / test: {counts}. "
                 f"Split: {SPLIT_PROTOCOLS[dataset].replace('_', ' ')}.")
    test_results.validate_uniform_config(dataset, configs, ignored=())
    previous.check_shared_architecture(rows)
    if {item["dataset"] for item in rows} != {dataset}:
        raise ValueError(f"Unexpected dataset ID in {dataset} summaries")
    return label, rows, sources, notes


def plot_curve(rows, label, dataset, metric, folder):
    tag = f"{dataset}_{metric}_epoch"
    curves = epochs.aggregate_epoch_curves(epochs.specs_for_models(rows, MODELS), metric)
    test_results.write_csv(folder / f"{tag}.csv", curves)
    setup_paper_plot_style()
    figure, axis = plt.subplots(figsize=PAPER_FIGSIZE)
    low, high = [], []
    for i, name in enumerate(MODELS):
        a, b = epochs.plot_model_curve(axis, curves, "default", name, i, metric)
        low.extend(a)
        high.extend(b)
    epochs.clean_epoch_axis(axis, metric, label)
    epochs.pad_y_limits(axis, low, high, lower_bound=0)
    place_comparison_legend(axis, len(MODELS))
    files = save_figure_pair(figure, folder / "figures" / f"{tag}.png")
    plt.close(figure)
    return files


def export_pdf(results, path):
    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    doc = SimpleDocTemplate(str(path), pagesize=A4, topMargin=38, bottomMargin=36,
                            leftMargin=43, rightMargin=43, title="Positional encoding across datasets")
    style = getSampleStyleSheet()
    flow = []

    def show(text, template="BodyText"):
        flow.append(Paragraph(text, style[template]))

    def table(headers, rows, widths, first_numeric=1):
        grid = Table([headers, *rows], colWidths=widths, hAlign="LEFT", repeatRows=1)
        grid.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("LINEABOVE", (0, 0), (-1, 0), .8, colors.HexColor("#334155")),
            ("LINEBELOW", (0, 0), (-1, 0), .45, colors.HexColor("#94a3b8")),
            ("LINEBELOW", (0, -1), (-1, -1), .8, colors.HexColor("#334155")),
            ("ALIGN", (first_numeric, 0), (-1, -1), "RIGHT"),
        ]))
        flow.append(grid)

    def plot(path):
        with PILImage.open(path) as source:
            width = doc.width - 12
            height = source.height / source.width * width
        flow.append(Image(str(path), width=width, height=height, hAlign="CENTER"))

    show("Positional encoding across datasets", "Title")
    show("Compact Vision Transformer | Six-model comparison", "Heading2")
    show("This report includes only complete five-seed comparisons (training seeds 42-46). "
         "Rank 1 is the highest mean test accuracy within a dataset. Ranks are descriptive; "
         "neither rank nor absolute accuracy should be treated as a comparison of task difficulty.")
    results = sorted(results, key=lambda entry: entry['dataset'] in HISTORICAL)
    ranks = [{r["model"]: rank for rank, r in enumerate(
        sorted(entry["summary"], key=lambda r: -r["mean_test_acc_pct"]), 1)} for entry in results]
    table(["Model", *(entry["label"] for entry in results)],
          [[get_model_label(name), *(rank[name] for rank in ranks)] for name in MODELS],
          [180, *([(doc.width - 180) / len(results)] * len(results))])
    show("The first three models are baselines. Row-major and column-major refer to full-index "
         "1D sinusoidal encoding, not to the historical single-axis row/column variants.")
    show("Training protocol", "Heading2")
    show("AdamW, learning rate 0.0003 and batch size 128. The checkpoint is selected on "
         "validation accuracy and evaluated on the test split only after selection. "
         "Intervals are 95% t intervals over training seeds with a fixed split, not across splits.")
    if any(entry['dataset'] in HISTORICAL for entry in results):
        show("The existing CIFAR-10 and SVHN results use a different input/patch resolution and "
             "the original preprocessing. They are contextual references, not pooled estimates.")
    for entry in results:
        flow.append(PageBreak())
        show(f"{entry['label']}: validation accuracy and final test results", "Heading1")
        show(entry["notes"])
        plot(entry["acc"])
        show("Validation accuracy by epoch. Bands are pointwise 95% intervals; each line "
             "ends at the last epoch shared by all five seeds for that model.")
        flow.append(Spacer(1, 10))
        show("Selected-checkpoint test comparison (mean ± 95% CI)", "Heading3")
        table(["Model", "Test accuracy (%)", "Test loss"], [
            [row["model_label"],
             f"{row['mean_test_acc_pct']:.3f} ± {row['ci95_half_width_test_acc_pp']:.3f}",
             f"{row['mean_test_loss']:.4f} ± {row['ci95_half_width_test_loss']:.4f}"]
            for row in entry["summary"]], [doc.width - 232, 116, 116])
        flow.append(PageBreak())
        show(f"{entry['label']}: validation loss and paired effects", "Heading1")
        plot(entry["loss"])
        show("Validation loss by epoch (same interval and truncation rules).")
        flow.append(Spacer(1, 10))
        show("Paired test-accuracy effects (candidate minus baseline)", "Heading3")
        table(["Candidate", "Baseline", "Difference (pp)", "95% CI (pp)"], [
            [get_model_label(row["first_model"]), get_model_label(row["second_model"]),
             f"{row['mean_difference_pp']:+.2f}",
             f"[{row['ci95_lower_pp']:+.2f}, {row['ci95_upper_pp']:+.2f}]"]
            for row in entry["effects"]], [145, doc.width - 327, 84, 98], first_numeric=2)
        show("Intervals use within-seed differences. They are unadjusted for multiple comparisons.")

    def footer(canvas, document):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748b"))
        canvas.drawString(document.leftMargin, 22, "Yikai Zhao | Positional encoding")
        canvas.drawRightString(A4[0] - document.rightMargin, 22, str(document.page))

    doc.build(flow, onFirstPage=footer, onLaterPages=footer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", choices=tuple(EXTERNAL_DATASETS), default=list(EXTERNAL_DATASETS))
    parser.add_argument("--historical", action="store_true", help="Append verified CIFAR-10 and SVHN comparisons")
    args = parser.parse_args()
    selection = list(dict.fromkeys(args.datasets))
    if args.historical:
        selection.extend(HISTORICAL)
    if not selection:
        parser.error("select at least one dataset")
    out = OUTPUT if args.datasets else OUTPUT / "historical_reference"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for dataset in selection:
        label, rows, sources, notes = load(dataset)
        summary = test_results.summarise_models(rows, MODELS)
        effects = previous.paired_effects(rows, [(label, f"{first} - {baseline}", first, baseline)
                                          for first in MODELS[3:] for baseline in MODELS[:3]])
        test_results.write_csv(out / f"{dataset}_selected_test_per_seed.csv", test_results.per_seed_export(rows))
        test_results.write_csv(out / f"{dataset}_summary.csv", summary)
        test_results.write_csv(out / f"{dataset}_paired_effects.csv", effects)
        figures = [plot_curve(rows, label, dataset, metric, out) for metric in ("val_acc", "val_loss")]
        results.append({"dataset": dataset, "label": label, "summary": summary, "notes": notes,
                        "effects": effects, "sources": sources, "acc": figures[0]["png"], "loss": figures[1]["png"]})
    stem = "external_pe_complete" if all(name in selection for name in EXTERNAL_DATASETS) else "external_pe_progress"
    if not args.datasets:
        stem = "historical_pe_reference"
    pdf = out / f"{stem}.pdf"
    export_pdf(results, pdf)
    manifest = {"datasets": selection, "models": MODELS, "seeds": test_results.SEEDS,
                "source_experiments": {entry["dataset"]: entry["sources"] for entry in results}}
    pdf.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {pdf}", flush=True)


if __name__ == "__main__":
    main()
