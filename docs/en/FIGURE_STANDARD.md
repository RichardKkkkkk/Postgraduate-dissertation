# Figure standard

## Choose the evidence first

| Question | Display | Source |
|---|---|---|
| How did training progress? | Epoch against validation accuracy (%) or validation loss | Epoch history |
| At what point was the checkpoint selected? | Grey vertical dashed line on the single-run plot | `selected_model.epoch` |
| Which method performed better on the held-out set? | Test accuracy and loss table with 95% intervals | `selected_model` |
| How large was a change within seeds? | Paired differences with a zero reference line | Matched selected-test values |
| Did increased capacity help? | Test accuracy against trainable parameter count | Model configurations and selected-test values |

Do not plot a test trajectory. The validation set selects the weights. The formal protocol evaluates the test split once after restoring those weights. Ignore historical per-epoch test columns when refreshing plots.

## Visual conventions

Use [paper_plotting.py](../../paper_plotting.py) for all styles. Export a 300 dpi PNG and a PDF with vector lines. The standard curve size is 7.2 × 4.5 inches; bars use 7.2 × 4.2 and heatmaps 6.2 × 5.4. Use the shared sizes for panels.

Keep a stable colour and line style for each method. Prefer a legend below the axes. Use separate accuracy and loss plots. Around eight lines is a practical upper limit; use small multiples where needed. Include both full-index baselines and learnable PE in every panel comparing the six methods.

Single-run plots may use sparse markers for training and validation. They do not indicate significance. Multi-method epoch curves use no point markers. In selected-test plots, translucent circles denote individual seeds, diamonds denote means and error bars denote 95% intervals. Per-class recall plots may omit seed points.

## Uncertainty and early stopping

For a formal five-seed trajectory, show the mean and pointwise 95% t interval at each epoch. Stop each condition at the last epoch observed for all five seeds. Do not pad, smooth or let the sample size fall silently.

```text
Half-width = 2.776445 × sample SD / sqrt(5)
Paired effect for seed s = candidate(s) − reference(s)
```

Use the same formula on the five paired effects. Do not subtract separate confidence intervals. Accuracy differences are in percentage points. A pointwise band does not provide simultaneous coverage over the full trajectory. Generic seed summaries may use SD instead; label them accordingly.

Captions should specify dataset, split, seed count, selection metric, uncertainty and the meaning of any symbols. Mark single-seed comparisons as exploratory. In single-label tasks, label the metric stored as `test_per_class_accuracy` as recall.

## Output packages

- `generate_comparison_report.py` writes single-metric figures, selected-checkpoint summaries and draft captions under `results/<experiment>/reports/<report>/`.
- `generate_final_test_figures.py` retains the historical seven selected-test figures: core PE, assignment heatmap, low data, CIFAR-100, capacity, shift effects and recall differences.
- `generate_final_thesis_evidence.py` provides the final six validation figure groups: core PE, shifts, assignment, training size, CIFAR-100 and fusion. Its four supplementary figures cover shifts, assignment, capacity and class recall.
- `generate_external_pe_report.py` combines validation curves, selected-test means, intervals and paired effects for the external datasets. Keep historical 32 px results separate.

Before sharing, match the plotted conditions to the source manifest, verify the protocol and seed membership, and inspect the exported PDF at its intended size.

---

[Project home](../../README.en.md) · [Experiment guide](EXPERIMENT_GUIDE.md) · [Research plan](RESEARCH_PLAN.md)
