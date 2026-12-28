# Project log

This English log consolidates milestones and decisions. Repeated environment setup, interrupted runs and document layout revisions are grouped by topic. For commands, see the [archive](README_HISTORY.md); for the current numerical snapshot, see the [review](PROJECT_REVIEW_2026-12-25.md).

## Current handover

**27 December 2026.** The [evidence audit](RESEARCH_AUDIT.md) covers 630 summaries and 41 passing unit tests. For seeds 42–46 on CIFAR-10/100, SVHN, EuroSAT, DTD and PCam, 300 selected checkpoints from the six methods and available controls reproduced their original validation accuracies. Changing patch assignments narrowed the EuroSAT Highway–River confusion advantage of both shifted methods over Learnable. This was validation inference only; no retraining or new test predictions. See the audit for the old CIFAR-100 parameter error, checkpoint fields and PCam checksum convention.

Agree on the full-index baselines and PCam hashes with collaborators, then prioritise independent EuroSAT replication. The six-method comparison contains 35 complete dataset–method cells. The missing cell is CIFAR-100 radial PE. Do not launch extra training solely to fill a historical plan.

The English edition now includes the project entry point, architecture, experiments, implementation, plotting, research decisions, review, command archive and this log. When the matrix changes, update the guide and review together.

## Interface and inventory changes

- Separated dataset dispatch from model registration. Single runs and sweeps now share common CLI declarations while retaining their different historical defaults. Unsupported ViT image sizes are rejected.
- Consolidated fixed-table construction and the encoder forward pass. All 61 registry entries retained their order and metadata. Across 59 ViT entries and two input specifications, all 118 fixed-seed output comparisons matched. The existing 41 tests passed.
- Strictly loaded 583 checkpoints outside smoke and diagnostic runs. This checks compatibility, not an independent replication. Earlier validation replay found small discrepancies in the original CIFAR-10 eight-model directories, including No PE. Those directories are not sources for the current six-method table.
- The local index contained 630 summaries and 631 checkpoints. One early coordinate-aligned smoke checkpoint had no summary. No raw files were moved or deleted.

## December 2026 — review and checkpoint reporting

The audit distinguished the raw accuracy peak, raw macro-F1 peak, selected epoch and stopping epoch. In 181 of 447 audited records, the old top-level epoch differed from the selected epoch. Summary version 2 records the peaks separately. Seed aggregation uses the selected validation accuracy even for earlier summaries.

The sweep now checks the requested experiment, settings, protocol, history and non-empty checkpoint before skipping a run. Conflicting or incomplete files stop reuse. Duplicate model names and seeds are rejected. A two-epoch synthetic orientation check with learnable PE and seed 42 exercised validation-loss selection, reuse and macro-F1 reporting.

## November 2026 — external datasets

The six selected methods were evaluated on DTD, EuroSAT RGB and PatchCamelyon with seeds 42–46, giving 30 runs per dataset. The common 64 px input and 8 px patches preserve the 8 × 8 grid. The report combines validation curves and selected-test tables. PCam training resumed after interruption; the validation trends require a separate data audit.

## October 2026 — baseline corrections, SVHN and fusion

- Added full-index row-major and column-major 1D sinusoidal baselines alongside the older single-axis ablations. Both CIFAR-10 baselines completed five seeds. The earlier axis models remain available for historical comparisons.
- Added SVHN with a fixed train/validation division, no horizontal flips and no extra split. The nine-model suite completed 45 runs. Ten further runs supplied both full-index baselines.
- Added three CIFAR-10 fusion conditions: axis with direct prediction and full-index with either MLP or direct prediction. The original axis-plus-MLP runs complete the two-by-two comparison.
- Added two full-index baselines and the two unshifted combination methods to CIFAR-100. The resulting 20-run follow-up is separate from the matched four-model suite.

## August 2026 — evaluation protocol and dissertation evidence

The final holdout protocol removed test evaluation from the epoch loop. A fixed split seed separated validation membership from training randomness. The main CIFAR-10 suite covers 32 configurations and five seeds. The training-size experiments and four-model CIFAR-100 suite were repeated at 0.0003, preserving the earlier 0.001 runs separately.

The final dissertation package uses validation curves for training and test accuracy and loss for comparison. A separate coordinate-aligned implementation was introduced without changing legacy assignment. The mapping and forward checks are distinct from completion of the training matrix.

## June and July 2026 — exploratory development

Early work established the shared runner, no-position and learnable references, row-only and column-only encodings, and additive and multiplicative combinations. Later additions included shifted frequencies, squared products, radial distance, alternative traversals, a learned–fixed hybrid and dual-encoder fusion. CADB Elements provided a separate multi-label task. These early runs guided method selection; they are not interchangeable with the later fixed-split holdout runs.

---

[Project home](../../README.en.md) · [Experiment guide](EXPERIMENT_GUIDE.md) · [Research plan](RESEARCH_PLAN.md)
