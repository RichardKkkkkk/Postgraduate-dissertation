# Project review: positional encoding in compact ViTs

**25 December 2026.** This English edition summarises the review and notes subsequent changes to checkpoint reporting. See the [source directories](EXPERIMENT_GUIDE.md) and [position equations](LEARNING_NOTES.md).

**Follow-up:** see the [27 December audit](RESEARCH_AUDIT.md) for completed PCam archive checks, low-data protocol sensitivity and validation interventions. The low-data table below retains the full-precision t multiplier; the six-dataset table uses 2.776.

## What the results support

On EuroSAT, shifted addition and shifted multiplication exceeded each of the three baselines in accuracy for all five seeds. Relative to learnable PE, the mean gains were 1.559 and 1.556 percentage points (pp), respectively. The direct additive-minus-multiplicative contrast was only +0.004 ± 0.319 pp. Without unshifted controls on EuroSAT, the gains cannot be attributed to the frequency shift alone.

On SVHN, all three candidates fell below both full-index baselines in mean accuracy. The column-minus-row contrast was +0.006 ± 0.240 pp. The much larger earlier difference compared single-axis encodings, so it does not show that digits favour either traversal direction.

Across the available methods, learnable PE led in mean accuracy on five datasets. Accuracy and loss sometimes disagree. On CIFAR-10, learnable PE achieved 78.602% versus 78.082% for shifted multiplication, but the latter had lower loss (0.7535 versus 0.7671). On DTD, learnable PE led in accuracy and radial PE had the lowest mean loss.

## Training set size

These CIFAR-10 runs used a learning rate of 0.0003. Accuracy is in per cent. The difference is shifted multiplicative minus learnable PE. The last column counts positive differences across five paired seeds.

| Training examples | No PE | Learnable | Shifted mult | Hybrid | Difference ± 95% half-width (pp) | Positive |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 36.808 | 37.470 | 40.842 | 37.448 | +3.372 ± 0.819 | 5/5 |
| 5,000 | 51.122 | 55.176 | 56.296 | 55.060 | +1.120 ± 0.662 | 5/5 |
| 10,000 | 57.180 | 63.132 | 62.484 | 63.308 | −0.648 ± 0.665 | 0/5 |
| 45,000 | 71.288 | 78.602 | 78.082 | 78.662 | −0.520 ± 0.374 | 0/5 |

The mean advantage reverses between the 5k and 10k conditions. This does not identify a universal crossover point. At 1k the shifted method had a larger sample SD (0.682 versus 0.354 pp). At 10k it had lower loss despite lower accuracy. The models share a subset within each seed. Across seeds both sampling and training randomness change. Smaller sets also give fewer updates per epoch.

## Other dissertation findings

- Learnable PE exceeded No PE by 7.314 pp on CIFAR-10. A classifier without PE can still classify some images.
- For both addition and multiplication, the paired intervals for shifting the frequencies included zero on CIFAR-10, CIFAR-100 and SVHN. This does not establish equivalence.
- The hybrid exceeded the order-matched learnable model by 0.086 ± 0.323 pp on full CIFAR-10. The reduced-data suite lacks a matching column-major learnable control.
- Full-index concatenation with an MLP reached 77.822% versus 75.996% for the single-axis counterpart. At 1,798,538 parameters it remained below the 809,354-parameter learnable baseline (78.602%). The direct full-index head reached 77.462% and had lower loss than the MLP head (0.7816 versus 0.8911).

## Checkpoint audit and PCam

The original audit covered 430 runs in complete groups and 17 additional coordinate-aligned runs. The 175 runs in the six-method comparison are a subset. Replaying validation selection reproduced all 447 selected epochs. The old top-level epoch differed in 181 records because it could follow the macro-F1 peak. Current summaries separate peaks from selection. Historical JSON files were not rewritten.

Across all 30 PCam runs, training loss fell, validation loss rose and validation accuracy fell between selection and stopping. Mean changes were −0.132, +0.375 and −3.562 pp respectively. These are endpoint comparisons, not claims of monotonic change. Selection favours high validation accuracy. The divergence is consistent with overfitting but does not establish the cause.

Replaying all 30 checkpoints reproduced the recorded validation metrics on 32,768 examples. It did not verify image–label pairing. Before retraining, check archive identity, split assignments, sample indices, resizing, normalisation and class-specific validation recall. The current split fingerprint does not cover all image pixels.

## Test results and paired effects

Each measured condition uses five full-data runs. Accuracy is a percentage; loss is cross-entropy. Each Δ is the row method minus the indicated baseline in pp. A dash denotes a self-comparison or an unavailable estimate. The ± values are 95% t interval half-widths. Compute paired differences before taking the mean and sample SD. Values are independently rounded; intervals are descriptive and unadjusted for multiple comparisons.

| Dataset | Method | Accuracy % | Loss | Δ Row-major | Δ Column-major | Δ Learnable |
|---|---|---:|---:|---:|---:|---:|
| cifar10 | Row-major 1D | 76.76 ± 0.88 | 0.8033 ± 0.1112 | — | -1.09 ± 1.29 | -1.84 ± 0.86 |
| cifar10 | Column-major 1D | 77.85 ± 0.99 | 0.7760 ± 0.0823 | +1.09 ± 1.29 | — | -0.76 ± 1.17 |
| cifar10 | Learnable | 78.60 ± 0.42 | 0.7671 ± 0.1216 | +1.84 ± 0.86 | +0.76 ± 1.17 | — |
| cifar10 | Shifted Add | 77.15 ± 0.10 | 0.8327 ± 0.0812 | +0.39 ± 0.87 | -0.70 ± 0.96 | -1.45 ± 0.35 |
| cifar10 | Shifted Mult | 78.08 ± 0.09 | 0.7535 ± 0.0727 | +1.32 ± 0.93 | +0.24 ± 1.05 | -0.52 ± 0.37 |
| cifar10 | Radial | 75.64 ± 0.60 | 0.8296 ± 0.0758 | -1.12 ± 0.81 | -2.20 ± 1.52 | -2.96 ± 0.63 |
| cifar100 | Row-major 1D | 46.86 ± 0.54 | 2.3157 ± 0.0249 | — | -0.86 ± 1.17 | -3.53 ± 0.26 |
| cifar100 | Column-major 1D | 47.72 ± 1.15 | 2.2823 ± 0.1514 | +0.86 ± 1.17 | — | -2.68 ± 0.96 |
| cifar100 | Learnable | 50.40 ± 0.42 | 2.1858 ± 0.2588 | +3.53 ± 0.26 | +2.68 ± 0.96 | — |
| cifar100 | Shifted Add | 46.68 ± 1.06 | 2.3341 ± 0.0642 | -0.18 ± 0.97 | -1.04 ± 0.60 | -3.72 ± 0.79 |
| cifar100 | Shifted Mult | 48.22 ± 1.15 | 2.2184 ± 0.0591 | +1.35 ± 1.03 | +0.50 ± 1.60 | -2.18 ± 1.11 |
| cifar100 | Radial | Not run | — | — | — | — |
| svhn | Row-major 1D | 93.80 ± 0.39 | 0.2491 ± 0.0349 | — | -0.01 ± 0.24 | -0.24 ± 0.58 |
| svhn | Column-major 1D | 93.80 ± 0.29 | 0.2311 ± 0.0139 | +0.01 ± 0.24 | — | -0.23 ± 0.50 |
| svhn | Learnable | 94.03 ± 0.53 | 0.2391 ± 0.0204 | +0.24 ± 0.58 | +0.23 ± 0.50 | — |
| svhn | Shifted Add | 92.92 ± 0.25 | 0.2628 ± 0.0079 | -0.88 ± 0.61 | -0.89 ± 0.46 | -1.12 ± 0.51 |
| svhn | Shifted Mult | 93.14 ± 0.98 | 0.2582 ± 0.0275 | -0.66 ± 0.83 | -0.66 ± 0.80 | -0.89 ± 0.58 |
| svhn | Radial | 89.09 ± 0.37 | 0.3954 ± 0.0189 | -4.71 ± 0.31 | -4.71 ± 0.32 | -4.94 ± 0.29 |
| dtd | Row-major 1D | 12.91 ± 0.78 | 3.6222 ± 0.1300 | — | +0.24 ± 0.61 | -2.39 ± 0.96 |
| dtd | Column-major 1D | 12.67 ± 0.75 | 3.6965 ± 0.1055 | -0.24 ± 0.61 | — | -2.64 ± 0.95 |
| dtd | Learnable | 15.31 ± 0.46 | 3.6895 ± 0.2623 | +2.39 ± 0.96 | +2.64 ± 0.95 | — |
| dtd | Shifted Add | 13.15 ± 1.10 | 3.6978 ± 0.0645 | +0.23 ± 1.65 | +0.48 ± 1.54 | -2.16 ± 0.87 |
| dtd | Shifted Mult | 14.13 ± 0.79 | 3.6525 ± 0.1744 | +1.21 ± 0.51 | +1.46 ± 1.00 | -1.18 ± 0.93 |
| dtd | Radial | 14.28 ± 1.00 | 3.5799 ± 0.1054 | +1.36 ± 0.56 | +1.61 ± 0.67 | -1.03 ± 1.04 |
| eurosat | Row-major 1D | 88.53 ± 1.13 | 0.4788 ± 0.0293 | — | -0.05 ± 0.94 | -0.72 ± 1.52 |
| eurosat | Column-major 1D | 88.58 ± 0.48 | 0.5111 ± 0.0509 | +0.05 ± 0.94 | — | -0.67 ± 0.73 |
| eurosat | Learnable | 89.25 ± 0.61 | 0.4593 ± 0.0571 | +0.72 ± 1.52 | +0.67 ± 0.73 | — |
| eurosat | Shifted Add | 90.81 ± 0.23 | 0.3578 ± 0.0360 | +2.28 ± 1.32 | +2.23 ± 0.53 | +1.56 ± 0.54 |
| eurosat | Shifted Mult | 90.81 ± 0.24 | 0.4185 ± 0.0374 | +2.27 ± 1.25 | +2.23 ± 0.66 | +1.56 ± 0.70 |
| eurosat | Radial | 90.30 ± 0.78 | 0.4403 ± 0.0414 | +1.77 ± 1.66 | +1.72 ± 1.21 | +1.05 ± 0.83 |
| pcam | Row-major 1D | 80.73 ± 1.08 | 0.4834 ± 0.1494 | — | +0.45 ± 0.73 | -1.00 ± 1.22 |
| pcam | Column-major 1D | 80.28 ± 1.37 | 0.4438 ± 0.0427 | -0.45 ± 0.73 | — | -1.45 ± 0.96 |
| pcam | Learnable | 81.73 ± 1.63 | 0.4291 ± 0.0283 | +1.00 ± 1.22 | +1.45 ± 0.96 | — |
| pcam | Shifted Add | 81.30 ± 1.35 | 0.4717 ± 0.1032 | +0.58 ± 0.80 | +1.02 ± 0.59 | -0.43 ± 1.27 |
| pcam | Shifted Mult | 81.29 ± 0.48 | 0.4637 ± 0.0914 | +0.57 ± 1.41 | +1.01 ± 1.52 | -0.44 ± 1.62 |
| pcam | Radial | 81.25 ± 1.99 | 0.4407 ± 0.0791 | +0.52 ± 1.10 | +0.96 ± 1.42 | -0.48 ± 1.76 |

## Limits

Interpret the 32 px and 64 px cohorts separately. Image content, preprocessing, training size, positional amplitude and model capacity limit causal interpretation. Historical observations informed method selection. Independent replication checks implementation consistency but cannot remove retrospective selection.

---

[Project home](../../README.en.md) · [Experiment guide](EXPERIMENT_GUIDE.md) · [Research plan](RESEARCH_PLAN.md)
