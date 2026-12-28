# Positional encoding in compact Vision Transformers

This repository compares positional encodings (PEs) for image classification using a shared compact Vision Transformer (ViT). The dissertation also covers patch assignment, limited training data and two-branch fusion. The current comparison focuses on six methods: row-major and column-major 1D sinusoidal PE, learnable absolute PE, shifted additive PE, shifted multiplicative PE and radial PE.

## Where to start

| Task | Guide |
|---|---|
| Check the latest evidence and reporting corrections | [Research audit: EuroSAT, assignment sensitivity and learning rates](docs/en/RESEARCH_AUDIT.md) |
| Find test results and the runs behind them | [Experiment and checkpoint guide](docs/en/EXPERIMENT_GUIDE.md) |
| Compare the methods with each baseline | [Project review and paired confidence intervals](docs/en/PROJECT_REVIEW_2026-12-25.md) |
| Decide which experiments are still needed | [Research plan](docs/en/RESEARCH_PLAN.md) |
| Add a model or dataset | [Project structure](docs/en/PROJECT_STRUCTURE.md) |
| Understand patch indexing, PE and fusion | [Implementation notes](docs/en/LEARNING_NOTES.md) |
| Prepare figures and captions | [Figure standard](docs/en/FIGURE_STANDARD.md) |
| Trace a change or find an earlier command | [Project log](docs/en/PROJECT_LOG.md) · [Command archive](docs/en/README_HISTORY.md) |

## Inspect the project without training

Run commands from the repository root. Create the environment once with `conda env create -f environment.yml`. If it already exists, start below. See the [environment notes](docs/en/README_HISTORY.md#environment) for Windows and macOS.

```powershell
conda activate vit_research
python index_experiments.py
python train_cifar10_experiment.py --help
python run_seed_sweep.py --help
```

The indexer refreshes the local inventory under `results/reports/inventory/`. Open `runs.csv` and filter by experiment, model and seed. It does not load weights or change raw runs. A Git checkout alone does not supply the full experiment archive. Transfer matching result and checkpoint directories separately.

## Choose an entry point

- [Single run](train_cifar10_experiment.py): despite the filename, this supports multiple datasets. Use `--model`, `--seed` and `--run-name`.
- [Seed sweep](run_seed_sweep.py): use `--models`, `--seeds` and `--run-prefix`. The default list is No PE, Learnable and 1D RoPE, **not** the six methods above. Select models explicitly. Some ResNet entries in `--all-models` do not support every dataset.
- [Seed summary](summarize_seed_sweep.py): supply the same experiment, model IDs, seeds and run prefix. The default summary reports mean ± SD, not a 95% confidence interval.
- [External benchmark](run_external_pe_benchmark.py) and [report generator](generate_external_pe_report.py): use the [external dataset instructions](docs/en/README_HISTORY.md#external-benchmark) for DTD, EuroSAT RGB and PatchCamelyon.

The following example summarises ten existing CIFAR-10 runs. It writes to the experiment's reports directory without starting training. Change the report name to retain an earlier export.

```powershell
python summarize_seed_sweep.py --experiment-name cifar10_sequence_sinusoidal_2models_5seeds_lr3e4 --run-prefix seq1d --models vit_row_major_sinusoidal_1d vit_col_major_sinusoidal_1d --seeds 42 43 44 45 46 --reference-model vit_row_major_sinusoidal_1d --report-name sequence_review
```

## Defaults and the comparison protocol

The [shared CLI options](experiment_options.py) and [model registry](models/registry.py) define the defaults. Set the comparison protocol explicitly.

| Option | Single run | Seed sweep | Six-method comparison |
|---|---|---|---|
| `--epochs` | 5 | 20 | Up to 100 |
| `--early-stopping-patience` / `--early-stopping-min-delta` | Disabled / 0 | 5 / 0.001 | 10 / 0.001 |
| ViT `--batch-size` / `--lr` / `--weight-decay` | 128 / 0.0003 / 0.05 | Same | Same |
| `--split-seed` | Unset | Unset | 42; official splits for DTD and PCam |
| `--early-stopping-metric` | val_acc | val_acc | val_acc |
| `--lr-plateau-patience` / `--lr-plateau-factor` / `--lr-plateau-min-lr` | 5 / 0.5 / 1e-6 | Same | Same |

The default dataset is CIFAR-10. CIFAR and SVHN ViT loaders use native 32 px images; `--image-size` does not resize them. External datasets default to 64 px. Image size must be a positive multiple of patch size.

All four ViT dropout rates default to zero. Only RoPE uses `--rope-base` (default 10000). ResNet defaults to batch size 64, learning rate 0.0001 and weight decay 0.01. See the single-run help for CADB and synthetic data options.

Use a unique `--experiment-name` for a new protocol; the default is the dataset name. With `--skip-existing`, the sweep checks configuration, history and the presence of a non-empty checkpoint before reusing a completed run. It neither inspects the weights nor resumes an interrupted epoch. Investigate conflicts before proceeding.

## Reading a result

Select the checkpoint on validation data and evaluate the held-out test set once. Read `selected_model.epoch`, `selected_model.test_acc` and `selected_model.test_loss`. The stopping epoch is `final_epoch.epoch`. Older top-level fields can refer to the macro-F1 peak. Pair methods by seed within a dataset and protocol; use validation curves only to describe training.
