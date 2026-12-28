# Experiment and checkpoint guide

This is a snapshot of the local results. Regenerating the inventory updates the file list, not the tables below. The [project review](PROJECT_REVIEW_2026-12-25.md) gives uncertainty intervals and paired comparisons.

## Six methods across six datasets

Each populated cell gives **mean test accuracy (%) / mean test loss** across seeds 42–46. The 35 complete cells account for 175 runs. “Not run” is missing evidence, not a score of zero.

| Dataset | Row-major 1D | Col-major 1D | Learnable | Shifted add | Shifted mult | Radial |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 76.760 / 0.8033 | 77.846 / 0.7760 | 78.602 / 0.7671 | 77.148 / 0.8327 | 78.082 / 0.7535 | 75.644 / 0.8296 |
| CIFAR-100 | 46.864 / 2.3157 | 47.720 / 2.2823 | 50.396 / 2.1858 | 46.680 / 2.3341 | 48.218 / 2.2184 | Not run |
| SVHN | 93.798 / 0.2491 | 93.805 / 0.2311 | 94.033 / 0.2391 | 92.918 / 0.2628 | 93.143 / 0.2582 | 89.090 / 0.3954 |
| DTD | 12.915 / 3.6222 | 12.670 / 3.6965 | 15.309 / 3.6895 | 13.149 / 3.6978 | 14.128 / 3.6525 | 14.277 / 3.5799 |
| EuroSAT | 88.533 / 0.4788 | 88.581 / 0.5111 | 89.252 / 0.4593 | 90.811 / 0.3578 | 90.807 / 0.4185 | 90.304 / 0.4403 |
| PCam | 80.728 / 0.4834 | 80.282 / 0.4438 | 81.731 / 0.4291 | 81.303 / 0.4717 | 81.294 / 0.4637 | 81.246 / 0.4407 |

All runs used an 8 × 8 patch grid, AdamW, a learning rate of 0.0003, batch size 128 and up to 100 epochs. Validation accuracy determined the checkpoint. CIFAR and SVHN used 32 px images with 4 px patches. DTD, EuroSAT and PCam used 64 px images with 8 px patches and different preprocessing. Compare methods within a dataset. The 175 runs are not 175 independent datasets.

- On EuroSAT both shifted methods exceeded all three baselines in mean accuracy. They differed by less than 0.01 percentage points. On SVHN both fell below the two full-index baselines.
- PCam validation scores can be reproduced from the saved weights. Image–label pairing and the deterioration in validation performance still warrant investigation. On DTD the highest mean accuracy was 15.309%; interpret this in the context of training from scratch.
- If all six datasets are retained, the remaining cell is radial PE on CIFAR-100. Do not rank methods across unequal sets of datasets.

### Source directories

Use only the IDs below. Check `split_seed=42`, `lr=0.0003`, no training subset and `test_evaluation_protocol=selected_checkpoint_only`. The experiment names refer to matching subdirectories of `results/` and `checkpoints/`.

| Dataset | Both full-index baselines | Learnable, shifted additive, shifted multiplicative and radial |
|---|---|---|
| CIFAR-10 | `cifar10_sequence_sinusoidal_2models_5seeds_lr3e4` | `cifar10_final_vit_models_5seeds` |
| CIFAR-100 | `cifar100_sequence_shift_ablation_4models_5seeds_lr3e4` | `cifar100_4models_5seeds_lr3e4` (no radial run) |
| SVHN | `svhn_sequence_sinusoidal_2models_5seeds_lr3e4` | `svhn_core_pe_9models_5seeds_lr3e4` |
| DTD | `dtd_external_pe_64px_6models_5seeds_lr3e4` | Same experiment |
| EuroSAT | `eurosat_external_pe_64px_6models_5seeds_lr3e4` | Same experiment |
| PCam | `pcam_external_pe_64px_6models_5seeds_lr3e4` | Same experiment |

```text
vit_row_major_sinusoidal_1d
vit_col_major_sinusoidal_1d
vit_learnable_position
vit_additive_sinusoidal_shifted
vit_multiplicative_sinusoidal_shifted
vit_radial_sinusoidal
```

The older `vit_row_sinusoidal` and `vit_col_sinusoidal` are single-axis ablations. Do not substitute them for the first two IDs. The local external report is `results/reports/external_pe_20261125/external_pe_complete.pdf`.

## Dissertation and supporting experiments

| Question | Experiment | How to use it |
|---|---|---|
| Main CIFAR-10 comparison | `cifar10_final_vit_models_5seeds` | 32 configurations × 5 seeds, including single-axis PE, legacy assignments, hybrid and fusion. These are not 32 independent hypotheses. |
| Training set size | `cifar10_low_data_{1k,5k,10k}_4models_5seeds_lr3e4` | Three separate experiments of 20 runs each. Use matching full-data runs from the main suite for 45k. Older directories without the learning-rate suffix used 0.001. |
| Fusion | `cifar10_fusion_full_index_ablation_3models_5seeds_lr3e4` | Three new conditions. The fourth, axis encoders with an MLP head, comes from the main suite. Account for parameter count. |
| Coordinate alignment | `cifar10_coordinate_aligned_unfolding_5seeds` | 17 of 75 additional runs are present. Another 25 normal-row runs may be reused after checking the protocol. The full comparison is incomplete. |
| Historical controls | `cifar10_positional_8models*` and `cifar100_4models_5seeds` | The former lack the current test protocol marker; the latter used a learning rate of 0.001. Keep separate. |
| Other work | `cadb_elements_positional_100e`, smoke and diagnostic directories | CADB is a single-seed multi-label experiment. Smoke and diagnostic runs are pipeline checks only. |

The defaults in `run_low_data_sweep.py` select two models. They do not reproduce the four-model comparison. Consult the saved configurations.

## Recover a particular run

1. Run `python index_experiments.py` at the repository root. Open `results/reports/inventory/runs.csv`.
2. Filter by experiment, model and seed. Confirm the run name, learning rate, split seed, subset and protocol. The CSV stores test accuracy as a fraction.
3. Follow the repository-relative paths for summary, configuration, metrics and checkpoint. Missing or empty files leave blank paths and an entry in `issues`. The index checks the standard layout and basic identifiers, not weight integrity or arbitrary legacy layouts.
4. Rebuild the original model ID with its saved configuration before loading the weights. Fixed PE tables and patch order are not in the state dictionary.
5. On another machine, copy both directories for the same experiment, then rebuild the inventory. Git tracks 56 historical checkpoints but does not back up the whole collection. Stage files explicitly.

The only unmatched checkpoint in this snapshot is the early coordinate-aligned smoke run with the long model ID, seed 142. Keep it out of statistics.

---

[Project home](../../README.en.md) · [Research plan](RESEARCH_PLAN.md)
