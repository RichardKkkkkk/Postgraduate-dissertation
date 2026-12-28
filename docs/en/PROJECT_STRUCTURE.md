# Project structure

## From a command to a checkpoint

```text
run_seed_sweep.py  --->  train_cifar10_experiment.py  <---  single-run CLI
                              |
                 experiment_options.py        shared arguments
                 models/registry.py           model factory and defaults
                 datasets/registry.py         dataset dispatch
                 experiment_utils.py          training, evaluation and selection
                 result_paths.py              matching results and weights
                              |
             +----------------+----------------+
             |                                 |
    results/<experiment>/           checkpoints/<experiment>/
             |                                 |
             +---------- index_experiments.py -+
```

The sweep constructs a command for each model and seed. The trainer resolves model defaults, builds the data loaders and trains one model. It restores the validation-selected state before evaluating the test set. Reporting scripts consume saved files, not a live training process.

## Where to make a change

| Change | Owner | What to preserve |
|---|---|---|
| Common CLI setting | [experiment_options.py](../../experiment_options.py) | `TRAIN_OPTIONS` also drives sweep forwarding and reuse checks. Decide how to read old summaries without the new field. |
| New model ID | [models/registry.py](../../models/registry.py) | Supply constructor options in `config` and descriptive fields separately. Keep old IDs stable. |
| Fixed PE | [vit_axis_sinusoidal.py](../../models/vit_axis_sinusoidal.py) | Return a patch-only table from `_patch_positions`. The shared encoder handles CLS and assignment. |
| Patch order or coordinate mapping | [unfolding.py](../../models/unfolding.py) | Document the physical indices, sequence slots and assigned coordinates separately. |
| Dataset | [datasets/registry.py](../../datasets/registry.py) | Register class count, display name, input size and loader. Preprocessing and split logic belong in the dataset module. |
| Training and evaluation | [experiment_utils.py](../../experiment_utils.py) | One test evaluation after checkpoint selection. |
| Output paths | [result_paths.py](../../result_paths.py) | Use the same experiment, model and run identifiers for both sides of a run. |
| Figure labels and visual style | [paper_plotting.py](../../paper_plotting.py) | Reuse colours and line styles; follow the [figure standard](FIGURE_STANDARD.md). |

A different learning rate or training subset needs a distinct experiment name, not a new model class. Adding a model to the registry does not add it to a published comparison. Select the intended IDs in the relevant sweep.

## Model and dataset modules

- `models/vit.py` defines the patch projection, global attention, MLP, Transformer block and learnable absolute ViT. `vit_baseline.py` omits PE.
- `models/vit_axis_sinusoidal.py` contains the fixed-table builders, shared encoder, hybrid and fusion models. `vit_rope.py` and `vit_rope_2d.py` apply rotations inside attention.
- `datasets/cifar10_data.py`, `cifar100_data.py` and `svhn_data.py` own the 32 px image pipelines. `cadb_data.py` and `synthetic_orientation_data.py` support the exploratory tasks.
- [External data](../../datasets/external_pe_data.py) covers DTD, EuroSAT RGB and PCam. Its split policy is part of the experiment, not a model setting.

## Output layout

```text
results/
└── <experiment_name>/
    ├── metrics/
    │   └── <model>/
    │       ├── <run_name>_metrics.csv
    │       ├── <run_name>_config.json
    │       ├── <run_name>_summary.json
    │       └── <run_name>_test_confusion_matrix.csv
    ├── figures/
    │   └── <model>/
    │       ├── <run_name>_loss.png
    │       ├── <run_name>_loss.pdf
    │       ├── <run_name>_accuracy.png
    │       ├── <run_name>_accuracy.pdf
    │       └── <run_name>_test_confusion_matrix.png
    └── reports/
        └── <report_name>/
            ├── figures/
            │   ├── val_loss_comparison.png
            │   ├── val_loss_comparison.pdf
            │   ├── val_acc_comparison.png
            │   ├── val_acc_comparison.pdf
            │   ├── train_loss_comparison.png
            │   ├── train_loss_comparison.pdf
            │   ├── train_acc_comparison.png
            │   ├── train_acc_comparison.pdf
            │   ├── paper_selected_test_accuracy.png
            │   └── paper_selected_test_accuracy.pdf
            ├── comparison_summary.csv
            ├── publication_selected_checkpoints.csv
            ├── figure_captions.md
            ├── overview.md
            ├── presentation_summary.json
            └── report_manifest.json

checkpoints/
└── <experiment_name>/
    └── <model>/
        └── <run_name>_best.pt
```

Some outputs are optional: confusion matrices apply to single-label runs, and `--skip-reports` suppresses per-seed comparison reports. Cross-experiment reports live in `results/reports/`. The default experiment name is the dataset name.

## Analysis entry points

- `datasets/cifar100_data.py`
  CIFAR-100 train/validation/test loaders, 100 class names and dataset-specific normalisation.
- `generate_thesis_statistics.py`
  Validates and aggregates the 160 final CIFAR-10 summaries for thesis tables.
- `generate_patch_mapping_report.py`
  Exports the deterministic patch-to-position audit table.
- `run_low_data_sweep.py`
  Retains the earlier two-model reduced-data proposal; it is not the reproduction
  command for the four-model, protocol-matched low-data comparison.
- `generate_robustness_figures.py`
  Validates and plots the completed 1k/5k/10k CIFAR-10 and four-model CIFAR-100
  suites, exporting PNG/PDF figures, source CSV files, captions and a manifest.
  The default publication-facing output is
  `results/reports/thesis_robustness_figures_v2/`.
- `generate_thesis_figures.py`
  Generates the main CIFAR-10 comparison package under
  `results/cifar10_final_vit_models_5seeds/reports/thesis_comparison_figures_v2/`.
  Epoch curves use colour plus line style without point markers; selected-test
  summaries use seed circles and mean diamonds with 95% t intervals.
- `generate_final_test_figures.py`
  Generates the historical selected-test table and seven-figure
  package under `results/reports/thesis_selected_test_figures_v1/`. It reads the
  three CIFAR-10 low-data `_lr3e4` experiments, the CIFAR-100 `_lr3e4`
  experiment and the existing full-data CIFAR-10 suite. It fails if the
  full-data/low-data configuration alignment gate does not pass.
- `generate_final_thesis_evidence.py`
  Generates the final paper-facing package under
  `results/reports/thesis_final_evidence_figures_v1/`: six five-seed validation
  trajectory figures with pointwise 95% t intervals, selected-checkpoint test
  tables, four test-only auxiliary figures, source CSVs, captions, a
  configuration audit and a manifest.
- `audit_coordinate_aligned_unfolding.py`
  Exports the 8×8 physical-patch/sequence-slot/original-PE/assigned-PE mapping,
  audits permutation-sensitive operations and records same-weight forward
  equivalence for five fixed PE families and four unfoldings.
- `run_coordinate_aligned_unfolding_sweep.py`
  Validates reuse of the 25 protocol-matched normal-row runs and safely runs the
  75 required non-normal-row coordinate-aligned CIFAR-10 conditions. It invokes
  `analyze_coordinate_aligned_unfolding.py` after successful completion.
- `analyze_coordinate_aligned_unfolding.py`
  Validates the 100-cell coordinate-aligned matrix, checks run artifacts and
  protocol fields, then writes per-seed and mean ± 95% CI tables. Historical
  sequence-slot results are exported separately and are never pooled.
- `tests/test_unfolding_mapping.py`
  Verifies sequence and coordinate mappings with labelled patches.
- `tests/test_cifar100_registration.py`
  Verifies dataset metadata and the 100-logit model interface.
- `tests/test_svhn_registration.py`
  Verifies SVHN metadata, the 10-logit model interface, the fixed split and the
  absence of horizontal flips in the digit pipeline.
- `tests/test_fusion_unfolding_ablation.py`
  Verifies the 2×2 fusion factors, row/column full-index patch assignment,
  parameter matching and gradient flow through both branches.
- `results/cifar10_fusion_ablation_smoke_20261025/`
  Isolated one-epoch tiny-subset pipeline checks for three new fusion models.
- `results/cifar10_fusion_full_index_ablation_3models_5seeds_lr3e4/`
  Formal CIFAR-10 five-seed selected-checkpoint results for three new fusion
  ablation cells. The existing axis-plus-MLP comparator stays in
  `results/cifar10_final_vit_models_5seeds/`.
- `thesis/tools/build_dissertation.py`
  Builds the one fixed no-figure MSc dissertation Word file from verified result tables.
- `generate_cross_dataset_baseline_followup.py`
  Audits the 10 new SVHN and 20 new CIFAR-100 five-seed runs against the
  completed comparator suites, verifies selected checkpoints, and writes
  validation-epoch PNG/PDF figures, selected-test tables, source CSVs, paired
  accuracy effects and a manifest under
  `results/reports/cross_dataset_baselines_20261030/`.
- `datasets/external_pe_data.py` owns the DTD, EuroSAT RGB and PCam inputs,
  fixed split policies and fingerprint generation. `prepare_external_pe_data.py`
  checks and unpacks the author archives in `data/`.
- `run_external_pe_benchmark.py` serialises the six-model external sweep on
  one GPU, with separately named smoke outputs and audited resumability.
  `generate_external_pe_report.py` exports the validated panels, test tables,
  paired contrasts and PDF under `results/reports/external_pe_20261125/`.

---

[Project home](../../README.en.md) · [Experiment guide](EXPERIMENT_GUIDE.md) · [Research plan](RESEARCH_PLAN.md)
