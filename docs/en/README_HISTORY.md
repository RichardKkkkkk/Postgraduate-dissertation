# Environment and command archive

This is a curated archive of the development commands. Run from the repository root. Commands below that call a trainer or sweep can launch long jobs. Report commands write derived files. Use a new experiment or report name to preserve an existing export.

## Environment

Create the environment once:

```bash
conda env create -f environment.yml
conda activate vit_research
```

Alternative setup using conda-forge:

```bash
conda create -n vit_research --override-channels -c conda-forge python=3.11 pip
conda activate vit_research
python -m pip install -r requirements.txt
```

Use the standard wheels on macOS. On the original Windows NVIDIA workstation, the following command replaced a CPU-only installation after the other dependencies were installed. It is specific to that CUDA setup, not a required step on other machines.

```bash
python -m pip install --force-reinstall --no-deps torch==2.12.0 torchvision==0.27.0 --index-url https://download.pytorch.org/whl/cu130
```

List the models registered in the current checkout:

```bash
python -c "from models.registry import EXPERIMENT_REGISTRY; print('\n'.join(EXPERIMENT_REGISTRY.keys()))"
```

## External benchmark

The comparison has six models: full-index row-/column-major 1D sinusoidal PE,
learnable absolute PE, shifted multiplicative PE, shifted additive PE and radial
PE. No fusion is included in this run. Each dataset has five training seeds
(42--46), a fixed split, 64×64 RGB input, 8×8 pixel patches (64 patch tokens),
128 batch size, 100 epochs at most, AdamW `lr=3e-4` and `weight_decay=0.05`, and
validation-accuracy checkpoint selection (patience 10, min delta 0.001). The
test split is evaluated only on the validation-selected checkpoint.

- `dtd`: `data/dtd-r1.0.1.tar.gz`, official partition 1.
- `eurosat`: `data/EuroSAT_RGB.zip` (author archive) or `data/EuroSAT_torchgeo.zip`
  (torchvision mirror), image-level stratified 70/10/20 at split seed 42.
- `pcam`: author `.h5.gz` files under `data/pcam/`, or the six files from the
  author's Zenodo mirror under `data/pcam/zenodo/`. The preparation script
  maps mirror files to the official split by checksum. Do not resplit by image.

```powershell
conda activate vit_research
python prepare_external_pe_data.py dtd eurosat pcam
python -u run_external_pe_benchmark.py
```

The runner prepares and smoke-tests each dataset before its formal sweep and
reuses only audited completed results. `--datasets dtd eurosat` restricts the
queue; `--smoke-only` stops after the tiny tests; `--wait-hours 24` allows
waiting for missing archives. This is a local process, not a login task.
The underlying trainer and sweep accept `--dataset dtd|eurosat|pcam` and the
usual flags; `--image-size` defaults to 64, patch size to 8, and `--val-ratio`
must remain at 0.1 (the official DTD and PCam ratios are not changed by it).
`--split-seed` affects EuroSAT only; it defaults to 42 when omitted.

Per-run results and checkpoints stay in `<dataset>_external_pe_64px_6models_5seeds_lr3e4`
under `results/` and `checkpoints/`; the smoke namespaces end in `_smoke`.
The runner automatically calls `generate_external_pe_report.py` after each
complete dataset. Reports, PNG/PDF figures and seed-level CSVs go under
`results/reports/external_pe_20261125/`. Generate the historical-only reference
using `python generate_external_pe_report.py --datasets --historical`; do not
pool those older 32 px runs with the external cohort.

## Historical training commands

These reproduce the named settings, not necessarily the historical source environment. Check the saved configurations before reusing any run. Do not use `--all-models` to reconstruct an older comparison; the registry has grown.

### CIFAR-10 full-index baselines

```powershell
conda activate vit_research
python -m unittest discover -s tests -v
python run_seed_sweep.py --models vit_row_major_sinusoidal_1d vit_col_major_sinusoidal_1d --dataset cifar10 --seeds 42 43 44 45 46 --split-seed 42 --epochs 100 --batch-size 128 --lr 3e-4 --weight-decay 0.05 --val-ratio 0.1 --num-workers 2 --embedding-dropout 0 --attention-dropout 0 --projection-dropout 0 --mlp-dropout 0 --early-stopping-metric val_acc --early-stopping-patience 10 --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --lr-plateau-min-lr 1e-6 --experiment-name cifar10_sequence_sinusoidal_2models_5seeds_lr3e4 --run-prefix seq1d --skip-existing --skip-reports
```

### CIFAR-10 fusion ablation

The original single-axis concatenation plus MLP runs supply the fourth condition.

```powershell
conda activate vit_research
python run_seed_sweep.py --models vit_row_col_axis_direct_fusion vit_row_col_full_index_mlp_fusion vit_row_col_full_index_direct_fusion --dataset cifar10 --seeds 42 43 44 45 46 --split-seed 42 --epochs 100 --batch-size 128 --lr 3e-4 --weight-decay 0.05 --val-ratio 0.1 --num-workers 2 --embedding-dropout 0 --attention-dropout 0 --projection-dropout 0 --mlp-dropout 0 --early-stopping-metric val_acc --early-stopping-patience 10 --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --lr-plateau-min-lr 1e-6 --experiment-name cifar10_fusion_full_index_ablation_3models_5seeds_lr3e4 --run-prefix fusionv2 --skip-existing --skip-reports
```

### SVHN core comparison

This original nine-model group used single-axis encodings. The two full-index baselines were run separately.

```powershell
conda activate vit_research
python run_seed_sweep.py --models vit_baseline vit_learnable_position vit_row_sinusoidal vit_col_sinusoidal vit_additive_sinusoidal vit_additive_sinusoidal_shifted vit_multiplicative_sinusoidal vit_multiplicative_sinusoidal_shifted vit_radial_sinusoidal --dataset svhn --seeds 42 43 44 45 46 --split-seed 42 --epochs 100 --batch-size 128 --lr 3e-4 --weight-decay 0.05 --val-ratio 0.1 --num-workers 2 --embedding-dropout 0 --attention-dropout 0 --projection-dropout 0 --mlp-dropout 0 --early-stopping-metric val_acc --early-stopping-patience 10 --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --lr-plateau-min-lr 1e-6 --experiment-name svhn_core_pe_9models_5seeds_lr3e4 --run-prefix svhn --skip-existing --skip-reports
```

### Coordinate alignment

The first command generates audit outputs. The second can start training; the snapshot is incomplete.

```powershell
conda run -n vit_research python audit_coordinate_aligned_unfolding.py
```

```powershell
conda run -n vit_research python run_coordinate_aligned_unfolding_sweep.py --skip-existing
```

<details>
<summary>Earlier exploratory commands: squared and radial PE, CADB Elements, hybrid and fusion</summary>

These examples retain historical output names. Change them before launching new runs. They are not the six-method protocol.

#### vit_squared_multiplicative_sinusoidal

```bash
python train_cifar10_experiment.py --model vit_squared_multiplicative_sinusoidal --dataset cifar10 --epochs 100 --seed 42 --early-stopping-patience 10 --early-stopping-metric val_acc --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --experiment-name cifar10_teacher_extensions --run-name cifar10ext_vit_squared_multiplicative_sinusoidal_seed42
python train_cifar10_experiment.py --model vit_squared_multiplicative_sinusoidal_shifted --dataset cifar10 --epochs 100 --seed 42 --early-stopping-patience 10 --early-stopping-metric val_acc --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --experiment-name cifar10_teacher_extensions --run-name cifar10ext_vit_squared_multiplicative_sinusoidal_shifted_seed42
python train_cifar10_experiment.py --model vit_radial_sinusoidal --dataset cifar10 --epochs 100 --seed 42 --early-stopping-patience 10 --early-stopping-metric val_acc --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --experiment-name cifar10_teacher_extensions --run-name cifar10ext_vit_radial_sinusoidal_seed42
```

#### vit_baseline

```bash
python train_cifar10_experiment.py --model vit_baseline --dataset cadb_elements --cadb-root data/CADB_Dataset --image-size 96 --epochs 100 --seed 42 --early-stopping-patience 15 --early-stopping-metric val_macro_f1 --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --run-name baseline_cadb_elements_seed42
```

#### vit_learnable_position

```bash
python train_cifar10_experiment.py --model vit_learnable_position --dataset cadb_elements --cadb-root data/CADB_Dataset --image-size 96 --epochs 100 --seed 42 --early-stopping-patience 15 --early-stopping-metric val_macro_f1 --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --run-name learnable_position_cadb_elements_seed42
```

#### vit_row_sinusoidal

```bash
python train_cifar10_experiment.py --model vit_row_sinusoidal --dataset cadb_elements --cadb-root data/CADB_Dataset --image-size 96 --epochs 100 --seed 42 --early-stopping-patience 15 --early-stopping-metric val_macro_f1 --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --run-name row_cadb_elements_seed42
```

#### vit_col_sinusoidal

```bash
python train_cifar10_experiment.py --model vit_col_sinusoidal --dataset cadb_elements --cadb-root data/CADB_Dataset --image-size 96 --epochs 100 --seed 42 --early-stopping-patience 15 --early-stopping-metric val_macro_f1 --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --run-name col_cadb_elements_seed42
```

#### vit_additive_sinusoidal

```bash
python train_cifar10_experiment.py --model vit_additive_sinusoidal --dataset cadb_elements --cadb-root data/CADB_Dataset --image-size 96 --epochs 100 --seed 42 --early-stopping-patience 15 --early-stopping-metric val_macro_f1 --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --run-name additive_cadb_elements_seed42
```

#### vit_additive_sinusoidal_shifted

```bash
python train_cifar10_experiment.py --model vit_additive_sinusoidal_shifted --dataset cadb_elements --cadb-root data/CADB_Dataset --image-size 96 --epochs 100 --seed 42 --early-stopping-patience 15 --early-stopping-metric val_macro_f1 --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --run-name additive_shifted_cadb_elements_seed42
```

#### vit_multiplicative_sinusoidal

```bash
python train_cifar10_experiment.py --model vit_multiplicative_sinusoidal --dataset cadb_elements --cadb-root data/CADB_Dataset --image-size 96 --epochs 100 --seed 42 --early-stopping-patience 15 --early-stopping-metric val_macro_f1 --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --run-name multiplicative_cadb_elements_seed42
```

#### vit_multiplicative_sinusoidal_shifted

```bash
python train_cifar10_experiment.py --model vit_multiplicative_sinusoidal_shifted --dataset cadb_elements --cadb-root data/CADB_Dataset --image-size 96 --epochs 100 --seed 42 --early-stopping-patience 15 --early-stopping-metric val_macro_f1 --early-stopping-min-delta 0.001 --lr-plateau-patience 5 --lr-plateau-factor 0.5 --run-name multiplicative_shifted_cadb_elements_seed42
```

#### vit_normal_col_learnable_multiplicative_sinusoidal

```bash
python train_cifar10_experiment.py --model vit_normal_col_learnable_multiplicative_sinusoidal --dataset cifar10 --experiment-name cifar10_hybrid_seed42 --epochs 100 --seed 42 --early-stopping-patience 10 --early-stopping-metric val_acc --early-stopping-min-delta 0.001 --run-name normal_col_learnable_multiplicative_seed42
```

#### vit_row_col_latent_fusion

```bash
python train_cifar10_experiment.py --model vit_row_col_latent_fusion --dataset cifar10 --experiment-name cifar10_latent_fusion_seed42 --epochs 100 --seed 42 --early-stopping-patience 10 --early-stopping-metric val_acc --early-stopping-min-delta 0.001 --run-name row_col_latent_fusion_seed42
```

#### vit_row_col_mean_fusion

```bash
python train_cifar10_experiment.py --model vit_row_col_mean_fusion --dataset cifar10 --experiment-name cifar10_fusion_variants_seed42 --epochs 100 --seed 42 --early-stopping-patience 10 --early-stopping-metric val_acc --early-stopping-min-delta 0.001 --run-name row_col_mean_fusion_seed42
```

#### vit_row_col_mean_mlp_fusion

```bash
python train_cifar10_experiment.py --model vit_row_col_mean_mlp_fusion --dataset cifar10 --experiment-name cifar10_fusion_variants_seed42 --epochs 100 --seed 42 --early-stopping-patience 10 --early-stopping-metric val_acc --early-stopping-min-delta 0.001 --run-name row_col_mean_mlp_fusion_seed42
```

#### vit_row_col_cross_attention_fusion

```bash
python train_cifar10_experiment.py --model vit_row_col_cross_attention_fusion --dataset cifar10 --experiment-name cifar10_fusion_variants_seed42 --epochs 100 --seed 42 --early-stopping-patience 10 --early-stopping-metric val_acc --early-stopping-min-delta 0.001 --run-name row_col_cross_attention_fusion_seed42
```

#### vit_row_col_cross_attention_mlp_head_fusion

```bash
python train_cifar10_experiment.py --model vit_row_col_cross_attention_mlp_head_fusion --dataset cifar10 --experiment-name cifar10_fusion_variants_seed42 --epochs 100 --seed 42 --early-stopping-patience 10 --early-stopping-metric val_acc --early-stopping-min-delta 0.001 --run-name row_col_cross_attention_mlp_head_fusion_seed42
```

</details>

## Rebuild reports from saved runs

These commands expect the historical directories to be present. Read the [figure standard](FIGURE_STANDARD.md) before choosing an export.

```bash
conda run -n vit_research python generate_thesis_figures.py
```

```powershell
conda run -n vit_research python generate_robustness_figures.py
```

```powershell
conda run -n vit_research python generate_final_test_figures.py
```

```powershell
conda run -n vit_research python generate_final_thesis_evidence.py
```

```powershell
conda activate vit_research
python generate_svhn_fusion_followup.py
```

```powershell
conda activate vit_research
python generate_cross_dataset_baseline_followup.py
```

For a custom comparison, replace the placeholders with actual names and pass the source experiment explicitly:

```bash
python generate_comparison_report.py --experiment-name <experiment> --run <run_a>="Model A" --run <run_b>="Model B" --metrics val_loss val_acc train_loss train_acc --report-name <report_name> --skip-ppt
```

Use the [experiment guide](EXPERIMENT_GUIDE.md) to distinguish the old low-data and CIFAR-100 experiments from the later learning-rate-matched runs.

---

[Project home](../../README.en.md) · [Experiment guide](EXPERIMENT_GUIDE.md) · [Research plan](RESEARCH_PLAN.md)
