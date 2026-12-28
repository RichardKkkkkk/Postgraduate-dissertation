# 项目结构

## 先看调用关系

```text
run_seed_sweep.py  →  train_cifar10_experiment.py  ←  单次命令
      └── 两者共用 experiment_options.py
                         ├─ models/registry.py    → 模型类、模型默认值与报告字段
                         ├─ datasets/registry.py  → 各数据集 *_data.py 的加载函数
                         ├─ experiment_utils.py   → 训练、选模与最终评估
                         └─ result_paths.py       → results/ 与 checkpoints/ 同名配对
summarize_seed_sweep.py / generate_*  →  已有实验的汇总与报告
index_experiments.py                  →  本机文件索引（不加载权重）
```

### 如何添加一个变体

1. 若只改训练参数，使用不同 experiment 名，不注册模型。若只改组合或数据量，使用 sweep。
2. 新固定 PE 在 `models/vit_axis_sinusoidal.py` 复用 `_FixedSinusoidalViT`，实现 `_patch_positions(grid_size, embed_dim)`，只返回 [N,D] 的 patch 表。共享层处理 CLS、unfolding 和前向。
3. 在 `models/registry.py` 调用 `_vit(...)`。构造器参数写到 config，额外描述字段放 metadata。仅在需要成组对照时扩展 `_unfoldings`。原模型 ID 不因展示名变化而改名。
4. 报告标签和颜色维护在 `paper_plotting.py`；正式实验的模型列表由具体实验脚本来选，不要把每个新变体都加进旧论文方案。
5. 新数据集优先复用所属家族的加载参数，在 `datasets/registry.py` 配置元数据及分发。外部基准元数据、切分和预处理由 `datasets/external_pe_data.py` 提供。
6. 单次和批量都需要的新通用参数只在 `experiment_options.TRAIN_OPTIONS` 声明，sweep 会转发并用于复用检查。尚未进入历史 summary 的新参数要明确旧记录兼容策略。

## 根目录

- `tools/monitor_sequence_sinusoidal.py`
  Windows 后台监控完整索引正弦 PE 的10个正式运行，每60秒核查日志、配置和
  selected-checkpoint结果，完成后输出95% CI汇总到该实验的 `reports/monitor/`。
- `train_cifar10_experiment.py`
  统一训练入口。
- `experiment_utils.py`
  训练、验证、测试、early stopping、指标计算、画图、保存结果。
- `generate_comparison_report.py`
  读取多个 run 的结果，生成对比图、汇总表和 PPT。
- `analyze_per_class_report.py`
  读取 per-class 指标，生成按类别的对比分析。
- `run_seed_sweep.py`
  多个 seed 的批量运行入口。命令生成和安全续跑共用解析后的训练选项。
- `summarize_seed_sweep.py`
  多 seed 结果聚合与汇总。
- `result_paths.py`
  统一管理训练结果、图、报告、checkpoint 的路径规则；对比报告未指定 experiment 时，
  可以按唯一 run name 跨 experiment 查找结果。显式指定时只读该目录。
  批量训练与汇总共用这里的 run 命名规则。
- `refresh_single_run_figures.py`
  从已有 metrics / summary 重新生成单次实验图。
- `paper_plotting.py`
  单模型、模型对比和多 seed 图共享的论文绘图样式、颜色、尺度和 PNG/PDF 保存逻辑。
- `requirements.txt`
  Python 依赖的锁定版本。
- `environment.yml`
  `vit_research` Conda 环境入口，Python 固定为 3.11。

一句英文解释：

`result_paths.py is the artifact router of the project.`

## `models/`

- `registry.py`
  注册模型、定义默认超参数、将模型同数据加载入口配对。
- `vit.py`
  原始 baseline ViT，带 learnable positional embedding。
- `vit_baseline.py`
  不加位置编码的 ViT baseline。
- `vit_axis_sinusoidal.py`
  row-wise / column-wise / radial / additive / multiplicative / squared multiplicative、
  hybrid PE、row/column latent fusion 等 sinusoidal 变体。
  另含 `ViTSequenceSinusoidal`：完整序列索引的固定1D正弦 PE，注册为
  `vit_row_major_sinusoidal_1d` 和 `vit_col_major_sinusoidal_1d`。
  `tests/test_sequence_sinusoidal.py` 验证实际 encoder 输入中的 patch/PE 对应、
  64种 PE、旧模型行为、梯度和 checkpoint 重建。
- `unfolding.py`
  patch flatten / unfolding 顺序工具，支持 normal row、normal column、proper row、proper column。
- `vit_rope.py`
  1D RoPE 版本。
- `vit_rope_2d.py`
  2D RoPE 版本。

## `datasets/`

- `registry.py`：数据集名称、类别数、默认输入尺寸，以及 ViT / ResNet 的数据加载分发。

- `cifar10_data.py`
  CIFAR-10 数据读取和类别名。
- `cifar100_data.py`
  CIFAR-100 数据读取、固定 train/validation 划分和数据集专属标准化。
- `svhn_data.py`
  SVHN 官方 train/test split、固定 train/validation 划分、数字类别名和无水平翻转的
  数据集专属增强/标准化。可选 `extra` split 不用于正式实验。
- `cadb_data.py`
  CADB 数据读取、标签解析、split、dataloader。
- `synthetic_orientation_data.py`
  synthetic 数据集生成与加载。

## `docs/`

- `PROJECT_STRUCTURE.md`
  项目结构说明。
- `RESEARCH_PLAN.md`
  当前研究主线、实验协议、下一步计划。
- `PROJECT_LOG.md`
  项目日志，记录最近做了什么、学到了什么、接下来做什么。
- `LEARNING_NOTES.md`
  代码理解、PyTorch 语法、实现逻辑笔记。
- `FIGURE_STANDARD.md`
  论文实验图的统一规范，包括 test holdout、单模型图、模型对比图和多 seed mean ± std 图。

## 运行产物目录

- `data/`
  本地数据集，不提交。
- `results/`
  实验结果、图和报告。
- `checkpoints/`
  保存最佳模型参数。

按研究问题查阅[实验与权重导航](EXPERIMENT_GUIDE.md)，不要根据时间戳或文件名判断实验是否正式。
`python index_experiments.py` 扫描下述标准四件套，更新本机 `results/reports/inventory/`，不改动原始产物。

## 当前统一的实验目录结构

现在默认按 `experiment_name` 归档，风格和之前的 `cadb_elements_positional_100e` 一致：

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

如果不显式传 `--experiment-name`，默认会用 `dataset` 名字作为实验目录名。

## Dissertation and generalisation additions (2026-08-07)

- `datasets/cifar100_data.py`
  CIFAR-100 train/validation/test loaders, 100 class names and dataset-specific normalisation.
- `generate_thesis_statistics.py`
  Validates and aggregates the 160 final CIFAR-10 summaries for thesis tables.
- `generate_patch_mapping_report.py`
  Exports the deterministic patch-to-position audit table.
- `run_low_data_sweep.py`
  Retains the earlier two-model reduced-data proposal; it is not the reproduction
  command for the completed four-model `lr=1e-3` result set.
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
  Generates the frozen teacher-requested selected-test table and seven-figure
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
