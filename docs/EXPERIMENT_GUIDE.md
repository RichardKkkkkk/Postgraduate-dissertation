# 实验与权重导航

先选研究问题，再找实验目录。这里是本次整理时的本机快照，不会随新训练自动更新。
[项目入口](../README.md) · [模型和数据接口](PROJECT_STRUCTURE.md) · [研究记录](RESEARCH_PLAN.md)

## 1. 如果准备写跨数据集文章

下表只看六个指定模型，完整的 35 组各有 seeds 42–46，共 175 份摘要。
每格为 **平均 test accuracy (%) / 平均 test loss**。均从 `selected_model` 读取。
这是选材表，不替代带 95% CI 的正式报告，也不作显著性判断。

| 数据集 | Row-major 1D | Col-major 1D | Learnable | Shifted add | Shifted mult | Radial |
|---|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 76.760 / 0.8033 | 77.846 / 0.7760 | 78.602 / 0.7671 | 77.148 / 0.8327 | 78.082 / 0.7535 | 75.644 / 0.8296 |
| CIFAR-100 | 46.864 / 2.3157 | 47.720 / 2.2823 | 50.396 / 2.1858 | 46.680 / 2.3341 | 48.218 / 2.2184 | 未跑 |
| SVHN | 93.798 / 0.2491 | 93.805 / 0.2311 | 94.033 / 0.2391 | 92.918 / 0.2628 | 93.143 / 0.2582 | 89.090 / 0.3954 |
| DTD | 12.915 / 3.6222 | 12.670 / 3.6965 | 15.309 / 3.6895 | 13.149 / 3.6978 | 14.128 / 3.6525 | 14.277 / 3.5799 |
| EuroSAT | 88.533 / 0.4788 | 88.581 / 0.5111 | 89.252 / 0.4593 | 90.811 / 0.3578 | 90.807 / 0.4185 | 90.304 / 0.4403 |
| PCam | 80.728 / 0.4834 | 80.282 / 0.4438 | 81.731 / 0.4291 | 81.303 / 0.4717 | 81.294 / 0.4637 | 81.246 / 0.4407 |

两批实验均为 8×8 patch grid、AdamW、lr=0.0003、batch=128、最多 100 epochs，按验证准确率选权重。
前三个数据集为 32 px 输入、4 px patch；后三个为 64 px 输入、8 px patch，预处理不同。
在各数据集内部做同 seed 配对；不要将 175 条记录视作独立数据集或直接平均不同任务的准确率。

- **已有写作材料**：EuroSAT 两种 shifted 的均值都高于三条基线；SVHN 上却低于两条 1D 基线。两种 shifted 在 EuroSAT 相差不足 0.01 个百分点，不足以决定哪一种更优。
- **需要复核**：PCam 保存的验证指标可以重现，但这不能证明图像与标签配对、预处理或训练曲线正常。先核查数据与早停，再判断是否重训。DTD 最高平均准确率只有 15.309%，解释时需交代从零训练的限制。
- **有条件才补跑**：如果导师确认保留六个数据集且要求完整矩阵，仅缺 CIFAR-100 Radial 的五个 seed。在此之前，不给六种方法做不等样本的跨数据集总排名。

### 35 组的来源

每行先取两个完整 1D baseline，再取 Learnable、shifted 加法、shifted 乘法、Radial。
同目录还有其他方法时，只取下方六个 ID，核对 split_seed=42、lr=0.0003、无训练子集和 selected_checkpoint_only。

| 数据集 | 两条 1D 基线所在实验 | 其余方法所在实验 |
|---|---|---|
| CIFAR-10 | `cifar10_sequence_sinusoidal_2models_5seeds_lr3e4` | `cifar10_final_vit_models_5seeds` |
| CIFAR-100 | `cifar100_sequence_shift_ablation_4models_5seeds_lr3e4` | `cifar100_4models_5seeds_lr3e4`（缺 Radial） |
| SVHN | `svhn_sequence_sinusoidal_2models_5seeds_lr3e4` | `svhn_core_pe_9models_5seeds_lr3e4` |
| DTD | `dtd_external_pe_64px_6models_5seeds_lr3e4` | 同左 |
| EuroSAT | `eurosat_external_pe_64px_6models_5seeds_lr3e4` | 同左 |
| PCam | `pcam_external_pe_64px_6models_5seeds_lr3e4` | 同左 |

```text
vit_row_major_sinusoidal_1d
vit_col_major_sinusoidal_1d
vit_learnable_position
vit_additive_sinusoidal_shifted
vit_multiplicative_sinusoidal_shifted
vit_radial_sinusoidal
```

不要把 `vit_row_sinusoidal` / `vit_col_sinusoidal` 替换进前两项。旧模型是单轴消融。
本机三组外部数据集的现成报告：`results/reports/external_pe_20261125/external_pe_complete.pdf`。

## 2. 如果回看学位论文或扩展实验

| 用途 | 目录（位于 results/ 下） | 使用限制 |
|---|---|---|
| CIFAR-10 主实验 | `cifar10_final_vit_models_5seeds` | 32 × 5；包括单轴、旧 assignment、hybrid 和早期 fusion。并非 32 个独立 PE 假设。 |
| 数据量 | `cifar10_low_data_{1k,5k,10k}_4models_5seeds_lr3e4` | 每组 20 条。45k 参考取主实验对应模型。旧同名无 lr 后缀的目录为 0.001。 |
| Fusion | `cifar10_fusion_full_index_ablation_3models_5seeds_lr3e4` | 新增三组，第四组 axis + MLP 来自主实验；注意模型容量。 |
| 坐标对齐 | `cifar10_coordinate_aligned_unfolding_5seeds` | 新增部分 17/75，另有 25 条 normal_row 可按协议核验后复用。不能报告为完整五种子结果。 |
| 历史对照 | `cifar10_positional_8models*`、`cifar100_4models_5seeds` | 前者缺少当前测试协议标识，后者 lr=0.001。与主表分开。 |
| 其他 | `cadb_elements_positional_100e`、含 smoke 或 diagnostic 的目录 | CADB 是单 seed 多标签；其余为流程检查。 |

`run_low_data_sweep.py` 的默认值只选两个模型，不能直接还原四模型结果。复核以每次运行的 config 为准。

## 3. 如何找回某个模型

1. 在仓库根目录执行 `python index_experiments.py`，打开 `results/reports/inventory/runs.csv`。
2. 用 experiment、model、seed 筛选，再确认 run、lr、split_seed、train_subset 和 protocol。test_acc 为 0–1 比例。
3. 同一行的 summary、config、metrics、checkpoint 是相对仓库的配套文件。缺失或空文件留空并标注 issues。索引不替代严格加载，也不扫描任意旧散装目录。
4. 恢复固定 PE 时按相同注册名和 config 构建，不能只凭权重形状猜模型。固定位置表和 patch_order 不在 state_dict 内。
5. 迁移到另一台电脑时，成对复制同名实验的结果与权重，重新生成索引。Git 不等于数据备份；历史上已有 56 个权重被跟踪。不要对整个项目直接 git add .

本次盘点的唯一缺件是 coordinate-aligned 早期 smoke 的长模型名（seed 142）没有 summary。保留原件，不纳入统计。
