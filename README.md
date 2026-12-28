# Compact ViT · 位置编码实验

[English documentation](README.en.md)

在共享的 compact ViT 上比较位置编码。学位论文包含单轴、二维组合、patch 分配、低数据与融合实验；
当前跨数据集比较只取 **Row-major 1D、Column-major 1D、Learnable、Shifted Additive、Shifted Multiplicative、Radial**。

| 想做什么 | 从这里开始 |
|---|---|
| 看最新复盘与复现风险 | [研究复盘](docs/RESEARCH_AUDIT.md)：EuroSAT 类别误差、验证集位置干预、低数据反转及报告勘误 |
| 看结果、找图、决定是否补跑 | [实验与权重导航](docs/EXPERIMENT_GUIDE.md)：六数据集结果表、原始来源与缺口 |
| 找某一个 seed 的权重 | 运行 `python index_experiments.py`，打开 `results/reports/inventory/runs.csv` |
| 改模型或接入数据 | [项目结构](docs/PROJECT_STRUCTURE.md) · [模型注册](models/registry.py) · [数据集注册](datasets/registry.py) |
| 看已做过的工作 | [项目日志](docs/PROJECT_LOG.md) · [研究计划](docs/RESEARCH_PLAN.md) · [旧版 README 与命令](docs/README_HISTORY.md) |
| 了解实现和画图规范 | [学习笔记](docs/LEARNING_NOTES.md) · [图表规范](docs/FIGURE_STANDARD.md) |

## 先查看，不启动训练

在仓库根目录操作。首次创建用 `conda env create -f environment.yml`，已有环境直接激活。
Windows CUDA 与 macOS 安装差异见[历史环境说明](docs/README_HISTORY.md#环境)。

```powershell
conda activate vit_research
python index_experiments.py
python train_cifar10_experiment.py --help
python run_seed_sweep.py --help
```

索引只更新 `results/reports/inventory/` 中的 README 和 CSV，不加载权重或修改原实验。
在新机器上，先同步所需的 `results/<experiment>/` 和 `checkpoints/<experiment>/`；仅拉取 Git 并不会得到完整实验。

## 训练与汇总入口

- [单次训练](train_cifar10_experiment.py)：名称沿用历史，实际支持多个数据集。用 `--model`、`--seed`、`--run-name`。
- [批量训练](run_seed_sweep.py)：`--models`、`--seeds`、`--run-prefix`。只传 seeds 默认跑 No PE、Learnable、1D RoPE，**不是**当前六模型。一般显式选模型；`--all-models` 包括不适用于所有数据集的 ResNet。
- [多 seed 汇总](summarize_seed_sweep.py)：传入相同的 experiment、models、seeds 和 run-prefix。默认表为 mean ± SD，不等于 95% CI。
- [外部六模型队列](run_external_pe_benchmark.py) · [外部比较报告](generate_external_pe_report.py)：DTD、EuroSAT、PCam。原始数据准备和运行命令见[专节](docs/README_HISTORY.md#external-pe-benchmark-dtd-eurosat-rgb-and-patchcamelyon)。

示例只展示如何汇总本机已有的 CIFAR-10 两条 1D 基线，会写入该实验的 reports 子目录，不训练：

```powershell
python summarize_seed_sweep.py --experiment-name cifar10_sequence_sinusoidal_2models_5seeds_lr3e4 --run-prefix seq1d --models vit_row_major_sinusoidal_1d vit_col_major_sinusoidal_1d --seeds 42 43 44 45 46 --reference-model vit_row_major_sinusoidal_1d --report-name sequence_review
```

### 参数约定

[共享参数](experiment_options.py)在单次训练和 sweep 中各解析一次。模型默认值来自注册表。正式实验需显式指定协议：

| 参数 | 单次默认 | Sweep 默认 | 当前六模型方案 |
|---|---|---|---|
| `--epochs` | 5 | 20 | 100 上限 |
| `--early-stopping-patience` / `--early-stopping-min-delta` | 关闭 / 0 | 5 / 0.001 | 10 / 0.001 |
| `--batch-size` / `--lr` / `--weight-decay`（ViT） | 128 / 0.0003 / 0.05 | 同左 | 同左 |
| `--split-seed` | 未指定 | 未指定 | 42；DTD、PCam 使用官方划分 |
| `--early-stopping-metric` | val_acc | val_acc | val_acc |
| `--lr-plateau-patience` / `--lr-plateau-factor` / `--lr-plateau-min-lr` | 5 / 0.5 / 1e-6 | 同左 | 同左 |

- `--dataset` 默认 cifar10；CIFAR 和 SVHN 的 ViT 输入固定 32 px，不能靠 `--image-size` 改分辨率。外部数据集默认 64 px。尺寸须为 patch 大小的正整数倍。
- ViT 四种 dropout 默认 0；仅 RoPE 使用 `--rope-base`（默认 10000）。ResNet 默认 batch 64、lr 0.0001、weight decay 0.01。CADB 和 synthetic 专属参数见单次训练的 `--help`。
- 新实验使用唯一 `--experiment-name`，缺省为数据集名。复用时启用 `--skip-existing`，核对配置、历史与非空权重；它不恢复中断 epoch，不验证权重内容。遇到冲突先查目录，不要关闭检查覆盖旧结果。

## 如何读结果

只用验证集选权重，测试集仅评估选中的 checkpoint。以 summary 的 `selected_model.epoch`、`test_acc`、`test_loss` 为准；停止轮次在 `final_epoch.epoch`。旧版顶层 best 字段可能对应 F1 峰值，不能据此反推选模。
正式比较用同数据集、同协议的五个 seed；配对差值先按 seed 相减再统计。验证曲线用于解释训练过程。
