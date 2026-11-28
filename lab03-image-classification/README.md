# 实验三 · CIFAR-10 图像分类

本实验使用 PyTorch 实现从数据划分、模型训练到测试评估的完整流程。模型包括基础 CNN、加入 SE 通道注意力的 CNN，以及随机初始化和 ImageNet 预训练微调两种 ResNet-18。通过固定数据划分和训练设置，分别比较数据增强、模型架构、初始化方式与损失函数。

正式实验共完成 15 次 80 轮训练。预训练微调的 ResNet-18 在官方原图测试集上的准确率为 **95.76%**。实验结论和小型结果表见 [RESULTS.md](RESULTS.md)。

## 项目结构

```text
lab03-image-classification/
├─ cifar10/        数据准备、模型、训练和独立评估
├─ config/         正式训练参数和实验分组
├─ workflows/      正式流程、损失函数对照和训练轮数对照
├─ visualization/ 训练曲线、混淆矩阵、Grad-CAM 和报告组图
├─ results/        已完成实验的小型结果表
├─ README.md
├─ RESULTS.md
└─ requirements.txt
```

进入 `lab03-image-classification` 后，使用 `python -m 包名.模块名` 运行下文命令。数据和运行产物默认分别生成在项目根目录的 `data/` 和 `runs/`。

## 环境与安装

以下命令在 Windows PowerShell 中从本目录执行。正式批量运行和两个补充训练入口使用 Windows 文件锁。建议使用 Python 3.10–3.13，正式训练使用 NVIDIA GPU。本项目使用 PyTorch 2.6.0 和 Torchvision 0.21.0。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
# GPU 环境，使用 CUDA 12.6 对应的 PyTorch 安装包
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

仅使用 CPU 时，先用 CPU 安装源安装同版本的 PyTorch 和 Torchvision，再安装其余依赖。下文的单组训练、评估与 Grad-CAM 命令均可附加 `--device cpu`。如果 PowerShell 禁止运行激活脚本，可以直接用 `.venv\Scripts\python.exe` 代替命令里的 `python`。中文图默认使用 Windows 的微软雅黑字体。

```powershell
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 准备数据

```powershell
python -m cifar10.data prepare
```

数据由 Torchvision 下载到 `data/`。下载后，程序按每类 4,500 张训练图、500 张验证图进行固定划分，使用划分种子 42，把索引写入 `data/split_seed_42.json`。10,000 张官方测试图保留用于正式评估。R2 首次训练还会下载 ImageNet 预训练权重。

已经准备好数据时，可以通过 `$env:CIFAR10_DATA_DIR='数据目录的绝对路径'` 复用该目录。数据归档应放在该目录下，文件名为 `cifar-10-python.tar.gz`，Torchvision 校验的 MD5 为 `c58f30108f718f92721af3b95e74349a`。默认输出位置为本项目的 `runs/`。如需完全隔离另一套运行，可在启动命令前设置 `CIFAR10_RUNS_DIR`，并在流程结束后移除该环境变量。

## 快速验证

小规模配置每类使用 32 张训练图和 16 张验证图，训练两轮。以下命令验证基础 CNN 的数据读取、训练、断点续跑、独立评估和绘图。试跑使用验证集，输出在 `runs/smoke`，与正式实验分开。

```powershell
python -m cifar10.train --experiment B --profile smoke --seed 42 --stop-after 1
python -m cifar10.train --resume runs/smoke/B/seed_42
python -m cifar10.evaluate --run runs/smoke/B/seed_42 --split validation --conditions clean dark_light dark_heavy occ_light occ_heavy
python -m visualization.plot_results --runs runs/smoke --split validation --chinese
```

首次运行使用尚未创建的目录。试跑已完成后，可从评估命令继续，或设置新的 `CIFAR10_RUNS_DIR` 并将命令中的 `runs` 路径同步替换为新目录。想验证另外两类模型，可先用同一试跑配置完成 C、D、E，再运行下列命令：

```powershell
foreach ($group in @('C', 'D', 'E')) {
    python -m cifar10.train --experiment $group --profile smoke --seed 42
}
python -m cifar10.config select-policy --profile smoke --seeds 42
foreach ($group in @('R1', 'R2', 'S')) {
    python -m cifar10.train --experiment $group --profile smoke --seed 42 --selection runs/smoke/phase1_selection.json
    python -m cifar10.evaluate --run "runs/smoke/$group/seed_42" --split validation
}
```

## 复现正式实验

```powershell
python -u -m workflows.formal_pipeline
```

| 阶段 | 分组 | 训练种子 | 对照内容 |
| --- | --- | --- | --- |
| 数据增强 | B、C、D、E | 42、43、44 | 裁剪与翻转基线、加亮度扰动、加随机遮挡、两者组合 |
| 模型比较 | E、R1、R2、S | 42 | 基础 CNN、随机初始化 ResNet-18、预训练微调 ResNet-18、CNN-SE |

数据划分、预处理与训练参数定义在 `config/experiments.json` 中。四种增强共用裁剪、翻转和归一化，根据实验组分别启用亮度扰动和随机遮挡。正式训练使用 AdamW、权重衰减 0.01、批大小 128、80 轮。学习率前 5 轮线性预热至 0.0005，之后余弦衰减至 0.000005。GPU 训练使用混合精度。

正式入口先训练 B–E 的 12 次运行，用三个种子的平均最佳验证准确率选择增强策略。再以选定策略训练 R1、R2、S，复用该增强策略的种子 42 基础 CNN 作为对照。本次实验选中的是 E。模型在验证准确率最高的一轮保存可用于评估的权重。正式测试对 B–E 评估原图、两档调暗和两档遮挡，对 R1、R2、S 评估原图。

过程状态写在 `runs/formal_status.json`。中断后执行同一命令，会跳过配置一致且训练完整的运行，并从最近保存的检查点恢复未完成的运行。GPU 和软件环境差异可能带来数值变化，可与 [results/summary.csv](results/summary.csv) 中的本次运行结果对照。

## 独立评估与出图

评估只需要训练配置、验证摘要、最佳权重和 CIFAR-10 数据。以下示例重跑已经完成的 R2 原图测试：

```powershell
python -m cifar10.evaluate --run runs/R2/seed_42 --split test
python -m visualization.plot_results --split test --chinese
```

评估输出位于 `runs/<组>/seed_<种子>/evaluation/<split>/`。`metrics.json` 保存总体和逐类准确率、混淆矩阵等指标，`predictions.csv` 保存样本编号、标签、预测及置信度。对同一个运行和数据分割重新评估时会刷新这两份文件。如需评估 B–E 的五个条件，在一次命令中传入 `--conditions clean dark_light dark_heavy occ_light occ_heavy`。

正式入口结束后，`runs/figures_test/` 含基础曲线、混淆矩阵、汇总表与同图 Grad-CAM。中文版本和报告候选图可以这样生成：

```powershell
python -m visualization.plot_results --split test --chinese
python -m visualization.report_figures
python -m visualization.report_figures --training-curves
python -m visualization.diagnostic_figures
python -m visualization.plot_preprocessing
```

中文基础输出在 `runs/figures_test_zh/`。诊断图包括 R2 的置信度校准残差和 t-SNE 特征分布。完成下面的损失函数对照后，运行 `python -m visualization.build_report_pngs` 可生成报告所用的结构图、训练对照、Grad-CAM 和损失函数校准图，输出到 `runs/report_pngs/`。只生成模型结构图可运行 `python -m visualization.build_report_pngs --architecture-only`。

`python -m visualization.build_chapter4_figures` 用正式报告的固定样本编号重绘横排训练曲线、四模型混淆矩阵、误判样本和 Grad-CAM 等图，输出到 `runs/report_pngs/chapter4/`。样本组图依赖原实验的预测关系。对新的训练结果，可以按预测明细重新选样，并用 `python -m visualization.gradcam --help` 查看比较任意已选样本的方法。

## 补充实验

```powershell
# 完成正式实验后，复用 R2 的交叉熵结果并训练两种补充损失
python -m workflows.run_loss_ablation
# 可选，独立训练 120 轮 R1，与原 80 轮 R1 比较验证表现
python -m workflows.run_epoch_budget
```

损失函数对照固定 R2、选定增强、种子 42 和训练预算，比较标准交叉熵、标签平滑（0.1）与 Focal Loss（γ = 2）。本次结果只在验证集上报告，详见 [results/loss_comparison.json](results/loss_comparison.json)。120 轮实验使用自己的学习率计划，结果写在 `runs/supplementary/`，不影响正式的 15 次运行。完成该实验后再运行 `python -m visualization.diagnostic_figures`，即可生成训练预算比较图。

## 运行记录

每次训练保存 `config.json`、`history.csv`、`validation.json`、评估权重 `best.pt` 和续跑权重 `last.pt`。这些文件和完整数据集由程序在本地生成，Git 默认忽略 `data/`、`runs/`、模型权重和日志。
