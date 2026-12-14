# 复现 SO‑101 抓放充电头实验

可以先用已训练的权重跑离线评估，几分钟内看到预测动作与人工示范的差距。想试训练参数时，再跑两步检查或完整对照实验。以下命令以 Windows PowerShell 为例。

## 1. 下载实验文件

安装 Git LFS 后运行以下命令。已经克隆仓库时，从仓库根目录执行 `git pull` 和 `git lfs pull`，然后进入实验目录。ACT 的相机视频和权重通过 Git LFS 下载，合计约 385 MiB。完整克隆还会下载 Diffusion Policy 的约 1.07 GB 权重。

```powershell
git lfs install
git clone https://github.com/dbblzy/VLA-learn.git
cd VLA-learn
git lfs pull
cd experiments/so101-charger-act
```

| 路径 | 内容 |
| --- | --- |
| `dataset/data/` | 27,919 帧的关节位置、动作和时间等字段 |
| `dataset/meta/` | 50 条轨迹的任务、分段索引和统计信息 |
| `dataset/videos/` | 正面和腕部相机的两段视频，30 FPS |
| `checkpoints/035000/` | ACT 推理权重、配置、输入归一化与输出反归一化参数 |
| `metrics/experiment.json` | 原实验的训练与验证编号、指标和检查点选择记录 |
| `checksums.sha256` | 数据集文件与模型权重的 SHA‑256 |

数据根目录是 `dataset`，其下同时含有 `data`、`meta` 与 `videos`。要辨别 LFS 下载是否完成，可以用 `git lfs ls-files` 查看两段视频和权重，行内的 `*` 表示工作区中有实际文件。

## 2. 安装 Python 环境

实验使用 Python 3.11、LeRobot 0.4.3 和 PyTorch 2.7.1。下面安装适用于 NVIDIA GPU 的 CUDA 12.8 版本。`py -3.11` 找不到时，先安装 Python 3.11，或使用系统中对应的 `python`。

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

如果只用 CPU 做离线评估，安装 PyTorch 时把软件包地址末尾的 `/cu128` 改为 `/cpu`，评估时用 `--device cpu --batch-size 1`。评估和训练均用 PyAV 读取相机视频。

## 3. 评估已训练的模型

```powershell
.\.venv\Scripts\python.exe scripts/evaluate_act_checkpoint.py dataset checkpoints/035000 --device cuda
```

输出里的 `normalized_action_mae_30` 是前 30 步的归一化动作平均绝对误差，原实验约为 `0.1355`。`validation_sampled_frames` 应为 `1155`，`valid_action_values_30` 应为 `202536`。硬件和精度设置不同可能影响小数点后的结果。评估直接读录制数据，真机的抓放成功率需要另外测试。

## 4. 从头训练

先跑两次优化器更新，检查读视频、模型前向反向、保存检查点和离线评估是否连通。首次从头训练会下载 ResNet‑18 的 ImageNet 初始权重。

```powershell
.\.venv\Scripts\python.exe scripts/run_act_experiments.py dataset runs/smoke --smoke-only
```

训练说明和报错写在 `runs/smoke/holdout_smoke.log`。验证结果写在 `runs/smoke/holdout_smoke/checkpoints/000002/validation.json`。每次运行请使用新的输出目录。

跑完整对照实验时执行：

```powershell
.\.venv\Scripts\python.exe scripts/run_act_experiments.py dataset runs/full
```

脚本先对三组配置各训练 5,000 步，再把验证误差最低的一组继续训练到累计 50,000 步。默认批大小为 8，训练有 6 个数据加载进程。显存不足时可以在命令后加 `--batch-size 4`。数据加载进程有问题时可以加 `--workers 0`。修改批大小后应记录配置差异，再比较结果。

`runs/full/experiment.json` 记录获选试验、最佳检查点和最终指标。每个检查点都有自己的 `validation.json`。本仓库的 `checkpoints/035000/` 用于推理和评估。要继续某次新训练，请使用 `runs/` 中带 `training_state` 的完整检查点。

指标、验证轨迹与训练配置的对照见 [实验结果](results.md)。ACT 的动作块和张量形状见 [学习笔记](learning-notes.md)。
