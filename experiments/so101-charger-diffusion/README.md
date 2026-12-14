# SO‑101 抓放充电头 · Diffusion Policy

用与 [ACT 实验](../so101-charger-act/README.md)相同的 50 条双相机示范，比较训练速度、动作误差和推理耗时。训练数据按轨迹划分，编号从 0 开始，`4, 9, …, 49` 这 10 条留作验证。只有 40 条训练轨迹参与动作和关节位置的统计。

[从一个夹爪学去噪](learning-notes.md) · [逐轮结果和矩阵变化](model-details.md) · [实验记录](results.md)

> 权重文件正在上传到 Git LFS。当前已提供代码、训练配置、数据和验证记录。上传完成后可拉取 `model.safetensors`，从头训练无需这份权重。

## 直接使用 50,000 步权重

仓库中提供[选中的模型和配置](checkpoints/050000/)、[验证分数](checkpoints/050000/validation.json)和[完整训练代码](scripts/)。DDIM 10 轮和 DDPM 100 轮都是这同一份权重。模型文件为 1,066,516,696 字节，Git LFS 对象的 SHA-256 为 `f00460042a8e272663507c21a453f115f294607e10706c6dc9c62a24ee2b9356`。同级 ACT 实验提供双相机视频、轨迹和元数据。

下面是 Windows PowerShell 的完整流程。已有仓库时，进入仓库根目录后执行 `git pull --ff-only` 和 `git lfs pull`，然后从进入实验目录的命令继续。使用 Git LFS 拉取权重和原始视频，完整仓库的 LFS 对象合计约 1.47 GB。

```powershell
git lfs install
git clone https://github.com/dbblzy/VLA-learn.git
Set-Location VLA-learn
git lfs pull
git lfs ls-files --size
Set-Location experiments/so101-charger-diffusion
Get-FileHash checkpoints/050000/model.safetensors -Algorithm SHA256

py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
& $py scripts/prepare.py runs/cache
& $py scripts/replay_ddim.py runs/cache checkpoints/050000 --episode 14 --frame 350 --seed 42
```

只在 CPU 看回放时，可将安装命令中的 `/cu128` 换成 `/cpu`。回放仅使用 CPU，不会控制机械臂。第一次准备双相机缓存约需 7.67 GiB 磁盘空间，已有同一份缓存时跳过准备命令。回放会依次显示 10 轮去噪中第 2 行的 6 个值，以及夹爪当前读数、示范目标和模型输出。

### 从头训练的最短路径

使用上面的环境和缓存，准备一张支持 BF16 的 NVIDIA GPU。正式训练会把整个图像缓存放入显存。A800 这次运行中，PyTorch 峰值分配约 13.22 GiB。额外留出约 15 GiB 磁盘空间保存 10 份模型和恢复状态。以下命令在当前 PowerShell 会话运行。

```powershell
& $py -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
& $py -u scripts/long_run.py runs/cache runs/long-01 --steps 50000
```

训练完成后看 `runs/long-01/summary.json` 的 `best_steps`。模型、配置和归一化参数在相应的 `dp-XXXXXX/` 内。仓库中的 `checkpoints/050000/` 用于推理，训练的优化器状态 `latest.pt` 保留在原训练目录。下文的 `python` 指已经安装好这些依赖的 Python。在上面的 PowerShell 会话里可用 `& $py` 代替 `python`。

| 脚本 | 用途 |
| --- | --- |
| [prepare.py](scripts/prepare.py) | 校验帧号和时间，解码双相机视频 |
| [train.py](scripts/train.py) | 划分训练和验证数据，准备动作表，搭建模型并更新参数 |
| [long_run.py](scripts/long_run.py) | 正式训练、每 5,000 步保存和验证、断点恢复 |
| [evaluate.py](scripts/evaluate.py) | 对照 ACT 和扩散模型，计算前 8 步的动作误差与生成耗时 |
| [replay_ddim.py](scripts/replay_ddim.py) | 单条样本的 CPU 逐轮回放，默认读取第 14 号轨迹的第 350 帧 |

## 5,000 步试训和 ACT 对照

这部分是单独的短实验，可以跳过。这里使用另一份目录，不覆盖 50,000 步的结果。对照评估会读取同级 `so101-charger-act` 中的权重。

```powershell
python -m pip install -r requirements.txt
$run = 'runs/pilot-01'
python scripts/prepare.py $run
python scripts/train.py $run --steps 5000
python scripts/evaluate.py $run
```

- `prepare.py` 顺序解码 27,919 对图像，核对每条轨迹的起止位置。正面图等比缩放到 256 × 144，上下各填充 24 行。腕部图缩放到 256 × 192。两路都保留整个视野，关闭模型内部裁剪。预览存到 `preview.png`，缓存 `rgb.npy` 约 7.67 GiB，可重复使用。
- `train.py` 默认把缓存放入显存。先用仓库权重的内存副本对 ACT 做 220 步速度测试，再从头训练 Diffusion Policy。只需训练后者时加 `--skip-act`，显存不足时加 `--cpu-cache`，改用 CPU 取图。每组实验使用独立输出目录。
- `evaluate.py` 默认对照仓库里的 ACT 35,000 步权重。如有 ACT 的 5,000 步短动作块权重，加 `--act5000 <pretrained_model目录>`。评估读取录制数据，不连接机械臂。使用其他训练步数时，给训练和评估传入相同的 `--steps`。

## 单卡训练 50,000 步

正式训练从头开始。试训使用了 5,000 步的学习率计划，结束时学习率已接近零，且只保存了模型和归一化参数。正式训练把学习率衰减过程拉长到 50,000 步，单独保存每个阶段的结果。

在本实验目录运行以下命令。这里只需要同级 ACT 实验的 `dataset/`，可以跳过下载 ACT 权重。先安装训练依赖，再选择一张可用的 GPU。已有 `rgb.npy` 时跳过 `prepare.py`，把缓存目录作为 `long_run.py` 的第一个参数。第二个参数是本次训练的新输出目录。

```bash
python scripts/prepare.py runs/cache
python -u scripts/long_run.py runs/cache runs/long-01 --steps 50000
```

每次更新用 8 份样本，采用 BF16 混合精度。脚本把图像缓存常驻显存。每训练 5,000 步就保存一次模型，再用同一套权重对 10 条验证轨迹分别做 DDIM 10 轮和 DDPM 100 轮去噪。验证期间训练步数会暂时停住。看到 `Validation complete 5000` 就表示第一轮验证结束。

| 在 `runs/long-01/` 里看什么 | 含义 |
| --- | --- |
| `diffusion.json` | 已训练步数、每段训练的平均损失和用时。用时不含保存与验证。 |
| `dp-005000/` 等目录 | 每份权重、模型配置、归一化参数和该步的 `validation.json`。 |
| `summary.json` | `best_steps` 分别列出两种采样方式下前 8 步动作误差最低的步数。`complete` 在最后一次验证完成后变为 `true`。 |
| `latest.pt` | 最近一次保存的步数、优化器和随机数状态。恢复时还要保留对应的 `dp-*/model.safetensors`。 |

如果训练意外中断，确认原进程已经退出，且 `latest.pt` 和对应的模型权重都存在，再用相同的数据、输出目录和总步数恢复。`--steps 50000` 表示训练到第 50,000 步。比如第 5,000 步保存后又训练了 300 步才中断，恢复会从第 5,000 步的记录接着训练，重做那 300 步。

```bash
python -u scripts/long_run.py runs/cache runs/long-01 --steps 50000 --resume
```

## 怎样回放笔记里的夹爪动作

[离线回放脚本](scripts/replay_ddim.py)只读录制数据，在 CPU 上显示第 2 行的 6 个数如何从随机噪声变为模型预测。最后三行给出夹爪当前值、人的 8 个目标和模型的 8 个目标。默认选择第 14 号轨迹的第 350 帧，随机种子为 42。前两个路径分别指向含 `rgb.npy` 的缓存目录和含 `model.safetensors`、`config.json`、`normalization.json` 的权重目录。

```bash
python scripts/replay_ddim.py runs/pilot-01 runs/pilot-01/dp-005000
python scripts/replay_ddim.py runs/cache runs/long-01/dp-050000 --episode 14 --frame 350 --seed 42
```

第一条使用本机试训的目录结构。第二条换成正式训练的最终权重，缓存可沿用第一条的 `runs/pilot-01`。不同硬件或库版本下数值可能有轻微差异。脚本不连接机械臂。

## 训练时发生了什么

一批 8 份样本，图像张量合并为 `[8, 2, 2, 3, 192, 256]`。两个 `2` 分别代表上一时刻与当前时刻、正面与腕部两台相机。`3` 是 RGB 三通道，最后两个数是高和宽。状态张量为 `[8, 2, 6]`。

每份示范取从 `t−1` 到 `t+14` 的 16 行动作，合起来是 `[8, 16, 6]`。从 100 个噪声等级里为每份样本随机取一个等级，给示范加噪。网络看图像、状态、带噪动作和噪声等级，预测添加的噪声。计算均方误差后更新一次参数。靠近轨迹边界时复制边缘值并屏蔽填充动作，每条训练轨迹的最后 7 帧不作起点。

推理时，先生成一张随机动作表，再多轮去噪。第 1 行对应过去，取第 2 至 9 行作为从 `t` 到 `t+7` 的动作，单样本输出 `[1, 8, 6]`。同一份权重分别测试默认 DDPM 100 轮和 DDIM 10 轮，后者用 `trailing` 时间步间隔。

## 怎么读试训输出

- `act_speed_only.json` 和 `diffusion.json` 记录各时段用时。训练速度对照使用两者的第 21 到 220 步，丢掉 20 步预热。两者使用同一显卡、同一分辨率、同一起始帧序列、相同批大小和 BF16 混合精度，保留各自的观测长度、动作块长度和优化器。缓存准备、验证和写盘另计。
- `dp-005000/` 保存模型权重、网络配置和本实验脚本使用的归一化参数。这里未保存优化器状态。训练采用 Adam，学习率先用 500 步升到 `1e-4`，再余弦下降。5,000 步和 50,000 步的学习率曲线不同。
- `evaluation.json` 中的推理延迟测量输入已在显卡上时，生成一整块动作的耗时。每种配置先预热 3 次，再同步计时 15 次。实际推理还要考虑相机、数据传输和机械臂控制的耗时。
- 离线验证每条轨迹从首帧起每隔 5 帧取样。ACT 原有权重使用原分辨率，Diffusion Policy 使用训练时的缩放图。两者都把动作转换到训练集均值和标准差定义的尺度，比较前 8 步有效动作的平均绝对误差。动作误差不能代替真机成功率。
