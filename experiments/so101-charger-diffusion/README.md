# SO‑101 抓放充电头 · Diffusion Policy

输入上一帧和当前帧的正面图、腕部图和关节位置，预测接下来 8 步的关节目标。脚本只做离线计算，不向机械臂发送指令。

[去噪入门](learning-notes.md) · [模型结构和矩阵变化](model-details.md) · [训练与验证结果](results.md) · [ACT 对照实验](../so101-charger-act/README.md)

**仓库不包含 Diffusion Policy 权重。** [检查点记录](checkpoints/050000/)保留了配置、归一化参数和验证分数。`git lfs pull` 会拉取同级 ACT 实验的双相机视频和 ACT 权重。需要运行本实验时，使用自己的本地模型目录，或按第 3 节从头训练。

| 想做什么 | 从哪里开始 | 需要什么 |
| --- | --- | --- |
| 先看一条预测 | 第 1、2 节 · [infer.py](scripts/infer.py) | 本地权重，CPU 即可。可以直接读取原视频 |
| 训练自己的模型 | 第 1、3 节 · [prepare.py](scripts/prepare.py)、[train.py](scripts/train.py)、[long_run.py](scripts/long_run.py) | 仓库数据和支持 BF16 的 NVIDIA 显卡 |
| 跟着数字看 10 轮去噪 | 第 4 节 · [replay_ddim.py](scripts/replay_ddim.py) | 本地权重和训练缓存，CPU 即可 |
| 对比 ACT 与扩散模型 | 第 5 节 · [evaluate.py](scripts/evaluate.py) | 两个模型的权重、训练缓存和显卡 |

## 1. 准备环境

本次使用 Python 3.11。以下命令在 Windows PowerShell 中运行。已有仓库时，在仓库根目录执行 `git pull --ff-only` 和 `git lfs pull`，然后进入实验文件夹。

```powershell
git lfs install
git clone https://github.com/dbblzy/VLA-learn.git
Set-Location VLA-learn
git lfs pull
git lfs ls-files --size
Set-Location experiments/so101-charger-diffusion

py -3.11 -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt
```

只使用 CPU 推理时，把 PyTorch 安装地址末尾的 `/cu128` 换成 `/cpu`。重新打开 PowerShell 后，回到实验文件夹并重新设置 `$py`。Linux 下在相同目录用已安装依赖的 `python` 替换 `& $py`。

## 2. 用本地模型做一次推理

把 `$ckpt` 改成自己的模型目录。下面使用第 3 节生成的目录举例。程序会在里面读取三个配套文件，迁移模型时请一起复制。

```text
dp-050000/
├── model.safetensors     学到的模型参数
├── config.json           模型结构、图像尺寸、动作长度
└── normalization.json    输入缩放和输出还原所用的统计量
```

### 从原视频预测

```powershell
$ckpt = 'runs/long-01/dp-050000'
& $py scripts/infer.py $ckpt --episode 14 --frame 350 --seed 42 --output runs/actions.json
```

程序从[原始数据](../so101-charger-act/dataset/)中读取第 14 号轨迹的第 349、350 帧及两组关节位置，无需生成 `rgb.npy`。`--frame` 是轨迹内从 0 开始的帧号。由于需要上一帧，最小可选值为 1。默认在 CPU 上用 DDIM 去噪 10 轮，有可用的 NVIDIA 显卡时可加 `--device cuda`。

终端打印 **8 行 × 6 列**，`runs/actions.json` 保存列名 `joints` 和完整数值 `actions`。下面是本次 50,000 步模型在 CPU 上的首尾两行。不同权重、硬件和随机种子会改变结果。

```text
       shoulder_pan  shoulder_lift  elbow_flex  wrist_flex  wrist_roll  gripper
t+0           6.713          2.100      38.213      30.235     -45.335   23.983
...
t+7           6.209          3.512      36.438      30.792     -45.559   23.797
```

从左到右依次是肩部旋转、肩部抬升、肘部弯曲、腕部弯曲、腕部旋转、夹爪。数值已还原为数据集里的目标位置。看第一行最后一列，夹爪当前读数是 `23.39`，模型给出的目标是 `23.98`，示范目标是 `16.43`。这次预测没有跟上示范的合拢动作。示范目标仅用于事后比较。

### 换成自己的图片

准备相邻两个时刻的同步观测，每个时刻有正面图、腕部图和 6 个关节读数。正面图宽高比为 16∶9，腕部图为 4∶3。用原始尺寸的图片，脚本会按训练时的方式缩放、补边和归一化。状态的顺序与上表一致，使用数据集相同的关节刻度。

将以下格式保存为 `input.json`，第一组是上一时刻，第二组是当前时刻。图片路径相对于 JSON 文件所在目录。请换成实际图片及其对应的状态值。

```json
[
  {"front": "front-349.png", "wrist": "wrist-349.png", "state": [7.8261, -0.1667, 42.1763, 30.0338, -44.5317, 23.9116]},
  {"front": "front-350.png", "wrist": "wrist-350.png", "state": [7.8261, -0.1667, 42.1763, 30.0338, -44.5317, 23.3918]}
]
```

```powershell
& $py scripts/infer.py $ckpt --input input.json --output runs/my-actions.json
```

使用 `--input` 时无需原始视频或训练缓存。`--episode` 和 `--frame` 仅适用于仓库录制数据。

## 3. 从头训练并选择模型

[数据集](../so101-charger-act/dataset/)包含 50 条轨迹，共 27,919 对图像。按整条轨迹划分，编号 `4, 9, 14, 19, 24, 29, 34, 39, 44, 49` 留作验证。只用其余 40 条轨迹计算状态和动作的统计量。

### 准备一次图像缓存

```powershell
& $py scripts/prepare.py runs/cache
```

`prepare.py` 顺序解码两路视频，核对帧号和时间。正面图等比缩放到 256 × 144，上下各填充 24 行。腕部图缩放到 256 × 192。两路都保留完整视野。查看 `runs/cache/preview.png` 检查画面。`rgb.npy` 占约 7.67 GiB，已有这份缓存时直接复用，重复准备会提示文件已存在。

### 训练 50,000 步

```powershell
& $py -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"
& $py -u scripts/long_run.py runs/cache runs/long-01 --steps 50000
```

第一条命令应输出 `True True`。第二条命令的两个目录依次是缓存目录和新的训练输出目录。正式训练把图像缓存常驻显存，批大小为 8，使用 BF16 混合精度。此次 A800 单卡训练中 PyTorch 峰值分配约 13.22 GiB，包含保存和验证共用时 66 分 44 秒。磁盘还需为 10 份检查点和恢复状态预留约 15 GiB。

每 5,000 步保存一次，分别用 DDIM 10 轮和 DDPM 100 轮验证同一份权重。看到 `Validation complete 5000` 表示第一轮验证完成。正式训练使用独立的 50,000 步学习率计划。

| `runs/long-01/` 中的文件 | 用途 |
| --- | --- |
| `diffusion.json` | 分段平均损失和纯训练用时 |
| `dp-005000/` 至 `dp-050000/` | 每次保存的三个模型文件和验证报告 `validation.json` |
| `summary.json` | `complete` 标记最后一次验证是否完成，`best_steps` 记录两种采样方式各自最佳的训练步数 |
| `latest.pt` | 优化器、随机数和进度等恢复信息，恢复时需要对应步数的模型文件 |

```powershell
$summary = Get-Content -Raw runs/long-01/summary.json | ConvertFrom-Json
$summary.best_steps
$ckpt = 'runs/long-01/dp-{0:D6}' -f [int]$summary.best_steps.DDIM10
& $py scripts/infer.py $ckpt --episode 14 --frame 350
```

本次两种采样方式都选中了第 50,000 步。验证集共 1,155 个起点，前 8 步共有 55,074 个有效动作分量。DDIM 的归一化平均绝对误差为 `0.077658`，ACT 35,000 步为 `0.091906`。真机抓放成功率还需单独测量。[查看全部十次验证](results.md)。

### 中断后恢复

确认上一次训练进程已经退出，保留原来的缓存、训练目录、`latest.pt` 和对应检查点。使用相同的总步数恢复。上次保存之后尚未写入检查点的训练步会重做。

```powershell
& $py -u scripts/long_run.py runs/cache runs/long-01 --steps 50000 --resume
```

## 4. 回放每一轮去噪

```powershell
& $py scripts/replay_ddim.py runs/cache $ckpt --episode 14 --frame 350 --seed 42
```

CPU 回放依次打印初始噪声、10 轮去噪中第 2 行的 6 个数，以及夹爪当前读数、示范目标和模型输出。回放做对照时要求同一条轨迹内有上一帧和从当前帧开始的 8 步动作。

| 阶段 | 单个样本的形状 | 每个数字的含义 |
| --- | --- | --- |
| 图像输入 | `[1, 2, 2, 3, 192, 256]` | 1 份样本、2 个时刻、2 台相机、3 个颜色通道、高 192、宽 256 |
| 状态输入 | `[1, 2, 6]` | 每个时刻 5 个关节位置和 1 个夹爪读数 |
| 观测编码 | `[1, 268]` | 两个时刻各有 `64 + 64 + 6` 个特征 |
| 整张动作表 | `[1, 16, 6]` | `t−1` 到 `t+14` 的 16 个时刻，每个时刻 6 个目标 |
| 取出第 2 到第 9 行 | `[1, 8, 6]` | 从当前时刻 `t` 到 `t+7`。去掉单样本维度后打印 8 行 6 列 |

训练时，程序给示范动作加上已知噪声，让网络估计这些噪声，用均方误差更新参数。推理时，从随机表开始反复估计和去除噪声。[逐轮数值与结构图](model-details.md)解释了 16 行动作怎样变成最后的 8 行。

## 5. 可选的 5,000 步试训与 ACT 对照

试训用单独的学习率计划，终点学习率接近零。正式实验第 5,000 步与短试训终点是两份不同的模型。以下命令将试训权重和评估结果放在已准备好 `rgb.npy` 的缓存目录中，避免重复解码视频。

```powershell
& $py scripts/train.py runs/cache --steps 5000
& $py scripts/evaluate.py runs/cache --steps 5000
& $py scripts/infer.py runs/cache/dp-005000 --episode 14 --frame 350
```

- `train.py` 默认在内存中载入同级 ACT 权重做 220 步速度测试，再训练扩散模型。只训练后者时加 `--skip-act`。试训显存不足时可加 `--cpu-cache`，让 CPU 保存图像缓存，网络训练仍使用显卡。
- `evaluate.py` 使用同级 ACT 35,000 步权重，输出 `evaluation.json`。如有 ACT 的 5,000 步短动作块权重，可加 `--act5000 <模型目录>`。更改试训步数后，两个脚本的 `--steps` 要相同。
- 正式训练已在 `long_run.py` 中逐次验证。用[正式训练记录](metrics/long-01-summary.json)和[对照结果](metrics/evaluation.json)可以直接复核报告中的数据。

## 常见问题

- **找不到 `model.safetensors`**　把 `$ckpt` 指向实际保存模型的目录。仓库的 `checkpoints/050000/` 只存元数据。`latest.pt` 用于恢复训练，推理只需第 2 节列出的三个文件。
- **视频打不开**　在仓库根目录运行 `git lfs pull`，检查 `git lfs ls-files --size` 中两路视频是否已下载。
- **如何核对原始权重**　本次正式实验的模型大小为 1,066,516,696 字节。执行 `Get-FileHash (Join-Path $ckpt 'model.safetensors') -Algorithm SHA256`，原文件的 SHA-256 为 `f00460042a8e272663507c21a453f115f294607e10706c6dc9c62a24ee2b9356`。重新训练的文件可能不同。
