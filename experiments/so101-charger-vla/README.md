# SO‑101 充电头实验 · SmolVLA 和 π0.5 共用代码

[SmolVLA 实验](../so101-charger-smolvla/README.md) · [π0.5 实验](../so101-charger-pi05/README.md) · [四种模型的对比](results.md) · [学习路线](../../ROADMAP.md)

[从基模训练 5,000 步，比较动作专家和 LoRA](long-run.md) · [LoRA 实现](lora.py)

[π0.5 的 Rank 16、32 和 64 对照实验](pi05-rank.md) · [从验证日志生成对照表](compare_ranks.py)

给模型正面图、腕部图、当前关节位置和一句任务指令，它会生成一张 `50 × 6` 的动作表。这里演示怎样微调模型、在验证集回放一帧，以及怎样看懂模型生成第一个夹爪目标的过程。全部脚本只处理离线数据。

**权重保存在本地。** 仓库提供代码、依赖和实验说明。首次运行需要准备公开的基础模型。要复现微调后的预测，还要有自己训练得到的 `best.safetensors` 及同目录的两个 JSON 文件。

## 1. 选择模型并安装环境

下面使用 PowerShell，起点是仓库根目录。运行 π0.5 时把第一行的模型名换成 `pi05` 再执行。两个虚拟环境相互独立，同一个数据缓存可以复用。训练和完整验证使用支持 BF16 的 NVIDIA GPU。

```powershell
$model = 'smolvla'  # 或 'pi05'
git lfs install
git lfs pull --include='experiments/so101-charger-act/dataset/videos/**'
Set-Location experiments/so101-charger-vla
py -3.11 -m venv ".venv-$model"
$py = ".\.venv-$model\Scripts\python.exe"
& $py -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r "requirements-$model.txt"
& $py -c 'import torch, transformers; print(transformers.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
```

Linux 下可以从仓库根目录按下列方式准备其中一个环境。切换模型时请重新指定 `model` 和 `py`。

```bash
model=smolvla  # 或 pi05
git lfs pull --include='experiments/so101-charger-act/dataset/videos/**'
cd experiments/so101-charger-vla
python3 -m venv ".venv-$model"
py=".venv-$model/bin/python"
"$py" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
"$py" -m pip install -r "requirements-$model.txt"
```

[共用依赖](requirements.txt)固定了 LeRobot 0.4.3。另有两份模型依赖。

| 环境 | 用到的版本 | 原因 |
| --- | --- | --- |
| [SmolVLA](requirements-smolvla.txt) | Transformers 4.57.1、tokenizers 0.22.0 | 加载 SmolVLM 的图像和语言处理器 |
| [π0.5](requirements-pi05.txt) | Transformers 4.53.3 上的 [LeRobot 专用提交](https://github.com/huggingface/transformers/commit/dcddb970176382c0fcf4521b0c0e6fc15894dfe0)、tokenizers 0.21.4、sentencepiece 0.2.1 | 包含 π0.5 需要的 Gemma、PaliGemma 和 SigLIP 修改。单独安装普通版 4.53.3 会缺少这些修改 |

正式训练用 Linux、Python 3.10.18、PyTorch 2.7.1+cu126、torchvision 0.22.1 和两套独立的 Transformers 依赖目录。服务器上的 SmolVLA 进程使用 huggingface-hub 0.36.0。为满足 LeRobot 的版本约束，独立安装说明将其固定在 0.35.3。π0.5 使用 0.34.4。Windows 回放环境使用 Python 3.11 和 PyTorch 2.7.1+cu128。

在 Windows 上，π0.5 会先建立参数占位符，再直接装入基础模型的参数。单帧回放按需读取视频缓存，减少大文件映射占用的系统内存。两个模型都已在 RTX 3090 上完成单帧 CUDA 回放。完整验证和训练使用 A800，表中的训练显存不能直接当作回放需求。

## 2. 准备视频和基础模型

从这节起在 `experiments/so101-charger-vla/` 执行。两个模型使用和 [Diffusion Policy](../so101-charger-diffusion/README.md) 相同的双相机视频缓存。已有 `rgb.npy` 时直接把 `$cache` 设成它所在的目录，跳过解码。

```powershell
$cache = 'runs/cache'
if (!(Test-Path "$cache/rgb.npy")) { & $py ../so101-charger-diffusion/scripts/prepare.py $cache }
& $py prepare_base.py $model
& $py prepare_base.py $model --check
```

[视频解码](../so101-charger-diffusion/scripts/prepare.py)会把两路画面按轨迹帧编号对齐，生成约 8.23 GB 的 `uint8` 缓存。`[2, 27919, 192, 256, 3]` 分别是相机数、帧数、高、宽和 RGB 通道数。若读不到视频，请检查 Git LFS 拉取结果。

[基础模型准备脚本](prepare_base.py)固定仓库版本并校验 SHA-256。SmolVLA 的策略权重约 0.91 GB，π0.5 约 14.47 GB。脚本会一并准备对应的配置和分词器。`--check` 只检查已有文件。已从其他机器复制文件时，可以用 `--base` 指定另一份 `base/`，后面的训练和回放命令也要传相同路径。校验失败时先核对版本，脚本会保留原文件。

## 3. 微调动作专家

```powershell
$run = "runs/$model-01"
& $py -u train.py $model --cache $cache --out $run --steps 1500 --batch 16 --eval-every 500 --seed 42
```

[train.py](train.py)从预训练权重开始，冻结视觉语言主干，更新动作专家及相关投影层。第 0 步测微调前的基线，随后每 500 步验证一次。只保留微调后前 8 步归一化 MAE 最小的参数。每次启动请选择新目录，已有目录会触发 `FileExistsError`。若只想检查环境，可以指定 `--out runs/test-smolvla --steps 6 --batch 2 --eval-every 6 --cpu-cache`，此时仍会运行完整验证。

| 文件 | 用途 |
| --- | --- |
| `best.safetensors` | 本次允许更新的参数，需要叠加到同版本基础模型 |
| `normalization.json` | 仅用训练轨迹计算的均值、标准差、1% 和 99% 分位数 |
| `summary.json` | 基础模型校验值、超参数、各次验证结果、最佳步数和完成标记 |

三个文件要配套保留。上面 1,500 步的命令只保留最佳权重。若要每次验证后都留一份权重和优化器状态，训练前加 `--save-checkpoints`。恢复训练和指定步数回放见[长训练说明](long-run.md)。显存紧张时可加 `--cpu-cache`，再尝试较小的 `--batch`。这会改变吞吐量和每次更新使用的样本数。

## 4. 回放同一帧，追踪动作

```powershell
& $py infer.py --run $run --cache $cache --episode 14 --frame 350 --seed 42 --trace `
  --compare-text 'Pick up the white charger and place it on the red mat' `
  --output "$run/replay.json"
```

[infer.py](infer.py)用 `summary.json` 选择模型，然后加载本地专家参数。轨迹和帧都从 0 开始编号。若只看单帧回放，可尝试 `--device cpu`。重跑时请更换输出文件名，或省略 `--output` 只看终端。

- `actions` 保存 50 行预测，每行 6 个目标。第 1 行对应第 350 帧，第 8 行对应第 357 帧。`demo_first_8` 是计算完成后拿来对照的示范，轨迹末尾只保留有效行。
- `--trace` 记录 `flow.gripper`。第一个数字是初始噪声换算到夹爪刻度的值，随后是模型对同一格的 10 轮更新。最后一个数等于 `actions[0][5]`。中间数值只用于理解算法。
- `--compare-text` 固定图像、关节位置和初始随机数，改用另一条指令再算一遍。`alternate.normalized_change_8` 衡量两份预测相差多少。这批数据只录了蓝垫示范，无法由这个差值判断放到红垫是否正确。

## 5. 加载最佳参数后重算完整验证集

```powershell
& $py infer.py --run $run --cache $cache --validate --output "$run/validation.json"
```

看 `validation.normalized_action_mae_8`，与 `summary.json` 中 `best_step` 对应的分数比较。单个窗口的误差在最外层 `normalized_action_mae_8`。完整验证按原始批量和种子生成整批初始噪声，单帧回放使用独立的噪声。两者不必相同。GPU、算子和精度不同也可能带来细微数值差异。

Linux 下完成第 2 至 5 节的示例命令如下。只做回放时保留最后一行即可，`run` 要指向已有的训练目录。

```bash
run="runs/$model-01"
test -f runs/cache/rgb.npy || "$py" ../so101-charger-diffusion/scripts/prepare.py runs/cache
"$py" prepare_base.py "$model"
"$py" -u train.py "$model" --out "$run"
"$py" infer.py --run "$run" --episode 14 --frame 350 --trace --validate --output "$run/replay.json"
```

## 6. 导出合并后的完整权重

训练目录里的 `best.safetensors` 只保存更新过的参数。[merge.py](merge.py) 读取经校验的基模与最佳检查点，在新目录中写入一份完整的 `model.safetensors`。原模型和训练目录保持不变。每个模型使用自己的 Python 环境，以下示例沿用[长训练实验](long-run.md)的目录名。

```powershell
# π0.5 的动作专家，第 5,000 步
& .\.venv-pi05\Scripts\python.exe merge.py --run runs/pi05-expert5k-01 --out merged/pi05

# SmolVLA 的 Rank 16 LoRA，第 4,500 步
& .\.venv-smolvla\Scripts\python.exe merge.py --run runs/smolvla-lora5k-01 --out merged/smolvla
```

基模不在 `base/` 时给合并命令加 `--base <目录>`。脚本默认从 CPU 合并。π0.5 用训练后的 208 个张量替换同名参数，保留原档案的嵌入权重共享关系。SmolVLA 在 37 处用 FP32 计算 `W + (alpha / rank) × B @ A`，再转回每层原有的数据类型。这里 `alpha / rank = 32 / 16 = 2`。合并改变计算顺序，使用 BF16 推理时可能产生小幅舍入差异。

**迁移时复制整个 `merged/pi05/` 或 `merged/smolvla/` 目录。** 权重、双相机配置 `config.json`、归一化参数 `normalization.json`、校验清单 `merged.json` 和相应的分词器目录应放在一起。两个模型的完整权重分别约 14.47 GB 和 907 MB。推理时无需原基模目录或单独的 LoRA 文件。

以下命令用[本项目的推理脚本](infer.py)离线回放第 14 条轨迹的第 350 帧。回放需要数据和视频缓存，使用 `--merged` 时不能再用 `--run` 或 `--step`。

```powershell
& .\.venv-pi05\Scripts\python.exe infer.py --merged merged/pi05 --cache $cache --trace --validate
& .\.venv-smolvla\Scripts\python.exe infer.py --merged merged/smolvla --cache $cache --trace --validate
```

在其他 Python 脚本里只加载模型，可以直接使用 [common.py](common.py) 的 `load_merged`。该函数校验文件，返回推理模式的策略、归一化参数和清单。推理仍需按原训练流程处理双相机图像、关节状态和任务文本，并把输出换回原动作单位。

```python
from pathlib import Path
from common import load_merged

policy, stats, meta = load_merged(Path("merged/smolvla"), device="cuda")
print(meta["model"], meta["best_step"], meta["task"])
```

### 合并后复测

在同一台 RTX 3090 上先后加载两种形式的权重，用 10 条验证轨迹的 1,155 个起点、55,074 个有效分量计算前 8 步归一化 MAE。下表两列都来自本机，和此前 A800 上的训练记录分开比较。

| 模型 | 原基模加微调参数 | 合并后 |
| --- | ---: | ---: |
| π0.5 动作专家 | 0.078575 | 0.078575 |
| SmolVLA Rank 16 | 0.080256 | 0.080315 |

π0.5 的 6 个关节误差均与合并前一致。SmolVLA 合并前后相对变化约为 +0.074%。这两份模型都能单独加载，单帧回放的动作形状为 `[1, 50, 6]`。
