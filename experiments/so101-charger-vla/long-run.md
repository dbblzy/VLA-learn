# SO‑101 充电头实验 · 1,500 步够用吗？

[环境与数据准备](README.md) · [首轮实验](results.md) · [训练代码](train.py) · [回放代码](infer.py)

## 怎样判断多训几步有没有用

首轮用 40 条示范训练，10 条独立轨迹验证。SmolVLA 在第 1,000、1,500 步的验证误差分别为 0.105969 和 0.099287，π0.5 分别为 0.091228 和 0.087414。两条曲线都还在下降。为了看清后续变化，这轮从各自的预训练基模重新开始，每组训练 5,000 步，每 500 步验证并保存一次。

每步取 16 个起点。训练集共有 22,168 个可选起点，1,500 步约覆盖 1.08 轮，5,000 步约覆盖 3.61 轮。相邻起点的 50 行动作会重叠，80,000 次取样中包含反复使用的画面。

新计划的学习率预热期从 50 步变成 166 步，余弦衰减也延长到了第 5,000 步。要看增加训练步数带来的变化，应在**同一轮训练**内比较第 1,500 步、后续各步和最佳步。首轮单独训练 1,500 步的成绩可作参考。

## 两种微调方式分别改了什么

四组都冻结图文主干，使用相同的双摄像头、关节状态、指令、动作块和流匹配损失。动作专家组更新整个动作专家以及相关投影层。LoRA 组冻结原有参数，只学习添加到部分线性层的两张小矩阵。

| 基模 | 微调方式 | 可训练参数 | 峰值学习率 |
| --- | --- | ---: | ---: |
| SmolVLA | 动作专家 | 99,880,992 | 0.0001 |
| SmolVLA | LoRA | 742,656 | 0.0002 |
| π0.5 | 动作专家 | 430,098,464 | 0.000025 |
| π0.5 | LoRA | 1,352,704 | 0.0002 |

以 SmolVLA 的一个查询投影为例，原权重 `W` 的形状是 `[960, 720]`。原来每个位置的 720 个特征被转换成 960 个特征。LoRA 额外学习 `A[16, 720]`、`B[960, 16]`，先将 720 个特征映射成 16 个，再变成 960 个，乘以 `alpha / rank = 32 / 16 = 2` 后加到原层输出上。这里的 16 是低秩矩阵的内部宽度，和每批样本数量恰巧相同。这个投影只需要训练 26,880 个新参数。`B` 初始全为零，因此第 0 步仍输出基模的结果。

[lora.py](lora.py) 给动作专家各层注意力的 Q、V 投影，以及动作输入、动作输出和时间投影加 LoRA。SmolVLA 还包括独立的状态投影。完整列表写入 `summary.json` 的 `lora.targets`。这次的适配器使用项目自己的参数名，配套回放脚本会自动装配。可运行 `python -m unittest -v test_lora` 检查初始化、梯度、目标层与重新加载。

## 从基模复现实验

按[共用指南第 1、2 节](README.md)准备好环境、基模与图像缓存。在共用代码目录运行以下 PowerShell 命令。`$model` 依次取 `smolvla`、`pi05`，使用各自的 Python 环境。每次训练使用一个新目录。

```powershell
$model = 'smolvla'
$py = ".\.venv-$model\Scripts\python.exe"
$options = @('--steps', '5000', '--batch', '16', '--eval-every', '500', '--seed', '42', '--save-checkpoints')
$expert = "runs/$model-expert5k-01"
$lora = "runs/$model-lora5k-01"
& $py -u train.py $model --out $expert @options
& $py -u train.py $model --out $lora @options --lora-rank 16 --lora-alpha 32 --lr 0.0002
```

以下为 Bash 示例，`py` 指向相应虚拟环境里的 Python。

```bash
model=smolvla
py=".venv-$model/bin/python"
options=(--steps 5000 --batch 16 --eval-every 500 --seed 42 --save-checkpoints)
"$py" -u train.py "$model" --out "runs/$model-expert5k-01" "${options[@]}"
"$py" -u train.py "$model" --out "runs/$model-lora5k-01" "${options[@]}" --lora-rank 16 --lora-alpha 32 --lr 0.0002
```

## 选权重、回放与恢复

`best.safetensors` 保存本轮微调后验证误差最低的版本。运行目录还包含 `normalization.json` 和 `summary.json`。每次验证后的 `checkpoints/step-000500.safetensors` 等文件可单独回放，同名的 `.pt` 包含 AdamW 状态和 CPU、CUDA 随机数状态。总计 10 对中间文件，π0.5 动作专家组需给权重和优化器预留约 55 GB 空间。只做最佳版本推理可直接使用运行目录最外层的三个文件和基模。

```powershell
# 使用第 1,500 步的权重回放一帧
& $py infer.py --run $lora --step 1500 --episode 14 --frame 350 --trace

# 重新加载最佳权重并检查完整验证集
& $py infer.py --run $lora --validate

# 仅当同一轮训练已中断，且至少保存过一对检查点时使用
& $py -u train.py $model --out $lora @options --lora-rank 16 --lora-alpha 32 --lr 0.0002 --resume
```

`--resume` 使用最后一个完成验证并写入 `summary.json` 的检查点。保留原来的模型、训练预算、批量、随机种子、数据、设备类型和学习率配置。恢复时会重新构建采样顺序，跳过已完成的批次，沿用原学习率进度。用 SmolVLA LoRA 第 500 步的副本做了恢复测试，第 501–550 步的平均损失与连续训练一致，都是 `0.1352471560`。原始的 1,500 步实验缺少优化器状态，仅能回放其最佳权重。

## 验证指标怎样读

沿用[首轮计分方式](results.md)，对相同 10 条验证轨迹取 1,155 个起点，比较生成动作的前 8 行。去掉越界行后共有 55,074 个有效动作分量。每个绝对误差除以相应关节在训练集上的动作标准差，再取平均。数值越小越接近示范。验证集同时用于选择检查点，仅跑了一个种子，两组峰值学习率也不同。结论限于这批数据和具体配置，真机抓取成功率要另外测量。
