# VLA 学习记录

这里记录我做过的机器人学习实验、跑出来的结果，以及每次弄懂的问题。从 SO‑101 的模仿学习开始，后续继续记录其他模型和任务。

[从 15 个入门问题开始](FAQ.md) · [Diffusion Policy 训练与推理指南](experiments/so101-charger-diffusion/README.md)

## 学习路线

[具身智能与 VLA 技术地图](VLA-MAP.md) · 12 个研究方向，按问题选论文，从双相机抓取读到世界模型、[RECAP 强化学习](VLA-MAP.md#recap) 和 π1

[从 ACT 到 π0.7，跟着 SO‑101 学 VLA](ROADMAP.md) · 四个阶段的路线图、动手练习和论文入口

从「第 17 步的夹爪位置怎么算出来」开始，逐步研究「换一句指令，机械臂会把充电头放到另一块垫子上吗」。用同一批示范，先训练 ACT 和 Diffusion Policy，再微调 SmolVLA 和 π0.5。[对照表](experiments/so101-charger-vla/results.md)统一比较四种模型前 8 步的动作误差。

## 实验索引

| 实验 | 模型 | 进展 |
| --- | --- | --- |
| [SO‑101 抓放充电头](experiments/so101-charger-act/README.md) | ACT | 数据和代码已公开，完成离线验证，待测真机成功率 |
| [SO‑101 抓放充电头](experiments/so101-charger-diffusion/README.md) | Diffusion Policy | [夹爪去噪入门](experiments/so101-charger-diffusion/learning-notes.md) · [和 ACT 的结构对比](experiments/so101-charger-diffusion/model-details.md) · [50,000 步验证结果](experiments/so101-charger-diffusion/results.md) |
| [SO‑101 抓放充电头](experiments/so101-charger-smolvla/README.md) | SmolVLA | 追踪第一行的夹爪目标，固定相机和噪声，把指令里的蓝垫换成红垫 |
| [SO‑101 抓放充电头](experiments/so101-charger-pi05/README.md) | π0.5 | [从夹爪学 Flow Matching](experiments/so101-charger-pi05/learning-notes.md) · 看懂 6 个关节位置如何进入文本，比较微调前后的动作预测 |
| [1,500 步够用吗？](experiments/so101-charger-vla/long-run.md) | SmolVLA、π0.5 | 从基模分别做动作专家微调和 LoRA，比较 5,000 步验证曲线、最佳检查点及训练成本 |
| [LoRA 的 Rank 越大越好吗？](experiments/so101-charger-vla/pi05-rank.md) | π0.5 | 对比 Rank 16、32 和 64 的验证误差、参数量及训练成本，附复现命令 |

SmolVLA 和 π0.5 使用[共用的训练和推理指南](experiments/so101-charger-vla/README.md)，各有独立的依赖文件和实验记录。后续实验只提交代码和配套说明，基础模型、微调权重与运行目录留在本地。

Diffusion Policy 实验公开了[训练代码](experiments/so101-charger-diffusion/scripts/long_run.py)、[离线推理代码](experiments/so101-charger-diffusion/scripts/infer.py)、配置和验证记录。权重保存在本地。可以用仓库里的双相机示范从头训练，也可以给推理脚本指定已有的权重目录。

## 如何补充记录

每个实验在 `experiments/` 下有一个独立目录。一次实验可以有多组设置和多轮训练，结果集中写在该实验目录里。

| 文件 | 记录内容 |
| --- | --- |
| `README.md` | 任务、硬件、模型、数据划分和主要配置 |
| `learning-notes.md` | 每次学习时的问题、理解过程和具体例子 |
| `results.md` | 评估口径、对照结果、检查点选择和待验证问题 |

新开实验时，先写任务和想验证的问题。有了新一轮结果，就在原目录补一行记录。学懂一个概念，也可以只更新学习笔记。
