# VLA 学习记录

这里记录我做过的机器人学习实验、跑出来的结果，以及每次弄懂的问题。从 SO‑101 的模仿学习开始，后续继续记录其他模型和任务。

[从 15 个入门问题开始](FAQ.md) · [Diffusion Policy 训练与推理指南](experiments/so101-charger-diffusion/README.md)

## 学习路线

[从 ACT 到 π0.7，跟着 SO‑101 学 VLA](ROADMAP.md) · 四个阶段的路线图、动手练习和论文入口

从「第 17 步的夹爪位置怎么算出来」开始，逐步研究「换一句指令，机械臂会把充电头放到另一块垫子上吗」。ACT 和 Diffusion Policy 已用同一批示范完成离线验证，可以从两种生成动作的方法看起。

## 实验索引

| 实验 | 模型 | 进展 |
| --- | --- | --- |
| [SO‑101 抓放充电头](experiments/so101-charger-act/README.md) | ACT | 数据和代码已公开，完成离线验证，待测真机成功率 |
| [SO‑101 抓放充电头](experiments/so101-charger-diffusion/README.md) | Diffusion Policy | [夹爪去噪入门](experiments/so101-charger-diffusion/learning-notes.md) · [和 ACT 的结构对比](experiments/so101-charger-diffusion/model-details.md) · [50,000 步验证结果](experiments/so101-charger-diffusion/results.md) |

Diffusion Policy 实验公开了[训练代码](experiments/so101-charger-diffusion/scripts/long_run.py)、[离线推理代码](experiments/so101-charger-diffusion/scripts/infer.py)、配置和验证记录。权重保存在本地。可以用仓库里的双相机示范从头训练，也可以给推理脚本指定已有的权重目录。

## 如何补充记录

每个实验在 `experiments/` 下有一个独立目录。一次实验可以有多组设置和多轮训练，结果集中写在该实验目录里。

| 文件 | 记录内容 |
| --- | --- |
| `README.md` | 任务、硬件、模型、数据划分和主要配置 |
| `learning-notes.md` | 每次学习时的问题、理解过程和具体例子 |
| `results.md` | 评估口径、对照结果、检查点选择和待验证问题 |

新开实验时，先写任务和想验证的问题。有了新一轮结果，就在原目录补一行记录。学懂一个概念，也可以只更新学习笔记。
