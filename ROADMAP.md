# 从 ACT 到 π0.7，跟着 SO‑101 学 VLA

[返回实验索引](README.md#实验索引) · [ACT 学习笔记](experiments/so101-charger-act/learning-notes.md) · [复现实验](experiments/so101-charger-act/usage.md)

**如果相机画面完全一样，只把指令里的“蓝垫”换成“红垫”，机械臂会放到哪里？**

我从一个更简单的任务开始，用 SO‑101 把白色充电头从木板上拿起来，放到蓝垫上。先弄懂机械臂如何模仿示范，再研究它怎样根据指令选择目标、从失败中学习，最后尝试组合已经学过的技能。

```mermaid
flowchart TD
    A["一 · 模仿学习<br/>ACT → Diffusion Policy<br/>两张照片怎样变成一段动作？"]
    B["二 · 视觉、语言与动作<br/>SmolVLA → π0 → π0.5<br/>换指令、换环境，动作会怎么变？"]
    C["三 · 强化学习<br/>π0.6 → RECAP → π*0.6<br/>夹住后又滑落，这次经历能教会模型什么？"]
    D["四 · 组合泛化<br/>π0.7<br/>学过的技能能组合成新任务吗？"]
    A --> B --> C --> D
```

**当前进度**　ACT、Diffusion Policy、SmolVLA 和 π0.5 已完成同一窗口的[离线对比](experiments/so101-charger-vla/results.md)，真机成功率待测。[学习问答](FAQ.md)汇总了前两次实验遇到的问题。

## 第一阶段　模仿学习

### ACT 如何填出一张动作表？

把一次预测的 `[1, 50, 6]` 想成一张表。`1` 表示这次处理一份观测，`50` 行对应从当前时刻开始的 50 个控制步，`6` 列分别是 5 个关节和 1 个夹爪的位置目标。第 17 行第 6 列，就是第 17 步的夹爪目标。

从这一格往回追，可以看到 Transformer 如何用注意力汇总两路图像和机械臂状态。训练时，条件变分自编码器（CVAE）还会从示范动作提取信息。推理时没有未来示范，这份配置把潜变量设为全零。

- [x] 跟着[完整流程图和实测数值](experiments/so101-charger-act/learning-notes.md)追踪第 17 步，理解 542 个输入位置如何共同影响一个夹爪目标。
- [x] 用 40 条示范训练、10 条验证，比较动作块长度、学习率和训练步数。[实验结果](experiments/so101-charger-act/results.md)记录了第 35,000 次参数更新时的检查点，前 30 步归一化动作平均绝对误差（MAE）约为 `0.1355`。
- [ ] 用真机记录自主抓放成功次数和总次数，并标出失败发生在接近、夹紧、抬起、移动还是放下。

延伸阅读　[ACT 原论文](https://arxiv.org/abs/2304.13705) · [用一帧数据重算夹爪目标](experiments/so101-charger-act/scripts/trace_act_step.py)

### Diffusion Policy 为什么从随机数开始？

ACT 一次并行预测动作表。Diffusion Policy 的训练练习是给示范动作加上已知噪声，让模型根据观测和带噪动作估计噪声。推理时从一张随机表开始，反复去噪，逐渐得到动作序列。

下面用 LeRobot 0.4.3 的默认设置，把当前时刻记作 `t`。

| 环节 | 数字 | 放到充电头实验里怎么读 |
| --- | --- | --- |
| 看过去和现在 | `n_obs_steps = 2` | 看 `t−1` 和 `t` 两个时刻，每个时刻都有两路图像和 6 维状态 |
| 生成整段动作 | `horizon = 16` | `[1, 16, 6]` 的 16 行对应 `t−1` 到 `t+14` |
| 选出执行部分 | `n_action_steps = 8` | 第 1 行对应上一时刻，从第 2 行取到第 9 行，得到 `[1, 8, 6]`，对应 `t` 到 `t+7` |

**已经做过的练习**

- [x] 把正面和腕部的画面处理到 256 × 192，保留完整视野。见[数据准备和训练代码](experiments/so101-charger-diffusion/README.md)。
- [x] 用第 14 号验证轨迹第 350 帧，跟踪初始噪声、去噪中途和最终输出时的夹爪目标。[入门例子](experiments/so101-charger-diffusion/learning-notes.md) · [回放数值和模型结构](experiments/so101-charger-diffusion/model-details.md)
- [x] 正式训练 50,000 步，统一比较两个模型前 8 个动作。见[验证记录](experiments/so101-charger-diffusion/results.md)、[选中检查点的配置](experiments/so101-charger-diffusion/checkpoints/050000/config.json)和[本地推理方法](experiments/so101-charger-diffusion/README.md)。
- [ ] 统计合拢、抬升和放下各阶段的误差，检查整体平均值容易掩盖的失败片段。

延伸阅读　[Diffusion Policy 项目与演示](https://diffusion-policy.cs.columbia.edu/) · [默认配置](https://github.com/huggingface/lerobot/blob/v0.4.3/src/lerobot/policies/diffusion/configuration_diffusion.py) · [动作切片代码](https://github.com/huggingface/lerobot/blob/v0.4.3/src/lerobot/policies/diffusion/modeling_diffusion.py#L294-L301)

## 第二阶段　视觉、语言与动作

VLA 的三个字母分别代表视觉（Vision）、语言（Language）和动作（Action）。在这里，视觉告诉模型两块垫子在哪里，语言告诉它要选哪一块，动作决定机械臂怎么移动。

### SmolVLA 怎样把指令送进模型？

先看分词器怎样把一句话变成一串编号，再追踪视觉语言模型如何处理图片和文字。负责产生动作的网络叫动作专家（Action Expert）。它会把视觉和语言信息用到整张动作表的生成过程中。

现有 50 条示范共用一条英文任务描述，意思是“把白色充电头放到蓝垫上”。ACT 推理时只读取图像和机械臂状态。用这批数据微调 SmolVLA 可以练习单任务抓放，但模型即使忽略文字、每次都选蓝垫，也可能成功。怎样检验它有没有利用指令？

- [x] 用 [SmolVLA 微调和回放](experiments/so101-charger-smolvla/README.md)固定一份观测和初始噪声，只把指令里的“蓝垫”改成“红垫”，比较输入编号和预测动作。动作变化的方向是否正确还有待验证。
- [ ] 让两块垫子同时入镜，分别采集放蓝垫和放红垫的示范，再交换两块垫子的左右位置。按指令和布局分别记录放对次数与总次数，检查模型是否只学会了往固定一侧放。

延伸阅读　[SmolVLA 论文](https://arxiv.org/abs/2506.01844) · [LeRobot 微调指南](https://huggingface.co/docs/lerobot/smolvla)

### π0 的 10 轮计算和 50 步动作有什么关系？

π0 用流匹配（Flow Matching）训练动作专家，让它学会怎样把随机数逐步调整为合理动作。以 LeRobot 0.4.3 的 π0 默认配置适配这台 6 维机械臂为例，模型会这样处理一份观测。

```text
随机动作表 [1, 50, 32]     32 是为不同机器人预留的动作宽度
          ↓
内部更新 10 轮             每轮修改整张表，形状保持不变
          ↓
取每行前 6 列 [1, 50, 6]   SO‑101 用到 5 个关节和 1 个夹爪
          ↓
每个控制周期取一行 [1, 6]   按时间顺序执行
```

- [ ] 跟踪同一格动作在 10 轮中的变化。对照 Diffusion Policy 默认训练目标中的噪声和 π0 流匹配训练目标中的速度，解释两个模型各自学着预测什么。

延伸阅读　[π0 论文](https://arxiv.org/abs/2410.24164) · [π0 配置](https://github.com/huggingface/lerobot/blob/v0.4.3/src/lerobot/policies/pi0/configuration_pi0.py) · [动作生成代码](https://github.com/huggingface/lerobot/blob/v0.4.3/src/lerobot/policies/pi0/modeling_pi0.py)

### π0.5 换一张桌子还能完成任务吗？

读论文时关注两个问题。不同机器人的操作数据如何与图文数据一起用于训练？“整理桌面”这样的目标如何细分为“拿起充电头”等子任务，再落到关节动作上？

- [x] 用[同一批充电头示范微调 π0.5](experiments/so101-charger-pi05/README.md)，看懂关节状态的离散化和动作专家的输出。
- [ ] 先保持指令、充电头和相机不变，单独更换桌面背景。分别汇报原环境和未参与训练的新环境中的成功率。再单独改变相机角度，定位哪种变化影响最大。

延伸阅读　[π0.5 论文](https://arxiv.org/abs/2504.16054) · [Physical Intelligence 的 openpi 代码](https://github.com/Physical-Intelligence/openpi)

## 第三阶段　从操作经验中学习

### RECAP 怎样让 π0.6 从失败和纠正中学习？

π0.6 是基础模型，RECAP 是强化学习方法，π\*0.6 是训练出的策略。先看[技术地图第 09 分支：RECAP 训练流程](VLA-MAP.md#recap)。同一条最终成功的录像里，提前松爪和重新抓稳可能得到不同的评价。

- [ ] 用“夹住后滑落”举例，画出滑落前后的时间线，标出模型动作、人工接管时刻和最终结果。把自主成功、人工帮助后成功、失败分开统计，解释哪些数据能用于后续训练。

延伸阅读　[研究团队图解](https://www.pi.website/blog/pistar06) · [π\*0.6 与 RECAP 论文](https://arxiv.org/abs/2511.14759)

## 第四阶段　组合已经学过的技能

### π0.7 能完成没练过的组合吗？

π0.7 研究如何通过文字、子目标图片等信息引导操作。可以用一个留出组合的实验来理解“组合泛化”。

| 物体 | 放到蓝垫 | 放到红垫 |
| --- | --- | --- |
| 白色充电头 | 训练 | 训练 |
| 黑色充电头 | 训练 | **仅测试** |

- [ ] 在本地微调时留出“黑色充电头放到红垫”整组示范，单独记录这组和已训练组合的成功率。进一步比较只给文字和额外给目标图片的效果。这里的“没练过”只限于这次微调，预训练时见过哪些组合还需单独核实。

延伸阅读　[π0.7 论文](https://arxiv.org/abs/2604.15483)

## 怎样比较不同模型？

下面是充电头对照实验使用的记录方法。新增任务和新环境的结果会分开记录。

| 要比较什么 | 记录方法 |
| --- | --- |
| 数据划分 | 沿用[原实验的轨迹编号](experiments/so101-charger-act/metrics/experiment.json)，40 条训练、10 条验证。同一条轨迹的帧始终放在同一组 |
| 动作误差 | 在各模型都能使用的起始帧上，比较 `t` 到 `t+7` 的 6 列动作。统一动作单位和归一化尺度，排除轨迹末尾的填充，报告有效分量总数和 MAE |
| 训练和推理成本 | 写清显卡、图像尺寸、训练步数、训练耗时和峰值显存。推理时固定一份输入，预热后记录生成一块动作的延迟，列出每块可执行步数 |
| 真机表现 | 用相同的起始布局和成功标准，记录自主成功次数、总次数、人工接管次数和失败阶段 |

[现有 ACT 评估代码](experiments/so101-charger-act/scripts/train_act_holdout.py)固定使用前 30 步。保留原来的 `0.1355` 作为 ACT 历史记录，跨模型比较时另算各模型的 8 步结果。离线误差衡量动作和示范相差多少，抓放成功率需要真机试验。

每个新实验在 `experiments/` 下单独建目录，按[仓库首页的记录方式](README.md#如何补充记录)保存配置、学习笔记和结果。完成一项练习后，在这里勾选并链接相应记录。
