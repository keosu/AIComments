---
title: 用单一参数统一 SFT 与 RLVR：Commitment Tuning 让推理模型无需标注链路即可冷启动
date: '2026-12-08'
summary: >-
  Google Research 提出 J_Q 损失族，用 commitment 参数 q 在 SFT 与 RLVR 之间插值；q 控制按样本的梯度放大因子
  p(success)^(-q)，高 q 能以对数级逃离冷启动但易记噪声，低 q 稳健但难启动。单阶段算法 GARL 在 q≈0.75 时同时实现冷启动逃逸与
  20% 标签噪声鲁棒，且无需任何推理链标注即超越带提示词的 GRPO。
tags:
  - 推理模型
  - 强化学习
  - 监督微调
  - 损失函数设计
  - 冷启动问题
generated: true
model: 'nvidia/nemotron-3-ultra-550b-a55b:free'
sources:
  - 'n': 1
    title: 'Commitment tuning: Training reasoning models without annotated rationales'
    url: >-
      https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/
---

## 问题

推理模型后训练的标准范式是两阶段：先在标注好的推理链（rationale）上做监督微调（SFT）教会逐步推理格式，再用可验证奖励的强化学习（RLVR）提升准确率。这个流程虽有效，却留下三个根本问题 <sup>[[1]](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)</sup>：

1. 为什么 RLVR 没有 SFT 预热就会停滞？
2. SFT 贡献了 RL 做不到的什么？
3. 为什么必须先 SFT 后 RL，反过来不行？

更现实的约束是：干净的推理链往往不存在。机器人规划路径、Agent 点击序列、化学反应键变等非自然语言推理轨迹难以标注；即便有文本推理链，标注成本也高。若无推理链可拟合，SFT 无从下手；若模型初始成功率极低，纯 RLVR 也动弹不得。噪声标签下 SFT 会拟合噪声。随着后训练向机器人、跨模态控制、科学发现拓展，这些问题只会放大。

## 核心思路

论文给出一个统一答案：引入单一标量 **commitment 参数 q ∈ **，构造损失族 J_Q，将 SFT 与 RLVR 作为同一连续谱的两个端点 <sup>[[1]](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)</sup>：

- **q = 0**：退化为 RLVR（REINFORCE），目标是最大化精确匹配监督下的成功概率，即可验证奖励上的强化学习。
- **q = 1**：目标是正确答案的**对数边际似然**，将推理链视为隐变量积分掉。标注推理链的 SFT 实际上是在最大化该目标的一个下界（把隐变量固定为标注而非自由求和）。

中间的 q 值给出**按样本的梯度放大因子**：成功概率的 −q 次幂。这意味着模型当前认为不可能的目标答案，其梯度会被成比例放大。全局学习率做不到这一点，因为它同步移动所有样本的步长，而此因子是逐样本的。

**Commitment 是训练时的推理温度对应物**：采样时 temperature 控制模型对自己分布的锐度；训练时 commitment 控制每次更新被模型尚未产生的监督信号（甚至与当前预测矛盾的信号）拉扯的强度。高 q 拉扯强、冷启动逃逸快、但也照单全收地记忆噪声；低 q 拉扯弱、抗噪、但冷启动时几乎不动。

由此推导出单阶段算法 **GARL（Gradient-Amplified RL）**：从模型采样推理链，在其上施加上述逐样本放大因子的 RL 梯度。无需任何标注推理链、任务提示词或奖励重塑，仅用输入-输出对即可训练推理模型。

## 方法细节

### J_Q 损失族的构造

论文基于 **Tsallis q-对数** 定义损失族。对于单个训练样本 (x, y*)，模型策略 π_θ(y|x) 在回答空间上定义分布。令成功概率 p_θ = π_θ(y*|x)。J_Q 损失为：

$$ \mathcal{L}_q(\theta) = -\frac{1}{q} \left( p_\theta^q - 1 \right) \quad (0 < q \le 1) $$

当 q → 0 时，利用 $\lim_{q\to 0} \frac{p^q-1}{q} = \log p$，恢复对数似然 $-\log p_\theta$（即 RLVR 的 REINFORCE 目标，忽略基线）。当 q = 1 时，损失为 $1 - p_\theta$，其梯度方向与最大化边际似然 $\log \sum_z \pi_\theta(y*,z|x)$ 一致（z 为隐推理链）<sup>[[1]](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)</sup>。

**关键性质**：全谱系共享**相同的梯度方向**，仅差一个逐样本缩放因子。对比 q=0 (RLVR) 的梯度 $\nabla_\theta \log p_\theta$，q>0 的梯度为：

$$ \nabla_\theta \mathcal{L}_q = - p_\theta^{-q} \nabla_\theta \log p_\theta = p_\theta^{-q} \cdot (\text{RLVR gradient}) $$

即 **放大因子 = $p_\theta^{-q}$**。成功概率越低、q 越大，放大越剧烈。在自适应优化器（如 Adam）下，该加权在对数-对数坐标下呈斜率 −q 的直线，优化器的逐参数缩放不改变相对权重 <sup>[[1]](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)</sup>。

### GARL 算法

GARL 在单阶段完成后训练：

1. 对每个问题 x，从当前策略采样 K 条推理链 z_k ∼ π_θ(·|x)，得到回答 y_k。
2. 用可验证奖励（如精确匹配）判定哪些 (z_k, y_k) 导向正确答案 y*。
3. 对每个成功轨迹，计算其在当前策略下的概率 π_θ(z_k, y*|x)，作为该样本的成功概率估计 p_θ。
4. 对成功轨迹施加梯度更新：$\Delta \theta \propto p_\theta^{-q} \nabla_\theta \log \pi_\theta(z_k, y*|x)$。
5. 失败轨迹不更新（或视为 p_θ=0，梯度为零）。

**特例**：
- q = 1：等价于在模型自采样的推理链上做 SFT，每条轨迹权重 ∝ 其通向正确答案的概率。
- q = 0：退化为 VeriFree / 标准 RLVR（REINFORCE）<sup>[[1]](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)</sup>。

论文未详述基线函数、方差缩减、K 的具体取值、采样温度、以及是否对失败轨迹做任何惩罚性更新。

### 理论预测：逃逸时间与噪声鲁棒的不对称性

设初始成功概率为 p_0 ≪ 1。在固定训练预算下：

- **高 q（接近 1）**：逃逸时间随 p_0 对数增长，$\mathcal{O}(\log 1/p_0)$。冷启动极易逃离。
- **低 q（接近 0）**：逃逸时间至少随 $1/p_0$ 增长。冷启动时模型几乎不动。

这解释了标准流程：SFT（高 q 端）先把模型从冷启动拉起来；RLVR（低 q 端）再利用其抗噪性精调。反过来则先卡在冷启动，再暴露于噪声记忆 <sup>[[1]](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)</sup>。

**噪声鲁棒性镜像预测**：低 q 的有界损失拒绝追逐低概率目标，因此对错误标签（对模型也是低概率目标）天然免疫；高 q 照单全收。理论预测鲁棒性排序与逃逸速度**相反**。

## 证据与结果

### 冷启动相变：q 的临界阈值

实验在**无任务提示词、无推理链标注**的冷启动设定下，对比 GARL 与无提示词 GRPO。三模型三基准（FinQA、HotPotQA、MuSiQue）均显示**尖锐相变** <sup>[[1]](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)</sup>：

| 模型 | 逃逸阈值 q | 说明 |
|------|-----------|------|
| Qwen 3 0.6B | q ≥ 0.75 | q ≤ 0.5 全部零准确率 |
| Qwen 3 8B | q ≥ 0.85 | 更大模型需更高 q |
| Gemma 4 E4B | FinQA/HotPotQA: q ≥ 0.5；MuSiQue: q ≥ 0.75 | 任务难度影响阈值 |

无提示词 GRPO（q=0）在所有设置上均为零准确率。Qwen 3 0.6B 冷启动初始成功概率 ≤ 10⁻⁸；在 10⁻⁹ 量级，q=0.75 放大梯度 ~560 万倍，q=1 放大 10 亿倍 <sup>[[1]](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)</sup>。

### 噪声鲁棒性实验

FinQA 训练集 20% 答案替换为其他问题的答案（标签噪声）。Qwen 3 0.6B 冷启动对比 q=1 与 q=0.75 <sup>[[1]](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)</sup>：

| 指标 | q=1 (clean→noisy) | 相对下降 | q=0.75 (clean→noisy) | 相对下降 |
|------|-------------------|----------|----------------------|----------|
| pass@1 | 21.9 → 15.6 | **29%** | - | **≤3%** |
| pass@16 | - | 12% | - | ≤3% |
| majority@16 | - | 19% | - | ≤3% |

q=1 显著退化；q=0.75 几乎无损。这与理论预测的“鲁棒性与逃逸速度相反”完全吻合，且将 commitment 轴两端括定：q=1 逃逸快但记噪声，q≤0.5 根本逃不逸，q=0.75 兼得。

### 与带提示词、奖励重塑的 GRPO 对比

GARL 在验证集选 q，测试集上用 majority@16 与 pass@16 评估。即使 GRPO 直接在评测奖励上训练、且拥有任务提示词与奖励重塑，GARL 仍全面领先 <sup>[[1]](https://research.google/blog/commitment-tuning-training-reasoning-models-without-annotated-rationales/)</sup>：

- Qwen 3 0.6B：majority@16 领先 +1.5~+2.0，pass@16 领先 +3.6~+4.0
- Qwen 3 8B：majority@16 领先 +3.7~+6.9，pass@16 领先更大
- Gemma 4 E4B：majority@16 领先 +2.8~+29.7，pass@16 领先 +3.6~+43.6

论文未详述 GRPO 的具体提示词、奖励重塑形式、训练步数、学习率、K 值、以及 GARL 的验证集 q 选择细节。Qwen 3 0.6B 结果为最多三种子平均，其余为单次运行。

## 我们的看法

### 方法成立的核心前提

1. **可验证奖励的存在性**：J_Q 谱系的 q=0 端点是 RLVR，要求答案可自动验证（精确匹配、代码执行通过等）。若奖励仅来自偏好模型或人类反馈，q=0 端点不再是标准 RLVR，理论分析需重订。
2. **策略能采样到正确答案的非零概率**：GARL 依赖模型自采样出正确轨迹再放大。若初始策略在支持集上概率为真零（如格式约束导致合法推理链概率为 0），放大因子无意义。实验中“无提示词”仍能逃逸，暗示基础模型已具备隐式推理能力，仅被格式/分布掩盖。
3. **成功概率可估计**：放大因子需 p_θ。论文用采样频率估计，隐含假设采样数 K 足够大、或重要性采样修正。小模型、长链路下 p_θ 极小，估计方差极大，可能需方差缩减技巧（论文未详述）。

### 可能失效的场景

- **极长推理链 / 稀疏奖励**：若正确轨迹在采样分布中概率指数级小（如 10⁻²⁰），即便 q=1 放大 10²⁰ 倍，有限采样也捕捉不到正样本，梯度仍为零。此时需课程学习、中间奖励、或 MCTS 引导采样。
- **奖励模型噪声而非标签噪声**：实验只测了 20% 答案替换的标签噪声。若奖励函数本身有系统性偏差（如格式奖励 hack），低 q 的有界损失未必能过滤，因为“错误奖励高”对模型可能是高概率目标。
- **多模态 / 具身推理**：论文称面向机器人路径点、App 点击序列等非自然语言推理链。这些域的动作空间离散且组合爆炸，成功概率可能比文本推理更低，q 阈值会右移；且“推理链”不再是语言，SFT 下界解释失效，J_Q 的边际似然动机需重新验证。
- **分布外泛化**：实验均为 in-distribution 测试集。Commitment 放大的是训练分布上模型不擅长的样本，若测试分布偏移，高 q 可能过拟合训练分布的“难例模式”，反而损害 OOD 性能。

### 与已有工作的关系

| 工作 | 关系 | 差异 |
|------|------|------|
| **RLVR / GRPO / PPO** | q=0 端点 | GARL 在 q>0 时引入逐样本自适应放大，解决冷启动 |
| **SFT / 蒸馏 / Rejection Sampling Fine-Tuning** | q=1 端点的下界优化 | GARL q=1 时在模型自采样轨迹上加权 SFT，无需外部标注链 |
| **Self-Taught Reasoner (STaR)** | 迭代采样-筛选-微调 | STaR 离线收集正确轨迹再 SFT；GARL 在线、单阶段、梯度放大，无需显式筛选步骤 |
| **REINFORCE Leave-One-Out (RLOO) / 优势加权** | 方差缩减技巧 | Commitment 放大是**目标函数层面**的重加权，非基线函数；在 Adam 下保持相对权重 |
| **课程学习 / 难例挖掘** | 相似动机 | 传统课程依赖外部难度度量或启发式；commitment 由模型自身成功概率内生决定，无超参调度 |
| **Tsallis entropy / q-GAN / 鲁棒分类中的 q-log loss** | 数学工具同源 | 论文将 q-log 引入**推理模型后训练的目标函数设计**，并给出冷启动与噪声鲁棒的统一理论 |

### 值得追问的问题

1. **q 的动态调度 vs 固定 q**：论文在验证集选固定 q。若训练早期用高 q 逃冷启动，后期退火到低 q 抗噪声/精调，是否能同时获得两端优势？理论上逃逸时间对数级、鲁棒性镜像，暗示**退火调度**可能更优，但论文未实验。
2. **放大因子的数值稳定性**：p_θ⁻^q 在 p_θ 极小时溢出。实验中 q=1 放大 10⁹ 倍，如何避免梯度爆炸？是否用梯度裁剪、对数域计算、或截断？论文未详述工程细节。
3. **采样预算 K 与 commitment 的权衡**：大 K 能更准估计 p_θ、捕捉更多正轨迹，但计算成本线性增长。小 K 配合高 q 是否等价？有无理论指导的 Pareto 前沿？
4. **边际似然视角下的隐变量积分近似**：q=1 目标是 $\log \sum_z \pi_\theta(y*,z|x)$。GARL 用单次采样的 $\pi_\theta(z,y*|x)$ 近似求和，这是有偏估计（Jensen 不等式方向？）。多采样、重要性采样、或变分下界能否改进？
5. **与过程奖励模型 (PRM) 的结合**：若有步骤级奖励，能否在 J_Q 框架内定义逐步 commitment？当前框架仅在最终答案层面放大。
6. **大模型（>10B）的阈值右移原因**：Qwen 3 8B 需 q≥0.85 而 0.6B 只需 0.75。是因为大模型初始成功概率更低（分布更平坦）、还是优化景观不同？这对超大模型（70B+）推断至关重要。
7. **验证集选 q 的泛化性**：q 在验证集选优，测试集领先 GRPO。但 GRPO 直接在测试奖励上训练，GARL 却能泛化得更好，暗示 commitment 引入的正则化效应（类似标签平滑、熵正则）值得形式化分析。
8. **非精确匹配奖励下的 q=0 端点**：若奖励是连续的（如代码通过率、数值误差），q=0 对应的目标函数形式是什么？Tsallis q-log 推广到期望奖励最大化需重新推导。

---

**总评**：Commitment Tuning 以一个标量统一了 SFT 与 RLVR，给出了冷启动逃逸与噪声鲁棒的**可量化、可预测、可调控**的权衡曲线。GARL 证明了在文本推理基准上，单阶段、无标注链路、无提示词即可超越精心设计的两阶段基线。其理论框架（Tsallis q-log、逐样本梯度放大、逃逸时间/鲁棒性不对称）具有推广性，为推理模型后训练提供了**可解释的设计空间**而非经验配方。关键开放问题在于：动态调度、长链路稀疏奖励下的采样效率、非文本推理域的边际似然近似质量、以及超大模型的阈值规律。若这些在工程上可解，Commitment Tuning 可能成为推理模型后训练的**新标准范式**，彻底改变 reasoning 数据生产的成本结构。
