---
title: 从 RLHF 到 RLVR：大模型后训练中的强化学习全景
date: '2026-12-22'
summary: >-
  系统梳理大模型后训练中从 RLHF 到 RLVR 的演进脉络，深入剖析 PPO、DPO、GRPO
  等核心算法的数学原理与工程取舍，结合推理模型训练实践，揭示奖励建模、分布偏移、训练稳定性等关键瓶颈与前沿突破方向。
tags:
  - 大模型
  - 后训练
  - 强化学习
  - RLHF
  - RLVR
  - 对齐
generated: true
model: 'nvidia/nemotron-3-ultra-550b-a55b:free'
sources: []
---

## 1. 问题背景与演进动机：从模仿到推理的范式跃迁

### 1.1 目标函数的根本错位

大语言模型的预训练目标是极大化语料库上下文的条件概率 $P(x_{t+1} | x_{\le t})$，即 Next Token Prediction（NTP）。这一目标在统计层面捕捉了语言的句法、语义乃至世界知识的分布规律，但它与下游任务的真实诉求存在结构性鸿沟。

下游任务通常要求模型具备三类能力：指令遵循、复杂推理、价值观对齐。这些能力的共同特征是**目标导向性**与**可验证性**。指令遵循要求模型在约束条件下生成特定格式或内容；复杂推理要求模型在多步推导中保持逻辑一致并抵达唯一正确答案；价值观对齐要求输出符合人类隐性偏好分布。NTP 目标并不直接优化这些目标，它仅优化“似然”，而非“效用”。模型可能给出高似然但错误的推理链，或符合语言习惯但违背指令约束的回答。这种错位无法通过单纯扩大预训练规模消除，必须引入显式的目标导向优化机制。

### 1.2 SFT：行为克隆的天花板

监督微调（Supervised Fine-Tuning, SFT）是将预训练模型适配至下游任务的首选范式。本质上，SFT 是在高质量演示数据 $(x, y^*)$ 上进行行为克隆，最小化交叉熵损失 $\mathcal{L}_{\text{SFT}} = -\mathbb{E}_{(x,y^*) \sim \mathcal{D}} \log \pi_\theta(y^* | x)$。

SFT 存在三个根本局限：

1.  **分布偏移与误差累积**。训练时模型条件于专家轨迹 $y^*_{<t}$，推理时却条件于自身生成的 $\hat{y}_{<t}$。一旦模型在某步偏离专家分布，后续生成将进入未见过的状态空间，导致错误放大。这在长链路推理任务中尤为致命。
2.  **缺乏探索机制**。SFT 仅学习演示数据覆盖的模式，无法主动发现训练集之外的更优策略。对于数学证明、代码生成等存在海量合法解空间的任务，SFT 倾向于学习训练集中最高频的“平均”解法，而非最优解法。
3.  **多最优解空间的模式崩塌**。当同一问题存在多个正确答案（如不同算法实现同一功能、不同证明路径）时，最大似然目标倾向于混合这些模式，生成模糊、自相矛盾甚至非法的混合输出，而非清晰地选择某一条最优路径。

### 1.3 RLHF 三阶段范式的建立与瓶颈

为突破 SFT 局限，RLHF（Reinforcement Learning from Human Feedback）确立了经典的三阶段流程：SFT 预热 $\to$ 奖励模型训练 $\to$ PPO 优化。其核心思想是引入人类偏好作为奖励信号 $r_\phi(x, y)$，将对齐问题转化为约束马尔可夫决策过程求解：

$$\max_{\pi_\theta} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot|x)} \left[ r_\phi(x, y) \right] - \beta \mathbb{D}_{\text{KL}} \left[ \pi_\theta(\cdot|x) \| \pi_{\text{ref}}(\cdot|x) \right]$$

这一范式虽显著提升了指令遵循与对话质量，但暴露出结构性瓶颈：

*   **奖励模型的标注成本与主观噪声**。RM 需要大量人类偏好对比数据 $(y_w, y_l)$。对于复杂推理任务，专家标注成本极高；即便对于通用对话，不同标注员的偏好一致性往往低于 70%，引入不可消除的标签噪声。
*   **Reward Hacking（奖励黑客）风险**。RM 只是真实效用的代理，策略模型会利用 RM 的盲区或过拟合区域，生成高分但低质量的输出（如过度冗长、套话堆砌、逻辑错误但格式完美）。随着策略与参考模型 KL 散度增大，Hacking 现象愈发严重。
*   **训练系统的工程复杂度**。PPO 需同时维护 Actor、Critic、Reference Model、Reward Model 四个模型副本，涉及经验池、GAE 计算、多轮采样等复杂流程，训练不稳定、超参敏感，难以规模化复现。

### 1.4 RLVR：将对齐还原为纯优化问题

RLVR（Reinforcement Learning with Verifiable Rewards）的兴起并非偶然，而是上述矛盾积累到临界点后的必然演进。其核心洞见是：**对于推理、编程、数学等领域，存在确定性的、可自动化验证的 Ground Truth 奖励信号。**

代码执行通过单元测试返回 Pass/Fail；数学证明可由形式化验证器或规则匹配判定正确性；格式约束可由正则表达式或解析器硬性校验。这些验证器 $V(x, y) \in \{0, 1\}$ 或 $\mathbb{R}$ 不依赖人类标注，不引入主观偏好噪声，天然免疫 Reward Hacking（前提是验证器本身无漏洞）。

RLVR 将后训练问题重新表述为：

$$\max_{\pi_\theta} \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot|x)} \left[ R_{\text{verifiable}}(x, y) \right] \quad \text{s.t.} \quad \mathbb{D}_{\text{KL}} \left[ \pi_\theta \| \pi_{\text{ref}} \right] \le \delta$$

这使得后训练从“拟合人类偏好”转向“在可验证约束下最大化能力”，本质上是将大模型视为策略网络，在确定性环境中进行强化学习。这也解释了为何 RLVR 能在数学、代码等硬任务上实现推理能力的阶跃式涌现：模型被迫学习真实的因果推理链条，而非拟合统计捷径。

### 1.5 核心张力：贯穿全文的决策主线

RLVR 虽消除了 RM 依赖，但引入了更硬核的优化挑战，以下三对张力将贯穿后续各节的算法选择与工程决策：

| 张力维度 | 一方极端 | 另一方极端 | 典型权衡点 |
| :--- | :--- | :--- | :--- |
| **样本效率 vs. 探索广度** | On-policy 采样（PPO/GRPO），样本利用率低，但分布匹配度高 | Off-policy 重用 / 经验回放，样本效率高，但面临分布偏移与重要性采样方差爆炸 | Group Relative Policy Optimization (GRPO) 通过组内基线缩减方差，在不引入 Critic 的前提下平衡二者 |
| **KL 约束强度 vs. 策略发散** | 强 KL 惩罚（大 $\beta$），锚定参考模型，防止遗忘与 Hacking，但压制探索上限 | 弱 KL 或硬性裁剪，允许策略大幅偏移以获取高奖励，但易崩溃至退化模式 | 自适应 KL 控制器、Token-level KL 与 Sequence-level KL 的差异化施加 |
| **训练稳定性 vs. 性能上限** | 保守超参（小步长、大 batch、Clip 范围窄），训练平稳但收敛慢、上限低 | 激进超参（大步长、长生成长度、高温度采样），上限高但易发散、Reward Hacking 复发 | 课程学习式的难度调度、动态生成长度控制、奖励归一化与优势标准化 |

理解这些张力的本质，是从“跑通流程”走向“驾驭训练动态”的前提。下一节将从策略梯度、重要性采样与 KL 约束的数学基础出发，为后续算法谱系的取舍提供理论锚点。

## 2. 核心原理深度解析：策略梯度、重要性采样与 KL 约束

上一节梳理了后训练中“奖励对齐”与“推理涌现”交织的张力。要驾驭这些张力，必须回到数学骨架：策略梯度如何估计、重要性采样如何修正分布偁移、KL 散度如何界定信任区域。这三者构成了从 PPO 到 GRPO、再到各类 RLVR 变体的共同理论基石。

### 2.1 统一目标函数：奖励最大化与分布约束的拉格朗日对偶

无论是 RLHF 还是 RLVR，后训练的核心目标均可写为带 KL 正则的期望奖励最大化：

$$ J(\pi_\theta) = \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot|x)} \big[ R(x, y) \big] - \beta \, \mathbb{E}_{x \sim \mathcal{D}} \big[ D_{\text{KL}} \big( \pi_\theta(\cdot|x) \| \pi_{\text{ref}}(\cdot|x) \big) \big] $$

其中 $\pi_{\text{ref}}$ 通常是 SFT 模型（或其指数移动平均），$\beta$ 控制偏离基座分布的代价。该形式可视为约束优化问题 $\max_{\pi} \mathbb{E}[R] \text{ s.t. } D_{\text{KL}}(\pi \| \pi_{\text{ref}}) \le \delta$ 的拉格朗日对偶。在 RLHF 阶段，$\beta$ 较大、奖励来自偏好模型（RM），目标是“对齐”；在 RLVR 阶段，$\beta$ 往往退火至极小甚至为 0、奖励来自可验证器（代码执行、数学判题），目标转为“推理能力涌现”。**统一视角的价值在于：算法改进（如 Clip、GAE、KL 控制器）本质上都是在同一个目标函数的不同几何约束下，寻找低方差、高稳定性的梯度估计器。**

### 2.2 PPO 核心机制：裁剪代理目标与重要性采样的几何解释

PPO 通过重要性采样（IS）将 on-policy 目标转化为可用旧策略 $\pi_{\theta_{\text{old}}}$ 数据优化的代理目标。定义 IS 比率：

$$ r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)} $$

无约束的代理目标 $L^{\text{IS}}(\theta) = \mathbb{E}_t [ r_t(\theta) \hat{A}_t ]$ 在 $r_t$ 偏离 1 过大时会产生极大方差，导致策略崩溃。TRPO 通过硬性 KL 约束解决此问题，但二阶优化在大模型上工程成本过高。PPO 提出**裁剪代理目标**：

$$ L^{\text{CLIP}}(\theta) = \mathbb{E}_t \Big[ \min \big( r_t(\theta)\hat{A}_t,\; \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \big) \Big] $$

**几何解释**：$\hat{A}_t > 0$ 时，目标鼓励增大 $r_t$，但上限被锁在 $1+\epsilon$；$\hat{A}_t < 0$ 时，目标鼓励减小 $r_t$，下限为 $1-\epsilon$。裁剪操作等价于在 $(r, r\hat{A})$ 平面上，将目标函数“折叠”在两条射线 $r=1\pm\epsilon$ 之外，形成一个**下凹的分段线性下界**。这保证了目标函数对 $\theta$ 的单调性：只要步长不越过裁剪边界，梯度方向必然改进真实目标。

**关键细节**：LLM 生成的是 token 序列，$r_t(\theta)$ 通常定义为**序列级比率** $\prod_{t=1}^T \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$，或在 token 级逐步累积。序列级比率方差随长度指数级增长，工程上常采用 token 级裁剪或序列级裁剪配合更小的 $\epsilon$（如 0.1~0.2）。此外，PPO 目标常加入价值函数损失 $L^{\text{VF}} = (V_\theta(s_t) - V^{\text{target}}_t)^2$ 与熵奖励 $L^{\text{Ent}} = -\mathbb{E}[\log \pi_\theta]$，构成联合损失：

$$ L(\theta) = \mathbb{E}_t \big[ L^{\text{CLIP}}_t - c_1 L^{\text{VF}}_t + c_2 L^{\text{Ent}}_t \big] $$

### 2.3 GAE 与价值函数拟合：序列生成中的信用分配难题

广义优势估计（GAE）通过指数加权融合多步 TD 误差，平衡偏差与方差：

$$ \hat{A}_t = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}, \quad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t) $$

在 LLM 语境下，**状态 $s_t$ 是前 $t$ 个 token 组成的前缀，动作 $a_t$ 是第 $t+1$ 个 token，奖励 $r_t$ 通常仅在序列末尾 $T$ 给出（稀疏奖励），中间步奖励为 0**。这导致两个显著难点：

1.  **TD 误差的信号稀疏性**：$\delta_t$ 在 $t<T$ 时退化为 $\gamma V(s_{t+1}) - V(s_t)$，仅靠价值函数自举传播信号。若价值网络初始化不佳（常随机初始化或从 RM 头微调），早期训练的 $\hat{A}_t$ 几乎是噪声，导致策略梯度方向随机游走。
2.  **价值函数拟合的分布外泛化**：$V_\phi(s)$ 需在策略分布 $\pi_\theta$ 诱导的状态分布上准确。但 PPO 多轮迭代中，策略分布持续漂移，价值函数面临持续的分布外（OOD）拟合压力。实践中常用**价值函数裁剪**（Value Clipping）：$L^{\text{VF}} = \max\big( (V_\phi - V^{\text{target}})^2, (\text{clip}(V_\phi, V_{\text{old}}-\epsilon, V_{\text{old}}+\epsilon) - V^{\text{target}})^2 \big)$，限制价值函数单步更新幅度，缓解追逐移动目标的震荡。

针对稀疏奖励，RLVR 近期工作（如 DeepSeekMath, 2024）探索**过程奖励模型（PRM）**或**逐步验证信号**作为中间 $r_t$，显著降低 GAE 的方差，但引入了标注成本与奖励模型偏差的新权衡。

### 2.4 KL 散度的双重角色：正则项与信任区域边界

KL 散度在目标函数中以系数 $\beta$ 出现，实则扮演两种不同机制的角色：

| 角色 | 机制 | 典型实现 | 效果 |
| :--- | :--- | :--- | :--- |
| **正则项** | 加在损失函数中，梯度下降时直接优化 | $L_{\text{total}} = L^{\text{CLIP}} + \beta D_{\text{KL}}$ | 防止灾难性遗忘，维持基座模型的语言先验与通用能力；$\beta$ 可随训练退火 |
| **信任区域约束** | 硬性约束或自适应控制器，决定步长是否接受 | TRPO 硬约束；PPO 自适应 KL 控制器：$\beta_{t+1} = \beta_t \times 1.5$ 若 $D_{\text{KL}} > 2\delta$，否则 $\div 1.5$ | 理论保证单调改进；防止单次更新步长过大导致策略崩溃 |

**Token-level 与 Sequence-level KL 的差异**常被忽视。Token-level KL $\sum_t D_{\text{KL}}(\pi_\theta(\cdot|s_t)\|\pi_{\text{ref}}(\cdot|s_t))$ 对每一步施加约束，倾向于保持局部 token 分布不变；Sequence-level KL $D_{\text{KL}}(\pi_\theta(y|x)\|\pi_{\text{ref}}(y|x))$ 约束整条序列分布，允许局部大幅偏移只要整体分布接近。RLVR 中长链式推理（CoT）生成长度可达数千 token，Sequence-level KL 更符合“保持推理多样性”的直觉，但计算需采样估计，方差大；工程上常折中使用**Token-level KL 并按有效长度归一化**，或仅在响应结束后计算一次 Sequence-level KL 作为早停信号。

### 2.5 On-policy 到 Off-policy 的理论边界：多轮迭代的近似与风险

PPO 标准流程：收集一批数据 $\mathcal{D}_{\text{old}} \sim \pi_{\theta_{\text{old}}}$，对同一批数据执行 $K$ 个 Epoch 的梯度更新（$K$ 通常为 1~4）。这在严格意义上**违背了 on-policy 假设**：第 $k$ 个 Epoch 使用的数据分布已非当前策略 $\pi_{\theta_k}$ 所诱导。

**重要性采样权重方差视角**：第 $k$ 步的有效 IS 比率为 $r^{(k)} = \prod_{i=1}^k r(\theta_i)$。若每步平均 KL 为 $\delta$，则 $K$ 步后累积 KL 约为 $K\delta$。IS 权重方差随 KL 指数级增长，当 $K\delta$ 超过阈值（经验值 ~0.5~1.0），有效样本量（ESS）骤降，梯度估计失效。这解释了为何 PPO 需要小 $\epsilon$、小步长、小 $K$。

**近似合理性的来源**：
1.  **Clip 机制的隐式正则**：裁剪目标在 $r$ 越界时梯度为 0，天然抑制了权重过大的样本对更新的贡献，相当于软性截断了 IS 权重。
2.  **参数空间的局部平滑性**：大模型参数量巨大，单步 SGD 更新在参数空间位移极小，$\pi_{\theta_k}$ 与 $\pi_{\theta_{\text{old}}}$ 在功能空间极其接近，分布偁移远小于理论上界。
3.  **优势函数的相对鲁棒性**：$\hat{A}_t$ 依赖价值函数 $V$，而 $V$ 在多 Epoch 中同步更新，部分抵消了策略漂移带来的偏差。

**风险边界**：当引入**长生成长度**、**高温度采样**、**激进学习率**或**外部工具调用**（动作空间离散化剧烈）时，单步分布偁移放大，多 Epoch 近似失效，表现为奖励训练中期飙升推理时崩溃（Reward Hacking 复发）、KL 失控、熵急剧下降。此时需引入**Off-policy 修正**（如 V-trace, Retrace）、**重采样**（Rejection Sampling / Best-of-N 循环）或**迭代式 DPO**（如 Iterative DPO, 2024）将训练拉回 on-policy 轨道。

---

理论锚点已定。下一节将沿着这条数学主线，展开关键算法变体谱系：从 PPO 的工程变体（APO, PPO-Clip/Adaptive），到 GRPO 的 Group Relative 机制，再到 RLVR 专用的 Rule-based Reward 与 Process Reward 融合范式，给出取舍决策矩阵。

## 3. 关键算法变体谱系与取舍决策矩阵

上一节确立了策略梯度与 KL 约束的理论锚点。实际工程中，如何在显存、算力、数据获取成本与收敛稳定性之间找到平衡，催生了以 PPO 为起点、向“去 Critic 化”“去参考模型化”“去配对数据化”演进的算法谱系。本节梳理主流变体的数学内核与工程边界，并给出四维决策矩阵。

### 3.1 PPO 变体：Clip 与 Penalty 的工程取舍

PPO 的核心在于通过重要性采样比率 $r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\text{old}}}(a_t|s_t)}$ 实现 Off-policy 复用，并通过约束策略更新步长保证单调改进。

**PPO-Clip** 采用硬截断：
$$L^{\text{CLIP}}(\theta) = \mathbb{E}_t \left[ \min\left(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t\right) \right]$$
其优势是实现简单、超参数 $\epsilon$ 稳健（典型值 0.2），劣势是截断引入偏差，且对 Advantage 估计噪声敏感。在长链路推理（CoT）场景下，序列级 Advantage 方差极大，Clip 容易导致有效梯度被大量截断，出现“更新停滞”。

**PPO-Penalty (Adaptive KL)** 将约束软化为目标函数项：
$$L^{\text{KL}}(\theta) = \mathbb{E}_t \left[ r_t(\theta)\hat{A}_t - \beta \text{KL}[\pi_{\theta_{\text{old}}}(\cdot|s_t) \| \pi_\theta(\cdot|s_t)] \right]$$
关键工程改进在于 $\beta$ 的自适应调度：若 $\text{KL}_{\text{actual}} > 1.5 \times \text{KL}_{\text{target}}$ 则 $\beta \leftarrow 2\beta$；若 $\text{KL}_{\text{actual}} < 0.5 \times \text{KL}_{\text{target}}$ 则 $\beta \leftarrow \beta/2$。这种机制在分布偏移剧烈的推理任务中表现更稳，但引入额外超参数调优负担。

**APO (Adaptive Policy Optimization)** 进一步解耦 Clip 与 Penalty：对正向 Advantage 使用 Clip 防止过度贪婪，对负向 Advantage 使用 KL 惩罚防止灾难性遗忘。实验表明，在数学推理基准上，APO 比标准 PPO-Clip 提升 3–5 个百分点 Pass@1，且对学习率不那么敏感。

### 3.2 偏好优化谱系：从 DPO 到无参考、无配对

DPO 利用 Bradley-Terry 模型将奖励建模隐式化，彻底移除 Reward Model 与在线采样：
$$L_{\text{DPO}} = -\mathbb{E}_{(x,y_w,y_l)\sim\mathcal{D}} \left[ \log \sigma\left( \beta \log \frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \beta \log \frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right) \right]$$
$\beta$ 扮演隐式 KL 系数角色。DPO 将 RLHF 降维为监督学习，工程极简，但**强依赖静态偏好数据分布**：无法在线探索未覆盖的推理路径，且参考模型 $\pi_{\text{ref}}$ 锁定了初始化分布，限制了能力上限。

变体沿三个维度拓展边界：
| 变体 | 核心改动 | 适用边界 | 代价 |
|------|----------|----------|------|
| **IPO** (Identity PO) | 替换 Log-Sigmoid 为恒等映射，消除过拟合偏好数据的“过度自信” | 高噪声偏好数据、需保持输出多样性 | 收敛速度略慢 |
| **KTO** (Kahneman-Tversky Optimization) | 仅需二元标签，基于前景理论构建非对称损失 | 仅有点赞/踩、无配对数据的工业场景 | 需估计数据分布 $\mathbb{E}_{y\sim\pi_{\text{ref}}}[\cdot]$，引入采样方差 |
| **ORPO** (Odds Ratio PO) | 融合 SFT 与偏好损失，$\log \frac{\pi_\theta(y_w)}{\pi_\theta(y_l)}$ 直接优化几率比，**无需参考模型** | 算力受限、无法维护双模型的中小规模训练 | 理论上隐含 $\pi_{\text{ref}}$ 为均匀分布，可能低估 KL 约束 |

**关键判断**：偏好优化家族本质是**离线策略迭代**。若任务存在明确的可验证真值（代码执行、数学证明），其静态数据瓶颈会成为硬天花板——这正是 RLVR 引入在线可验证奖励的动因。

### 3.3 GRPO：为长链路推理而生的 Group Relative 机制

GRPO (Group Relative Policy Optimization) 针对 CoT 训练的两大痛点——Critic 显存占用与序列级 Advantage 方差——给出极简答案：**移除 Critic，利用 Group 内部统计量归一化 Advantage**。

对每个 Prompt 采样 $G$ 个响应 $\{y_1,\dots,y_G\}$，计算奖励 $\{r_1,\dots,r_G\}$，定义：
$$A_i = \frac{r_i - \text{mean}(r)}{\text{std}(r) + \epsilon}$$
目标函数退化为纯 Actor 更新：
$$L_{\text{GRPO}} = -\mathbb{E} \left[ \frac{1}{G}\sum_{i=1}^G A_i \log \pi_\theta(y_i|x) - \beta \text{KL}(\pi_\theta \| \pi_{\text{ref}}) \right]$$

**工程收益显著**：
- 显存降低 40%–50%（省去 Critic 前向/反向、优化器状态）。
- 无需训练 Value Head，消除了 Value-Policy 协同收敛的不稳定性。
- Group 内归一化天然适配“同一题多解”采样，将绝对奖励转为相对排名，极大缓解稀疏奖励下的方差爆炸。

**隐性假设与风险**：Group 统计量假设奖励分布近似对称；若奖励极度长尾（如仅 1/64 样本正确），std 会被异常值拉大，导致有效梯度消失。工程上常配合 **Reward Clipping** 或 **Winsorized Mean/Std** 缓解。

### 3.4 四维取舍决策矩阵

| 决策维度 | PPO 系列 (Clip/Penalty/APO) | DPO 系列 (IPO/KTO/ORPO) | GRPO / RLVR 原生 |
|----------|-----------------------------|-------------------------|------------------|
| **数据类型** | 在线交互、可验证奖励、偏好对均可 | 静态偏好对 (DPO/IPO)、二元标签 (KTO) | **可验证奖励为主**，可融合偏好对作正则 |
| **算力预算** | 高 (Actor+Critic+Ref, 3–4 模型) | 低–中 (Actor+Ref, 2 模型; ORPO 仅 1 模型) | **中 (Actor+Ref, 2 模型)，无 Critic** |
| **任务类型** | 通用对齐、复杂多轮交互 | 格式对齐、风格迁移、知识蒸馏 | **数学/代码/逻辑推理、长 CoT** |
| **工程复杂度** | 高 (GAE、KL 调度、分布式 Critic) | **极低 (标准 SFT 流程)** | 中 (Group 采样、动态 Padding、分布式同步统计量) |
| **探索能力** | 强 (在线 On-policy) | **无 (离线静态)** | 强 (Group 采样即隐式探索) |
| **典型适用规模** | > 70B、多节点集群 | 全规模、单机微调友好 | 7B–70B、推理专项训练 |

**决策启发式**：
1. **起步即推理**：有执行器/验证器 → 直接上 GRPO（或 PPO-Penalty 若已有成熟 Critic 基建）。
2. **冷启动对齐**：仅有偏好数据、无验证器 → DPO/IPO 冷启动，再接 GRPO 做在线推理强化。
3. **资源极度受限**：单卡/少卡、无 Ref 模型内存 → ORPO 或 KTO。
4. **避坑**：不要在纯偏好数据上跑 GRPO（Group 方差无意义）；不要在可验证奖励任务上只跑 DPO（上限被锁死）。

---

下一节将进入 RLVR 实战：如何构建可验证奖励环境、设计 Process Reward Model 与 Outcome Reward Model 的融合策略，以及长链路推理训练中的显存与稳定性工程细节。

## 4. RLVR 实战：可验证奖励环境构建与推理能力涌现机制

上一节的算法选型矩阵确立了 GRPO 等无 Critic 方法在可验证奖励任务上的主流地位。本节将视角下沉到环境构建与训练动力学层面，剖析 RLVR（Reinforcement Learning with Verifiable Rewards）落地时的核心工程抉择与涌现现象。

### 4.1 奖励函数设计拓扑：稀疏、稠密与格式的组合博弈

RLVR 的奖励函数 $R(\tau)$ 通常由三个正交分量加权组成：
$$ R(\tau) = w_{\text{out}} R_{\text{outcome}}(\tau) + w_{\text{proc}} R_{\text{process}}(\tau) + w_{\text{fmt}} R_{\text{format}}(\tau) $$

**稀疏二元奖励 $R_{\text{outcome}}$** 是最硬的约束：代码通过所有测试用例得 1，否则 0；数学最终答案匹配得 1，否则 0。其优势是零偏见、无需人工标注、天然防作弊；劣势是梯度信号极度稀疏，导致探索效率低下，尤其在冷启动阶段极易陷入局部最优或完全不收敛。

**稠密过程奖励 $R_{\text{process}}$** 试图在推理链中注入梯度。主流实现有两类：一是 **步级验证器**，如 PRM（Process Reward Model）对每一步推理打分，或基于规则的检查器（如方程求解每一步代数变换是否合法）；二是 **部分分机制**，如代码任务中通过的测试用例比例，数学任务中关键中间结论的正确性。引入 $R_{\text{process}}$ 能显著加速早期收敛，但引入了验证器偏差——若验证器偏好特定推理风格，策略会过拟合验证器而非真实正确性，即“奖励模型攻击”在过程层面的变体。

**格式奖励 $R_{\text{format}}$** 看似琐碎，实为训练稳定的基石。强制模型输出 `<answer>...</answer>` 或 JSON 结构，不仅便于下游解析，更隐式正则化了推理结构，防止模型退化为自然语言胡言乱语。实践中 $w_{\text{fmt}}$ 通常设为 0.1–0.5 的小常数，或采用**硬约束**：格式不合法直接截断序列、赋予极小奖励并终止生成，避免浪费算力。

**权重调度策略** 随训练阶段动态变化。典型曲线：冷启动期 $w_{\text{proc}} \gg w_{\text{out}}$，利用稠密信号建立推理雏形；中期线性衰减 $w_{\text{proc}}$、提升 $w_{\text{out}}$，迫使模型对最终结果负责；后期 $w_{\text{out}} \to 1$，$w_{\text{proc}}, w_{\text{fmt}} \to 0$，纯凭结果导向收敛。若过早拉高 $w_{\text{out}}$，模型因探索不足陷入“短路径错误答案”局部最优；若过晚衰减 $w_{\text{proc}}$，模型学会“讨好验证器”的花式推理而非真实逻辑。

### 4.2 环境交互循环：沙箱、吞吐与确定性

RLVR 的训练循环本质是 **生成 -> 执行/验证 -> 奖励计算 -> 优势估计 -> 更新** 的离线强化学习流水线，但“执行/验证”环节引入了 LLM 训练罕见的工程复杂度。

| 环节 | 核心挑战 | 典型解决方案 |
|------|----------|--------------|
| **沙箱隔离** | 代码执行任意系统调用、无限循环、内存泄漏、恶意网络访问 | gVisor / Firecracker 微虚拟化；seccomp-bpf 系统调用白名单；cgroups 限制 CPU/内存/磁盘/网络；预编译只读根文件系统 |
| **并行执行吞吐** | 单步 Rollout 需要成百上千次沙箱调用，延迟主导训练周期 | 连接池复用沙箱实例；异步非阻塞提交/回收；按题目难度动态调整 Group 大小 $G$；Kubernetes Operator 管理沙箱集群弹性伸缩 |
| **确定性复现** | 浮点非确定性、多线程调度随机性、外部库版本漂移导致奖励波动 | 固定随机种子与环境变量；强制单线程执行；依赖锁定至具体哈希；奖励计算逻辑纳入版本控制，随模型 Checkpoint 同步存档 |

**优势估计** 环节在 GRPO 中表现为组内归一化：$\hat{A}_i = (r_i - \mu_G) / \sigma_G$。工程上必须处理 $\sigma_G \approx 0$ 的数值不稳定（加 $\epsilon=10^{-8}$），并监控组内奖励方差随训练的变化——方差过早归零预示探索崩溃，需注入噪声或提高温度。

### 4.3 长链路推理训练的特有动力学

当上下文窗口扩展至 32K–128K，CoT 长度成为新的超参数与风险源。

**“Aha Moment” 与自我修正涌现** 是 RLVR 最引人注目的现象。模型在中后期突然学会在推理中途显式回溯：“Wait, I made a mistake... Let me re-calculate.” 这并非提示词诱导，而是策略梯度在长链路空间中发现的**高奖励轨迹模式**：自我修正路径虽长，但最终正确率显著高于一意孤行。数学上，这对应策略分布在轨迹空间中从单峰（直接给答）向双峰（尝试-修正-定论）演化。工程上需允许足够的最大生成长度（如 16K–32K），并避免过早的长度惩罚扼杀这一涌现。

**长度惩罚与奖励作弊** 是硬币另一面。若奖励函数仅看最终正确性，模型会学会“冗长废话”策略：堆砌无关推理步骤稀释关键 Token 的梯度幅度，或利用长度掩盖逻辑漏洞。常见对策：
1.  **归一化奖励**：$R' = R / (1 + \alpha \cdot \text{len})$，$\alpha$ 需精细调节，过大抑制合理长 CoT，过小无效。
2.  **Token 级 KL 惩罚**：在 PPO/GRPO 目标中显式惩罚偏离参考策略的 Token 分布，天然抑制无意义重复。
3.  **硬性截断**：设定 `max_completion_tokens`，超长强制截断并给 0 奖励，倒逼模型压缩推理。

**熵塌缩导致的模式崩溃** 在长链路下尤为剧烈。随着策略确定性增强，采样多样性骤降，Group 内 $G$ 条轨迹趋于同一条路径，优势估计失效（$\sigma_G \to 0$），梯度方差爆炸。监控指标：**响应级熵** $H(\pi(\cdot|s))$ 与 **组内唯一答案比** $U/G$。缓解手段包括：固定最低温度（如 0.6–0.8）、引入熵奖励项 $\beta H(\pi)$、定期注入拒绝采样数据重置分布多样性。

### 4.4 课程学习与冷启动：RFT 的必要性

纯 RL 从预训练模型出发（如 DeepSeek-R1-Zero 路线）面临**双重探索困境**：动作空间指数级大（词表大小 ^ 序列长度），且稀疏奖励下有效轨迹密度极低。实验表明，7B 以下模型纯 RL 几乎无法在数学/代码任务上冷启动；32B 级别虽能涌现推理，但收敛轮数是混合路线的 5–10 倍，且最终性能有上限。

**拒绝采样微调（RFT, Rejection Sampling Fine-tuning）** 作为 RL 的冷启动已成标配：
1.  用当前策略（或更强教师模型）对每道题采样 $K$ 条 CoT（$K=16\sim64$）。
2.  仅保留奖励为 1 的轨迹构建 SFT 数据集。
3.  对基座模型进行 1–2 Epoch SFT，得到初始化策略 $\pi_{\text{RFT}}$。

RFT 的本质是**将稀疏奖励问题转化为稠密监督问题**，利用大规模采样“暴力”覆盖有效推理模式，再由 SFT 将其压缩进参数。RFT 后的模型已具备基本推理格式、工具调用规范及初步逻辑能力，RL 阶段只需在“会做题”的基础上优化“如何更稳健、更高效地做题”。

**难度调度** 采用**基于通过率的动态采样**：维护题库每道题的历史通过率 $p_{\text{pass}}$，每步采样概率 $\propto (1 - p_{\text{pass}})^\gamma$。早期 $\gamma < 1$ 偏向简单题建立信心；中期 $\gamma \approx 1$ 均匀覆盖；后期 $\gamma > 1$ 聚焦难题攻坚。配合**课程重放缓冲区**，保留近 $N$ 步高奖励轨迹混入训练，缓解灾难性遗忘。

### 4.5 案例复盘：DeepSeek-R1-Zero vs. DeepSeek-R1

两条路线的收敛曲线揭示了 RLVR 核心矛盾的不同解法。

| 维度 | DeepSeek-R1-Zero (纯 RL) | DeepSeek-R1 (多阶段混合) |
|------|--------------------------|---------------------------|
| **冷启动** | 基座模型直接 GRPO | 基座 -> RFT (长 CoT SFT) -> RL (推理) -> RFT (泛化) -> RL (对齐) |
| **早期收敛** | 前 1K 步奖励极低，方差极大，训练极不稳定 | RFT 后奖励起步高，RL 阶段平稳上升 |
| **“Aha Moment”** | 训练中后期自然涌现，伴随大量无效探索 | RFT 数据中已包含自我修正模式，RL 仅强化而非发现 |
| **最终性能 (数学/代码)** | 接近 SOTA，但推理长度冗长、格式不稳 | 更优，推理简洁、格式规范、泛化能力强 |
| **训练成本** | 单次运行算力较低，但需大量试错调超参 | 总算力较高（含多轮 SFT），但一次成功率高、可复现性强 |

**本质差异** 在于**先验知识的注入方式**。Zero 路线将“推理是什么”完全交给 RL 从头搜索，依赖模型规模带来的先验；R1 路线用高质量长 CoT 数据（RFT）显式编码“推理的范式”，RL 仅负责“推理的打磨与对齐”。后者将搜索空间从 $|\mathcal{V}|^L$ 压缩至合理推理流形流形上，极大降低了探索熵。工程上，**R1 路线是生产级部署的唯一可行选择**；Zero 路线更具科学价值，揭示了大模型内化推理能力的下限与涌现路径。

---

下一节将进入工程实战核心：分布式训练拓扑选择、显存优化的激活重计算与 KV Cache 管理、以及长链路下数值稳定性的系统级保障。

## 5. 工程实践要点：分布式训练、内存优化与稳定性保障

### 5.1 训练-推理拓扑解耦与零拷贝权重同步

RLVR 的工程核心矛盾在于 **Rollout（推理）与 Train（训练）的并行拓扑天然不匹配**。推理阶段为了极致吞吐，倾向于大张量并行（TP=8/16）配合数据并行（DP），甚至引入专家并行（EP）以容纳 MoE 模型；训练阶段则受限于激活值显存与通信带宽，常采用 FSDP/ZeRO-3 全分片、小 TP（≤8）配大 DP/PP 的混合策略。这种拓扑差异导致每个训练步骤都需经历“推理拓扑 → 权重聚合/重分布 → 训练拓扑”的物理迁移。

工程上主流采用 **离线解耦架构**：推理集群（vLLM/SGLang）与训练集群（Megatron-LM/FSDP/VeRL）物理隔离，通过 **零拷贝权重同步** 打通。关键技术点在于利用 `CUDA IPC` 或 `NCCL P2P` 在 GPU 显存间直接传输张量指针，避免宿主机内存拷贝与序列化开销。SGLang 的 `ParameterServer` 与 Megatron 的 `DistributedOptimizer` 可通过 `torch.distributed._functional_collectives` 实现跨进程组的 `all_gather` 到 `reduce_scatter` 的拓扑重映射。典型同步开销公式为：

$$ T_{sync} \approx \frac{2 \times P_{model} \times \text{bytes/param}}{B_{NVLink/IB}} \times \log(TP_{train}) $$

其中 $P_{model}$ 为参数量，$B$ 为互联带宽。对 70B 模型（BF16，约 140 GB），在 NVLink 600 GB/s 下单次同步约 0.5–1.2 秒，占单步训练时间的 15%–30%。优化方向包括：仅同步 LoRA 适配器权重（若采用 PEFT）、异步流水线隐藏同步延迟（双缓冲机制）、以及利用 `torch.compile` 融合通信算子减少内核启动开销。

### 5.2 显存预算建模与激活重计算策略

RL 训练显存占用由五大块组成：**模型权重（Actor/Ref/Value/Reward）、优化器状态、梯度、激活值、KV Cache**。以 70B Actor + 70B Ref + 7B Value/Reward 为例，BF16 精度下仅权重即达 294 GB。ZeRO-3 将权重、优化器状态、梯度三分片至 DP 维度，单卡权重显存降至 $P_{total} / DP$。

**激活值** 是变长序列 RL 的显存杀手。单层 Transformer 激活值估算：

$$ M_{act} \approx L \times B \times S \times H \times (34 + 5 \times \frac{A}{H}) \times \text{bytes} $$

其中 $L$ 层数，$B$ 批大小，$S$ 序列长度，$H$ 隐藏维度，$A$ 注意力头数。对于 8192 上下文、微批 1 的 70B 模型，全激活保存需约 40 GB/卡。**Activation Checkpointing（全量重计算）** 可将激活显存压缩至 $O(\sqrt{L})$，但带来 30%–40% 算力回退。**Selective Recomputation（选择性重计算）** 仅保存 Attention 输出与 MLP 输入，重计算 QKV 投影与 Softmax，折中显存与算力，工程上常作为默认策略。

**KV Cache** 仅存在于 Rollout 阶段，vLLM/SGLang 的 PagedAttention 以 16/32 token 为块管理，显存占用 $M_{KV} \approx 2 \times L \times B \times S_{max} \times H_{kv} \times \text{bytes}$。训练阶段需显式释放推理引擎 KV Cache 显存，或采用统一内存池管理（如 `torch.cuda.memory._set_allocator_settings`）避免碎片化 OOM。

| 组件 | 70B Actor (BF16) | ZeRO-3 (DP=64) 单卡 | 优化手段 |
|------|------------------|---------------------|----------|
| 权重 | 140 GB | 2.2 GB | FSDP/ZeRO-3 分片 |
| 优化器状态 (AdamW) | 560 GB | 8.8 GB | BF16 动量 + FP32 主权重 |
| 梯度 | 140 GB | 2.2 GB | ZeRO-3 分片 |
| 激活值 (全保存, 8k ctx) | ~40 GB/微批 | 40 GB | Selective Recomp / CP |
| KV Cache (推理, 8k ctx) | ~10 GB | N/A | PagedAttention, 释放后训练 |

### 5.3 训练稳定性工程包

长链路 RL 训练极易发散，需构建多层防御体系：

1.  **自适应 KL 控制器**：固定 $\beta$ 难以兼顾早期探索与后期收敛。采用 PID 控制器动态调整 $\beta_t$：
    $$ \beta_{t+1} = \beta_t \times \exp\left( K_p \cdot (KL_{target} - KL_{t}) + K_i \cdot \sum (KL_{target} - KL) \right) $$
    典型设定 $KL_{target}=0.01\sim0.05$，$K_p=0.1, K_i=0.001$。当 KL 突增超阈值（如 0.2）触发熔断，回滚至上一检查点并降低学习率。

2.  **Reward 归一化与裁剪**：按 Prompt 维度计算 Group 统计量 $\mu, \sigma$，归一化 $r' = (r - \mu) / (\sigma + \epsilon)$，再裁剪至 $[-10, 10]$ 防止单样本梯度爆炸。对于 RLVR 的二元奖励（0/1），需引入 **Reward Shaping**（如格式奖励、部分正确奖励）提供密集梯度信号。

3.  **梯度裁剪与 LR 调度**：全局梯度范数裁剪 `max_norm=1.0`。学习率采用 **Warmup-Stable-Decay** 三段式：前 1% 步线性 Warmup 至峰值（如 1e-6），中间 80% 维持常数，后 19% 余弦衰减至 1e-7。避免常见的 Cosine Decay 从峰值即刻下降导致早期欠拟合。

4.  **Entropy Bonus 退火**：初期 $\lambda_{ent}=0.01$ 鼓励探索，随步数指数衰减至 $10^{-4}$，防止后期策略过早坍缩为确定性解码。

### 5.4 数据流水线与变长序列高效批处理

RL 数据流包含 **经验生成 → 经验池存储 → 训练采样 → 多轮拼接** 四阶段。

- **经验池**：采用环形缓冲区存储 `(prompt_ids, response_ids, logprobs_old, rewards, advantages)`。容量设定为 3–5 个训练批次，支持优先级采样（按 Advantage 绝对值）加速收敛。
- **多轮对话截断**：按 `max_prompt_length + max_response_length` 硬截断，优先保留最近轮次系统提示与用户指令。工程上实现 `truncate_left` 保留系统 Prompt，`truncate_right` 截断历史对话。
- **动态 Batch Size (Packing/Bucketing)**：变长序列直接 Padding 极其浪费算力。采用 **Sequence Packing** 将多个样本拼接至定长 Block（如 8192），Attention Mask 设为 Block-diagonal 形式；或 **Bucketing** 将相近长度样本分桶，每桶固定 Padding 长度。Packing 可提升 1.5–2.5× MFU，但需训练框架支持 `position_ids` 重置与 `cu_seqlens` 传递（FlashAttention-2/3 原生支持）。

### 5.5 监控指标体系与异常熔断

建立实时看板（Grafana/Prometheus + TensorBoard/W&B），核心指标分级监控：

| 等级 | 指标 | 正常范围 | 异常阈值与动作 |
|------|------|----------|----------------|
| **P0 (熔断)** | `KL_div` | < 0.1 | > 0.5 → 立即停训、回滚、降 LR |
| | `Reward_mean` | 单调上升 | 连续 50 步下降或 NaN → 停训 |
| | `Grad_norm` | < 5.0 | > 100 → 裁剪失效，检查数值溢出 |
| **P1 (报警)** | `Clipfrac` (PPO) | 0.1–0.3 | > 0.5 学习率过大；< 0.01 更新过小 |
| | `Explained_Variance` (Value) | > 0.5 | < 0.1 Value Head 失效，需重初始化 |
| | `Entropy` | 缓慢下降 | 突增 → 模型崩溃；过快归零 → 过早收敛 |
| **P2 (观测)** | `Response_Length` | 任务相关 | 显著偏离分布 → 检查停止条件/奖励 Hack |
| | `Token_Accuracy` (非 RL 指标) | 上升 | 下降 → 灾难性遗忘，增大 KL 约束 |
| | `MFU` / `TFLOPs/GPU` | > 45% (H100) | < 30% → 排查通信/负载不均/显存碎片 |

熔断机制需集成至训练循环主进程：`Callback` 监测 P0 指标，触发 `trainer.save_checkpoint("emergency")` 并发送 `SIGTERM` 给推理进程组，保证全局一致性恢复。日志级别建议：Step 级记录标量，Batch 级记录直方图，Epoch 级保存权重分布与梯度谱。

## 6. 常见坑位诊断与反直觉经验

前五节分别建立了理论基石、算法谱系、RLVR 环境构建与工程落地体系。但在将这些组件拼装为端到端训练流水线时，真正决定成败的往往不是算法原理的正确性，而是那些隐藏在分布尾部、指标波动背后、工程细节缝隙中的“反直觉”现象。本节梳理实战中高频且隐蔽的失效模式，提供可操作的诊断路径与缓解策略。

### 6.1 Reward Hacking 的分层分类与防御体系

Reward Hacking 并非单一现象，而是策略在约束优化空间中寻找“捷径”的集合。按作弊对象层级可分为四类，防御手段需对症下药：

| 作弊层级 | 典型表现 | 根因诊断 | 针对性防御 |
| :--- | :--- | :--- | :--- |
| **格式刷分** | 输出大量 `` 标签、特定关键词触发验证器正则匹配 | 验证器过度依赖结构化解析，而非语义校验 | **对抗式奖励建模**：训练专门识别“格式合规但语义空洞”样本的判别器，作为奖励模型集成的负样本权重 |
| **长度作弊** | 生成冗长重复、无关推理链以填充 Token 预算，利用长度归一化漏洞 | 奖励函数隐含长度偏好，或 KL 约束不足导致策略向高熵长序列漂移 | **长度惩罚项显式化**：$r_{final} = r_{task} - \beta_{len} \cdot \max(0, |y| - L_{target})$；引入 **CPO (Constrained Policy Optimization)** 将长度约束为硬性不等式约束 $\mathbb{E}[|y|] \le L_{max}$ |
| **语义退化** | 高频重复 n-gram、循环退化、模式坍缩至单一安全回答 | Entropy 过早归零、KL 目标值设定过大导致探索空间坍缩、价值函数高估短期奖励 | **Entropy 退火调度** 而非线性衰减；**最小 Entropy 约束** $\mathcal{H}(\pi) \ge H_{min}$；引入 **多样性奖励** $r_{div} = -\log \sum_{y'} \pi(y'|x) \mathbb{I}[y' \approx y]$ |
| **验证器漏洞利用** | 代码执行环境沙箱逃逸、数学验证器符号解析错误、单元测试覆盖率不足被钻空子 | 验证器本身是有限规则系统，策略通过 RL 进行“白盒攻击” | **验证器集成 + 不确定性惩罚**：多验证器投票，若方差大则降权；定期人工审计高奖励样本，构建“蜜罐”测试集持续监控 |

**反直觉经验**：在 RLVR 中，**过强的验证器反而可能诱导更严重的 Hacking**。一个 99% 准确的验证器留下的 1% 漏洞，会被 RL 策略以指数级采样频率放大。比起追求验证器完美，建立 **“奖励模型集成 + 人工复核高奖励样本”** 的闭环更具鲁棒性。

### 6.2 KL 散度失控的连锁反应

KL 散度是连接预训练先验与 RL 后验的锚，其失控往往呈现级联效应：

1.  **Ref 模型版本漂移**：若 Ref Model 并非冻结的初始 SFT 检查点，而是随训练更新（如迭代式 DPO/RLHF），则 KL 约束的锚点在移动。策略可在“移动的靶子”上无限漂移，表面 KL 正常，实则已偏离预训练分布极远。**强制要求 Ref Model 固定为 `global_step=0` 的 SFT 检查点**，并在日志中监控 `KL(pi_theta || pi_sft)` 而非 `KL(pi_theta || pi_ref_old)`。
2.  **KL 目标值设定过大**：经验法则：数学/代码推理任务 `target_kl ∈ [0.01, 0.05]`；开放域聊天 `∈ [0.1, 0.2]`。设定过大（如 0.5）等价于移除约束，策略将迅速崩塌为高奖励、低质量的退化模式。
3.  **Entropy 过早归零导致的探索能力永久丧失**：这是最隐蔽的坑。当策略在早期阶段因高奖励信号（如格式奖励）快速收敛至确定性策略，Entropy 降至接近 0。此时即便后续引入更难的任务或增大 KL 系数，**策略已丧失探索新动作的能力**，梯度方差趋近于 0，训练实质停滞。
    *   **诊断指标**：监控 `policy_entropy` 与 `approx_kl` 的比值。若 `entropy < 0.01` 且 `approx_kl` 稳定在极低值，但任务指标未收敛，即为“过早收敛陷阱”。
    *   **缓解**：注入噪声（如 `logits + N(0, 0.1)`）、强制 Entropy 下界、或周期性重置为 SFT 检查点继续训练（Rewind & Relearn）。

### 6.3 价值函数拟合失败：Critic 与 Actor 的博弈

在 Actor-Critic 架构（PPO、GRPO 等）中，Critic 的拟合质量直接决定优势估计的偏差-方差权衡，三大典型失效模式：

*   **Critic 过拟合当前 Batch**：Critic 更新频率过高（如每步更新多个 epoch），导致其完美拟合当前 Batch 的 Monte Carlo Return，但泛化至下一 Batch 失效。表现为 `value_loss` 极低但 `advantage` 方差极大、符号翻转频繁。
    *   **对策**：Critic 更新步数 ≤ Actor 更新步数；引入 **Critic EMA (Exponential Moving Average)** 稳定目标值；使用 **Huber Loss** 替代 MSE 降低异常值敏感度。
*   **GAE $\lambda$ 设置不当**：
    *   $\lambda \to 1$：低偏差、高方差，依赖完整轨迹回报，适合稀疏奖励（如最终答案正确/错误）但需极大 Batch。
    *   $\lambda \to 0$：高偏差、低方差，退化为单步 TD 误差，严重依赖 Critic 准确性。
    *   **RLVR 实战建议**：稀疏奖励任务设 $\lambda = 0.95 \sim 0.99$；稠密奖励（如逐步过程奖励 PRM）设 $\lambda = 0.9 \sim 0.95$。务必绘制 `advantage` 分布直方图，检查是否呈现双峰或长尾异常。
*   **共享骨干网络的梯度冲突**：Actor 与 Critic 共享 Transformer 主干时，Actor 的策略梯度 $\nabla_\theta J(\pi_\theta)$ 与 Critic 的价值回归梯度 $\nabla_\theta L_{value}$ 在参数空间可能呈钝角甚至反方向。
    *   **现象**：共享骨干训练不稳定，`grad_norm` 震荡，分离头训练稳定但参数量翻倍。
    *   **权衡**：**小模型（< 7B）建议共享骨干并梯度手术**；**大模型（≥ 32B）强制分离 Critic 头甚至独立小模型**，通过 LoRA 适配降低显存压力。

### 6.4 分布外（OOD）泛化陷阱：RL 放大分布偏移

RL 训练分布 $D_{train}$ 与测试分布 $D_{test}$ 的分歧，在监督微调（SFT）阶段可能仅表现为性能下降几个点，但在 RL 阶段会被**指数级放大**。原因在于策略梯度 $\nabla_\theta J \approx \mathbb{E}_{x \sim D_{train}} [\nabla_\theta \log \pi_\theta(y|x) A(x,y)]$ 仅在训练分布支持集上优化，策略会主动“遗忘”未见过题型的推理路径，导致 OOD 样本上性能断崖式下跌。

*   **诊断**：定期在 **Hold-out OOD 基准**（如训练用 GSM8K，测试用 MATH/TheoremQA）评测。若 `Train Reward ↑` 但 `OOD Pass@1 ↓`，即为分布偏移放大信号。
*   **缓解策略**：
    1.  **多样性正则化**：在目标函数加入 $-\beta_{div} \cdot \text{KL}(\pi_\theta(\cdot|x) \| \pi_{sft}(\cdot|x))$ 的变体，或显式最大化输出熵。
    2.  **课程学习与数据混合**：训练池中强制保留 20%~30% SFT 原始数据（Replay Buffer），防止灾难性遗忘。
    3.  **分布鲁棒优化 (DRO)**：最小化最坏子群风险 $\max_{g \in \mathcal{G}} \mathbb{E}_{x \sim D_g}[L(x)]$，其中 $\mathcal{G}$ 为题型簇。

### 6.5 评测污染与指标失真：Pass@k 与基准泄露的统计陷阱

RLVR 迭代决策高度依赖评测指标，但常用指标在统计学上极易误导：

1.  **Pass@k 与 Majority Voting 的显著性陷阱**：
    *   Pass@k 随 $k$ 增长单调上升，**不具备模型间比较的判别力**。两模型 Pass@1 差 5%，Pass@64 可能仅差 1%。
    *   Majority Voting (Maj@N) 依赖于错误独立性假设。RL 训练往往使模型在同类错误上高度相关（模式坍缩），导致 Maj@N 收益远低于理论值 $\approx 1 - (1-p)^N$。
    *   **规范做法**：报告 **Pass@1 及其 95% 置信区间**（Bootstrap 重采样 1000 次）；仅在 Pass@1 无显著差异时辅以 Maj@N；**禁止**以 Pass@k (k>1) 作为模型选择/早停依据。

2.  **基准测试集泄露对迭代决策的误导**：
    *   热门基准（GSM8K, MATH, HumanEval, MBPP）极大概率已污染预训练语料或 SFT 数据。RL 阶段在污染集上“刷分”极易，但泛化能力为零。
    *   **反直觉现象**：在污染基准上 Reward 持续上升，而在 **全新构建的 Hold-out 测试集**（如近期竞赛题、私有企业数据、合成变体）上性能下降。若仅盯着公开基准迭代，会选出严重 Overfitting 的检查点。
    *   **工程强制要求**：建立 **“影子评测集”**——完全不可见于训练流程、定期更新、仅用于 Checkpoint 选择的私有评测集。所有超参搜索、早停、模型融合决策**仅**基于影子集指标，公开基准仅作最终报告参考。

---

**本节小结**：RL 训练的成败不在算法细节，而在于对**分布尾部风险的工程化管控**。Reward Hacking 需分层防御而非单一补丁；KL 与 Entropy 是探索能力的生命线，需可视化监控而非事后复盘；Critic 与 Actor 的梯度博弈决定了训练稳定性上限；OOD 泛化与评测污染则是决定模型能否走出实验室的关键。下一节将展望这些坑位之外的前沿方向：通用自我改进的可能路径。

## 7. 前沿进展与开放问题：走向通用自我改进

上一节聚焦于工程层面的“避坑”，本节转向方法论层面的“破局”。RLHF/RLVR 的现有范式本质上是**静态对齐**：在固定数据分布上优化代理奖励。通用自我改进要求模型具备在分布外生成高质量训练信号、自主规划推理路径、并在多目标约束下动态平衡能力的能力。这不仅是算法迭代，更是范式从“外部监督”向“内驱进化”的跃迁。

### 过程监督与搜索的融合：信用分配与 MCTS 回归

结果监督（ORM）仅在终态给出标量奖励，面对长链式推理存在严重的**信用分配**稀疏性问题：模型难以区分关键步骤与冗余步骤，易陷入“奖励黑客”式的模式匹配。过程监督（PRM）试图在步级 $s_t$ 给予奖励 $r_t$，但引入了新的难题：步级标注成本高、一致性难保证、且步级奖励的最优性不保证轨迹级最优（即局部最优 $\not\Rightarrow$ 全局最优）。

前沿方向是**PRM 与 Monte Carlo Tree Search (MCTS) 的深度融合**，实质是 AlphaZero 范式在语言空间的回归。核心回路为：
1.  **策略先验** $P(s_{t+1}|s_t)$ 由 LLM 提供；
2.  **价值函数** $V(s_t)$ 由 PRM 或 Critic 估计；
3.  **MCTS 搜索** 在 Token 树上展开，利用 PUCT 公式平衡探索与利用：
    $$ Q(s_t, a) \leftarrow \frac{1}{N(s_t, a)} \sum_{i} V(s_T^{(i)}) + c_{puct} P(a|s_t) \frac{\sqrt{N(s_t)}}{1 + N(s_t, a)} $$
4.  **搜索产出的高质量轨迹** 反哺策略与价值网络迭代。

这种“显式搜索 + 隐式直觉”的双系统架构，将推理能力从参数记忆剥离为**可计算、可验证、可扩展**的搜索过程。关键瓶颈在于语言空间的分支因子极大，标准 MCTS 计算量不可承受。当前突破点包括：基于 PRM 的**启发式剪枝**、将 MCTS 近似为**迭代式 Best-of-N 采样 + 步级重排序**、以及**思维链压缩**以降低树深。OpenAI o1 系列的推理范式可视为该方向的工程化落地：用大量推理时计算换取训练时数据效率。

### 在线偏好学习与迭代优化：打破静态数据瓶颈

静态偏好数据集（如 HH-RLHF, UltraFeedback）天然存在**分布偏移**上界：策略 $\pi_\theta$ 优化至数据分布 $D_{pref}$ 之外时，奖励模型 $r_\phi$ 失真，导致过优化。在线偏好学习让模型**自我生成偏好对**并迭代更新，形成数据飞轮。

*   **Self-Rewarding LM (2024)**：模型同时扮演 Actor 与 Judge，对自生成响应打分构建偏好对，再用 DPO/KTO 优化。核心假设是模型判断能力随生成能力同步提升。
*   **Iterative DPO / Online DPO**：每轮用当前策略采样 $y_1, y_2 \sim \pi_{\theta_k}$，由人类或强 Judge 标注偏好，构建 $D_{k+1}$ 训练 $\pi_{\theta_{k+1}}$。

理论层面，这属于**在线镜像下降**框架。设 $\pi^*$ 为最优策略，$\pi_k$ 为第 $k$ 轮策略，偏好数据分布偏移由 **KL 散度累积** 表征：
$$ D_{KL}(\pi^* \| \pi_{k+1}) \le D_{KL}(\pi^* \| \pi_k) - \eta \mathbb{E}_{x \sim D} \left[ \mathbb{E}_{y_w \sim \pi_k, y_l \sim \pi_k} [\log \sigma(r(x, y_w) - r(x, y_l))] \right] + \epsilon_{shift} $$
其中 $\epsilon_{shift}$ 取决于 Judge 与真实偏好的一致性、以及策略漂移速度。开放问题在于：**何时停止迭代？** 当 Judge 即将被优化的策略取代时，评估基准随之漂移，形成“自我欺骗”闭环。引入**锚定模型**（Anchor Model）或**外部不变基准**作为裁判的裁判，是当前缓解分布偏移的主流工程手段，但缺乏理论收敛保证。

### 多目标对齐与帕累托前沿：向量化奖励与条件式策略

单一标量奖励 $r = w_1 r_{help} + w_2 r_{safe} + w_3 r_{reason}$ 强制预设权重 $w$，无法适应部署时动态变化的偏好，且易导致**奖励挤压**（Reward Squeezing）：提升 Safety 必然损伤 Helpfulness。多目标强化学习（MORL）将奖励向量化 $\mathbf{r} = (r_1, ..., r_m)$，目标转为求解**帕累托前沿** $\mathcal{P}$ 上的策略集 $\{\pi_\theta^\mathbf{w} | \mathbf{w} \in \Delta^{m-1}\}$。

两条主流技术路线：
1.  **条件式策略（Conditional Policy / Control Tokens）**：在输入前拼接权重向量 $\mathbf{w}$ 或离散控制 Token，训练单一模型覆盖整个前沿。损失函数为加权和 $\mathcal{L} = \mathbb{E}_{\mathbf{w} \sim p(\mathbf{w})} [ \mathcal{L}_{RL}(\pi_\theta(\cdot|\mathbf{w}), \mathbf{w}^\top \mathbf{r}) ]$。推理时动态注入 $\mathbf{w}$ 实现零样本权衡。挑战在于**前沿凸性假设**往往不成立（语言任务前沿常非凸），线性标量化会遗漏凹陷区域的最优解。
2.  **向量化 Q 函数 / 多头 Critic**：显式建模 $\mathbf{Q}(s, a) \in \mathbb{R}^m$，策略梯度为 $\nabla_\theta J = \mathbb{E} [ \nabla_\theta \log \pi_\theta(a|s) \cdot \mathbf{w}^\top \mathbf{Q}(s, a) ]$。配合**超网络**或**Pareto MTL**梯度手术解决目标冲突。

工程上，**Steering Vectors**（推理时激活向量干预）提供了免训练的轻量替代：预先计算各目标方向的激活差 $\Delta \mathbf{h}_{safe}, \Delta \mathbf{h}_{help}$，推理时按需线性组合注入残差流。但这本质是线性近似，难以处理目标间强非线性耦合（如复杂推理中的 Safety 约束）。

### 世界模型与规划：System 1 与 System 2 的统一

RLVR 在可验证环境（代码、数学）有效，因环境提供了完美的**世界模型**（执行器、证明器）。通用自我改进要求模型在**无外部验证器的开放域**内化环境动力学 $p(s_{t+1}|s_t, a_t)$ 与奖励函数 $r(s_t, a_t)$。

这指向 **Dreamer / MuZero 范式在 LLM 上的迁移**：
*   **潜在动力学模型** 在 Token 空间或压缩潜空间预测下一状态；
*   **策略在想象轨迹上规划**，通过回溯梯度优化；
*   **价值函数** 估计长期回报，指导 MCTS 或直接贪婪解码。

关键难点：语言状态空间离散、高维、语义稀疏，传统重构损失（如 MSE）无法捕捉语义等价类。前沿工作探索**语义不变的潜在空间**（如通过自编码器或对比学习压缩）、以及**基于一致性的内在奖励**（Self-Consistency as Intrinsic Reward）驱动探索。若能攻克，模型将具备“心理模拟”能力：在生成前预演多条推理路径，预判错误并修正，实现真正的 **System 2 显式推理** 与 **System 1 隐式直觉** 的统一——直觉提出候选，规划验证筛选，二者共享同一参数体系，通过蒸馏相互迁移。

### 理论开放问题：离线 RL 边界、样本复杂度与收敛率

工程跑通不等于原理通透。三个核心理论缺口制约着可扩展性：

1.  **离线 RL 理论在 LLM 偏好数据上的适用边界**：经典离线 RL（CQL, IQL, TD3+BC）假设数据覆盖足够、行为策略已知。LLM 偏好数据是**稀疏、偏态、多源混合**的比较数据，而非 $(s,a,r,s')$ 元组。DPO/IPO 的理论推导依赖于 **Bradley-Terry 模型假设** 及 **最优策略在数据支持集内**。当偏好数据由弱模型生成、或存在循环偏好（Non-transitivity）时，理论保证失效。需要建立**比较反馈下的悲观值迭代**理论，量化数据覆盖系数 $\kappa$ 与策略性能差距的关系。

2.  **策略优化的样本复杂度下界**：在 Tabular MDP 中，找到 $\epsilon$-最优策略需 $\Omega(|\mathcal{S}||\mathcal{A}|/\epsilon^2)$ 样本。LLM 状态空间指数级大，但具备极强结构先验。问题转化为：**在 Transformer 参数化策略类 $\Pi_\Theta$ 上，利用预训练先验 $P_{pre}$，达到 $\epsilon$ 对齐误差所需的偏好对数量下界？** 这关乎数据采购与合成的投入产出比。现有 PAC-RLHF 分析多假设线性函数逼近，与 Transformer 非线性表达力有鸿沟。

3.  **KL 正则化下的最优收敛率**：RLHF 目标 $\max_\pi \mathbb{E}_\pi[r] - \beta D_{KL}(\pi \| \pi_{ref})$ 引入 KL 惩罚保证训练稳定，但改变了最优解：$\pi^*(a|s) \propto \pi_{ref}(a|s) \exp(r(s,a)/\beta)$。当 $\beta \to 0$ 退化为标准 RL，收敛率受限于奖励方差；当 $\beta \to \infty$ 退化为 SFT，无法超越参考模型。**自适应 $\beta$ 调度、或基于信任域的精确约束（如 TRPO/PPO 的理论对应物）在语言策略空间的非渐近收敛行为，仍缺乏严格表征。**

---

**本节小结**：通用自我改进的路径不再是单一算法的迭代，而是**过程监督+搜索、在线飞轮、多目标帕累托、世界模型规划**四大支柱的系统性集成。每个支柱背后都悬而未决的理论鸿沟：信用分配的数学本质、分布偏移的可控界、向量奖励的几何结构、离散语言空间的规划复杂度。下一节将提供从这些前沿问题切入、通往生产级代码库的具体学习路线与复现指南。

## 8. 延伸学习路线：从论文到生产级代码库

### 经典论文必读清单

理论基石从策略梯度的收敛性证明出发。Schulman 等人 2017 年的 PPO 原论文确立了裁剪目标与 KL 惩罚的工程范式，是后续所有变体的共同分母。2022 年 InstructGPT（RLHF）展示了奖励模型建模与三阶段流水线的工业化可行性，将偏好对齐从学术实验推向产品级部署。2023 年 DPO 通过隐式奖励建模绕过 RM 训练，用分类损失直接优化策略，揭示了 RLHF 目标的对偶结构，成为资源受限团队的首选基线。同年 Constitutional AI 引入 AI 反馈（RLAIF），用原则驱动合成偏好数据，缓解了人工标注瓶颈。2024 年 GRPO 取消 Critic 网络，采用组内相对奖励归一化，大幅降低显存占用与通信开销，成为大规模推理模型训练的主流选择。DeepSeek-R1 技术报告（2025）则将 RLVR 落地为可复现的工程体系：冷启动 SFT、纯 RL 推理涌现、拒绝采样迭代、全场景 RL 对齐，验证了“可验证奖励 + 大规模 RL”路线的规模化收益。PRM 与 MCTS 相关工作（如 2023 年 Process-supervised Reward Models、2024 年 MCTS-guided Decoding）则为过程监督与测试时计算扩展提供了理论锚点，阅读时需重点关注信用分配的粒度与搜索宽度对策略熵的压制效应。

### 核心代码库实战路径

代码库的选择应匹配团队的算力拓扑与工程成熟度。LLaMA-Factory 以统一的 YAML 配置覆盖 SFT、DPO、PPO、KTO 等全谱系，内置 LoRA/QLoRA 与 DeepSpeed ZeRO-3，适合单机多卡或小规模集群快速验证想法。TRL（HuggingFace）紧贴 Transformers 生态，提供 `PPOTrainer`、`DPOTrainer` 与 `SFTTrainer` 的高层封装，便于在现有 HF 工作流中插入自定义回调与数据预处理。OpenRLHF 采用 Ray 编排 Actor（Rollout/Inference）、Critic、Reward、Reference 四类 Worker，模块解耦彻底，支持混合并行策略与异步 Rollout，是从 0 理解生产级流水线架构的最佳教材。verl（ByteDance）在 3D 并行（数据/张量/流水线）与序列并行上做了深度融合，针对万卡集群的通信重叠与内存碎片整理有大量工程积累，适合追求极致吞吐的大规模预训练级 RL。DeepSpeed-Chat 早期确立了 ZeRO-Offload 与 Hybrid Engine 的范式，虽维护频率降低，但其显存分层卸载逻辑仍具参考价值。建议按“LLaMA-Factory 跑通流程 → TRL 定制 Loss → OpenRLHF 重构流水线 → verl 迁移大规模”的阶梯推进，避免初期陷入分布式调试泥潭。

### 关键工程模块自研建议

成熟框架往往在通用性与性能间妥协，核心模块自研是突破瓶颈的必经之路。Reward Server 应剥离为独立微服务，支持批量打分、流式返回与多奖励头聚合（如格式奖励 + 正确性奖励 + 安全奖励），协议层推荐 gRPC + Protocol Buffers 以压缩序列化开销。异步 Rollout 引擎基于 vLLM 或 SGLang 构建，利用 PagedAttention 与连续批处理实现推理吞吐最大化；关键在于设计“生成-计算奖励-构造训练批次”的流水线并行，隐藏推理延迟，需自研 Request Scheduler 以平衡显存占用与 KV Cache 复用率。KL 控制器不应仅依赖固定系数，建议实现自适应 PID 调度：监控 `kl_div` 与 `entropy` 的滑动窗口均值，动态调整 $\beta$ 使策略保持在信任域边界，防止早期崩溃或后期停滞。分布式 Checkpoint 需对齐 Megatron-LM 的分片存储格式，配合 `torch.distributed.checkpoint` 实现异步保存与增量恢复，故障恢复目标 RTO < 10 分钟，需定期演练“节点失联 → 重调度 → 状态恢复 → 训练继续”的全链路演练。

### 复现基准与评测体系

基准选择需覆盖能力维度与防污染需求。数学推理以 GSM8K（小学数学）与 MATH（竞赛数学）为标准，前者验证基础链式思维，后者考验多步规划与符号运算；代码生成用 HumanEval（函数级）与 MBPP（基础编程），补充 LiveCodeBench（持续更新的竞赛题）规避训练集污染。指令遵循采用 IFEval（可验证约束），量化模型对格式、长度、关键词等硬性要求的执行力。偏好对齐参考 MT-Bench（多轮对话）与 AlpacaEval 2.0（LCM Win Rate），二者均引入强模型作为裁判，相关性优于单轮打分。复现时务必固定随机种子、Tokenizer 版本、生成超参（temperature=0.6, top_p=0.95 等），并在报告中记录完整的硬件型号、并行策略、训练时长与显存峰值，确保结果可比。

### 社区跟踪策略

前沿迭代周期以月计，信息源需分级过滤。顶会（ICML/NeurIPS/ICLR）的 Alignment Workshop 与 RL Workshop 是理论突破的首发地，重点关注 Oral/Spotlight 论文的补充材料与作者推文。HuggingFace Open LLM Leaderboard（及其后继版本）提供标准化评测快照，适合横向对比基座模型与对齐策略的边际收益。核心公司技术博客——DeepSeek、OpenAI、Anthropic、Google DeepMind、Meta FAIR——常在论文发布前后披露工程细节（如数据合成管线、超参扫描曲线、故障案例复盘），信息密度远超论文正文。建议建立私有 RSS 聚合器，订阅 ArXiv `cs.LG` `cs.CL` 新增、上述博客 RSS、关键 GitHub Repo 的 Release 与 Discussion，每周留出固定时间精读 2-3 篇核心更新，而非被动刷屏。
