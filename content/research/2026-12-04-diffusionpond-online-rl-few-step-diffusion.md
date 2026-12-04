---
title: DiffusionPOND：用分布匹配把在线 RL 直接做在 few-step 扩散模型上
date: '2026-12-04'
summary: >-
  DiffusionPOND 抛弃预训练教师、奖励梯度与显式策略似然，仅用黑箱奖励对 EMA 参考策略的 rollout
  排序构建正负分布，再通过混合分布匹配实现“正向吸引 + 负向对比”的单一生成器目标，在 4 NFE 下跨图像、视频、音视频联合生成与自回归模型取得 SOTA
  级收益，揭示了 few-step 生成模型 RL 后训练的新范式。
tags:
  - 扩散模型
  - 强化学习
  - 分布匹配
  - Few-step生成
  - 在线RL
generated: true
model: 'nvidia/nemotron-3-ultra-550b-a55b:free'
sources:
  - 'n': 1
    title: >-
      DiffusionPOND: Scalable and Online Reinforcement Learning for Few-step
      Diffusion Models
    url: 'https://arxiv.org/abs/2612.03900'
---

## 问题

多步扩散模型的强化学习（RL）面临两大结构性痛点。首先，DDPO、Flow-GRPO、DiffusionNFT 等方法每次 rollout 需要数十步去噪，采样成本极高；其次，若先在多步模型上做 RL 再蒸馏到 few-step 生成器，蒸馏过程会显著侵蚀 RL 带来的奖励增益（材料 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Table 3 显示 PickScore 下降 3.6%、ImageReward 下降 9.1%）。直接在 few-step 生成器上做 RL 理论上能同时解决成本与奖励衰减，但现有 few-step RL 方法仍存在三类强依赖：预训练教师正则（DMDR、TDM-R1、RTDMD、DIDR）、奖励梯度或代理奖励回传（DMDR 用 ReFL、RTDMD 直接微分奖励、LaSRO 与 TDM-R1 学习代理）、以及显式策略似然或密度比优化（RTDMD、RLCM、PSO、FestDPO）<sup>[[1]](https://arxiv.org/abs/2612.03900)</sup>。这些依赖限制了方法在不同蒸馏目标（如 DMD、MeanFlow、sCM、轨迹回归）间的迁移，也引入了额外的工程复杂度与不稳定性。核心问题是：**能否仅凭黑箱标量奖励，在线地、无教师地、无梯度回传地，直接优化 few-step 生成器的输出分布？**

## 核心思路

DiffusionPOND 将在线 RL 重新表述为**策略输出分布的迭代传输**：把生成器的分布不断向高奖励区域推。关键洞见是，分布匹配蒸馏（DMD）的目标分布不必来自固定教师，完全可以由**当前策略自身的高奖励 rollout** 构建。具体做法：

1. **EMA 参考策略采样**：维护一个指数移动平均（EMA）的参考生成器 $\pi_{\text{ref}}$，每轮对每个条件采样 $K$ 个候选输出。
2. **黑箱奖励分箱**：用黑箱奖励 $r(x)$ 对候选排序，取 Top-$k^+$ 构建正分布 $\mathcal{D}^+$，Bottom-$k^-$ 构建负分布 $\mathcal{D}^-$。两者期望奖励分别不低于、不高于采样策略期望（Prop. D.1）<sup>[[1]](https://arxiv.org/abs/2612.03900)</sup>。
3. **辅助评论家估分**：训练正评论家 $s_{\phi^+}$ 拟合 $\mathcal{D}^+$ 的分数，混合评论家 $s_{\phi^m}$ 拟合在线分布 $\pi_\theta$ 与 $\mathcal{D}^-$ 的混合 $\mathcal{D}^m = (1-\lambda)\pi_\theta + \lambda\mathcal{D}^-$ 的分数。
4. **单一生成器目标**：最小化混合分布到正分布的逆 KL 散度 $\mathcal{L}_{\text{DMD}}(\pi_\theta \| \mathcal{D}^+)$，等价于让生成器同时受到“在线→正”的吸引与“负→正”的对比推力。梯度分解为：
   $$
   \nabla_\theta \mathcal{L} \propto \mathbb{E}_{x\sim\pi_\theta}\big[ (1-\alpha(x))(s_{\phi^+}(x)-s_{\phi^m}(x)) \nabla_\theta \log \pi_\theta(x) \big]
   $$
   其中 $\alpha(x)$ 为局部负样本占比。$\lambda=0$ 退化为纯正向吸引；$\lambda\to1$ 趋近纯对比 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup>。

整个过程**不需要预训练教师、不需要奖励可微、不需要策略似然、不需要速度场假设**，仅依赖黑箱奖励与分数匹配，天然兼容任意 few-step 蒸馏范式（rCM、AnyFlow、SMD、MeanFlow 等）与自回归 Stage-2 模型。

## 方法细节

### 3.1 问题建立与分布构建

设 few-step 生成器 $\pi_\theta(x|c,\epsilon)$ 由条件 $c$ 与噪声 $\epsilon$ 确定性产出 $x$。每轮训练：
- 从 EMA 参考策略 $\pi_{\bar\theta}$（初始化为 $\pi_\theta$，每轮软更新 $\bar\theta \leftarrow \beta\bar\theta + (1-\beta)\theta$，$\beta=0.995$）采样 $K$ 个候选 $\{x_i\}_{i=1}^K$。
- 计算黑箱奖励 $r_i = r(x_i)$，选取 Top-$k^+$ 与 Bottom-$k^-$ 分别形成经验分布 $\hat{\mathcal{D}}^+,\hat{\mathcal{D}}^-$。
- 同步从当前在线策略 $\pi_\theta$ 采样一批 $\{x_j^{\text{on}}\}$ 作为在线分布 $\hat{\pi}_\theta$。

混合目标分布为 $\mathcal{D}^m = (1-\lambda)\pi_\theta + \lambda\mathcal{D}^-$，$\lambda\in$ 控制对比强度。

### 3.2 评论家训练与分数匹配

沿用 DMD 的噪声注入与分数回归机制。对干净样本 $x_0$，采样独立噪声 $\epsilon,\epsilon'$，构造噪声样本 $x_t = \alpha_t x_0 + \sigma_t \epsilon$（线性路径，$\alpha_t=t,\sigma_t=1-t$）<sup>[[1]](https://arxiv.org/abs/2612.03900)</sup>。评论家 $s_\phi(x_t,t)$ 以去噪分数匹配目标训练：
$$
\mathcal{L}_{\text{critic}}(\phi) = \mathbb{E}_{x_0\sim\mathcal{D},t,\epsilon}\Big\| s_\phi(x_t,t) - \frac{x_0 - x_t}{\sigma_t^2} \Big\|^2 \tag{7}
$$
分别在 $\hat{\mathcal{D}}^+$ 上训练正评论家 $\phi^+$，在 $\hat{\mathcal{D}}^m$ 上训练混合评论家 $\phi^m$。最优评论家分别估计 $\nabla_{x_t}\log p_{\mathcal{D}^+}(x_t)$ 与 $\nabla_{x_t}\log p_{\mathcal{D}^m}(x_t)$。

### 3.3 生成器更新：混合分布匹配

冻结评论家，从在线策略重放 rollout $x_0\sim\pi_\theta$（附带梯度），重噪声得到 $x_t$，查询两评论家得分，构造 DMD 代理损失：
$$
\mathcal{L}_{\text{gen}}(\theta) = \mathbb{E}_{x_0\sim\pi_\theta,t,\epsilon}\Big\| \underbrace{s_{\phi^m}(x_t,t)}_{\text{stop-grad}} - \underbrace{s_{\phi^+}(x_t,t)}_{\text{stop-grad}} \Big\|^2 \tag{12}
$$
等价于最小化 $\text{KL}(\mathcal{D}^m \| \mathcal{D}^+)$。实现上对停止梯度项做归一化，并用“反向模拟”截断生成器反向传播深度以节省显存 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup>。

### 3.4 梯度分解：吸引与对比

记混合分数 $s_{\phi^m} = (1-\alpha)s_{\phi^\theta} + \alpha s_{\phi^-}$，$\alpha$ 为局部负样本密度。生成器下降方向可写为：
$$
\Delta \propto (1-\alpha)(s_{\phi^+} - s_{\phi^\theta}) + \alpha(s_{\phi^+} - s_{\phi^-}) \tag{13}
$$
第一项是在线→正的吸引，第二项是负→正的对比。$\lambda$ 调节 $\alpha$ 的期望，从而平衡两者。

### 3.5 工程细节

- **评论家-生成器更新比 4:1**：每轮生成器更新前对两评论家各做 4 步梯度下降，保持评论家校准 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup>。
- **在线 rollout 重放**：生成器更新复用采样阶段的在线 rollout，仅重噪声，不重新生成，提升数据效率。
- **随机步重噪声**：对 $T$ 步调度，最后一步重放固定 $t=T$；随机步重放从 $[0,T]$ 均匀采样 $t$。实验显著提升运动质量（MQ）与视觉质量（VQ）<sup>[[1]](https://arxiv.org/abs/2612.03900)</sup>。
- **LoRA 微调**：所有实验冻结骨干，仅训练秩 32、缩放 1.0 的 LoRA 适配器。

## 证据与结果

### 文生图（SD3.5-M-Turbo, NFE=4）
- **单奖励优化**：GenEval、OCR、PickScore 均超越 RTDMD、TDM-R1、MeanFlowNFT 等 few-step 基线 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Table 1。
- **联合奖励优化**：在 GenEval、OCR、PickScore、CLIPScore、HPSv2.1、Aesthetic、ImageReward 七指标中，DiffusionPOND 在六项领先 few-step 基线，且在五项指标上跻身“多步 40 NFE 基线前二”<sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Table 2。
- **计算效率**：每生成器更新步用的候选样本比多步 RL 基线均值少 66.4%，算上评论家训练样本仍少 12.5% <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Table 2。
- **蒸馏后 RL 优于 RL 后蒸馏**：Table 3 证实直接强化 4-step 初始化比“40-step RL → DMD2 蒸馏”分别提升 PickScore 7.0%、ImageReward 156% <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup>。

### 文生视频（Wan2.1-T2V-1.3B, NFE=4）
- **VBench 总分 84.25**，超越所有多步（ReFL 82.82、Flow-GRPO Fast 82.83、DiffusionNFT 77.81、DiffusionART 75.30）与 few-step（MeanFlowNFT 80.20）基线 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Table 4。
- **GPU 小时 764**，显著低于 DiffusionNFT（2682h）、DiffusionART（1113h）、MeanFlowNFT（1643h），接近 Flow-GRPO Fast（704h）<sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Table 4。
- **稳定性**：多步基线 DiffusionNFT 与 DiffusionART 随步数增加奖励反而下降（后者甚至奖励黑客导致视频近乎静止），DiffusionPOND 单调提升 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Fig. 3, Table 5。
- **跨蒸馏范式泛化**：在 rCM（sCM+DMD）、AnyFlow（MeanFlow+DMD）、SMD（轨迹回归）三种 4-step 初始化上，1000 步更新后测试奖励均显著提升 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Table 6。

### 规模扩展
- **Wan2.1-14B (NFE=4)**：Gemini 3.8 Flash 配对评测显示，相对 4-step 初始化提升 20.1%，相对 50-step 基座提升 10.9%，在提示对齐、结构/时序连贯、视觉自然度四维度全面胜出 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Table 7, Fig. 4。
- **MiniMax-H3-33B 联合音视频 (NFE=6)**：从 Pika 初始化出发，400 步更新后在 60 条社区提示上，VA-Judger 视频分 0.8005、PAM 音频分 0.7475、Audiobox PQ 6.9419，均超越 LightX2V、HyperFlow、PDD、SMD T2VA、FastH3 v2 等开源同量级模型 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Table 9, Fig. 8。

### 自回归视频
- 直接强化 Causal-rCM Stage-2 模型（chunk=3/1），联合奖励、MQ、TA、VQ 均提升，规避了 Stage-1 多步自回归模型的严重曝光偏差 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Sec. 4.4, Fig. 9。

### 消融实验关键发现
| 超参数 | 关键结论 |
|--------|----------|
| 候选池 $K$ | 较大池（$K=8$）收益更高，边际递减 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Fig. 10 |
| Top-$k^+$/Bottom-$k^-$ | 图像任务 Top-$k^+>1$ 有益，视频任务 $k^+=1$ 最佳；负侧 $k^->1$ 普遍有害 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Fig. 11 |
| Rollout 步数 | **训练时用 1/2 步、推理固定 4 步**反而比 4 步 rollout 奖励更高、训练更快 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Fig. 12 |
| 固定教师锚点 | 加入冻结教师 DMD 项早期收敛快，但最终上限低于纯在线目标，确认教师非必要 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Fig. 13 |
| EMA 衰减 $\beta$ | $\beta=0.995$ 最稳；$\beta=1$（纯在线）与小衰减不稳；$\beta=0.9$ 收敛慢 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Fig. 14 |
| 混合权重 $\lambda$ | $\lambda=0$ 收敛慢；$\lambda=1$ 快但不稳；$\lambda=0.5$ 平衡最佳 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Fig. 15 |

## 我们的看法

### 方法成立的前提
1. **黑箱奖励具有足够判别力**：材料 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> 指出 GenEval 等离散奖励在 62.7% 候选对上打平，导致有效排序样本稀缺，可能解释 GenEval 指标上未超越多步基线。连续奖励（PickScore、CLIPScore、VideoReward 等）几乎无打平，排序可靠。若奖励噪声大或稀疏，正负分布构建将失效。
2. **EMA 参考策略滞后于在线策略但不至于过时**：$\beta=0.995$ 在 1.3B/14B/33B 实验中稳健，但论文未详述不同模型规模、数据量级下的最优 $\beta$ 缩放规律。若在线策略崩溃（如模式坍缩），EMA 目标分布会继承崩溃模式，缺乏外部教师作为“安全锚”可能加剧灾难性遗忘。
3. **评论家容量足以拟合混合分布分数**：两评论家均从生成器 LoRA 初始化，共享骨干容量。当 $\lambda$ 较大、负分布与在线分布差异大时，混合分布可能呈现多模态，单一评论家能否充分拟合其分数场存疑（论文未详述评论家架构是否扩容）。

### 可能失效的场景
- **奖励可微且梯度质量高时**：直接回传奖励梯度（如 ReFL、DPOK）理论上样本效率更高，DiffusionPOND 的分数匹配引入了额外近似误差。
- **极低 NFE（1-step）且分布多模态严重**：混合分布匹配隐含假设正分布与混合分布在噪声空间可通过分数匹配对齐，1-step 生成器的输出分布可能过于尖锐，导致评论家训练不稳定（论文最低实验为 2-step rollout、4-step 推理）。
- **离线 RL / 固定数据集场景**：方法本质是在线采样-更新循环，EMA 目标分布依赖持续的新 rollout。若转离线，正负分布固定，退化为带对比的 DMD，失去“在线传输”的动态优势。

### 与已有工作的关系
- **DMD 系列（DMD、DMD2、TwinFlow）**：提供了“分数匹配代替似然匹配”的技术底座，DiffusionPOND 将目标分布从固定教师替换为在线构建的正分布，实现了从蒸馏到 RL 的范式迁移。
- **Flow-GRPO / DiffusionNFT / DiffusionART**：后三者均需速度场假设或转移似然，限制在 flow-matching 或特定蒸馏目标上。DiffusionPOND 仅需生成器可微、可采样，适用性显著更广（rCM、AnyFlow、SMD、自回归 Stage-2 均有效）。
- **TDM-R1 / RTDMD / DMDR**：保留了教师正则、奖励梯度或代理奖励，工程复杂度高且耦合特定蒸馏方式。DiffusionPOND 的“纯黑箱 + 单一目标”在实证上以更低计算量取得了更优或持平结果。
- **RLCM / PSO / FestDPO**：依赖显式策略似然或密度比，难以直接用于确定性 few-step 生成器。DiffusionPOND 通过分数匹配绕开似然计算，理论更简洁。

### 值得追问的问题
1. **正负分布的“硬选择”是否最优？** 材料 <sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> 采用 Top-$k^+$/Bottom-$k^-$ 硬阈值，丢弃中间样本。软加权（如按奖励指数加权）能否利用更多样本、缓解离散奖励打平问题？
2. **评论家是否需要正则化防止过拟合？** 正评论家仅见高奖励样本，混合评论家见在线+低奖励样本，两者分布差异大，若评论家容量过大可能过拟合导致分数估计偏移，进而误导生成器。论文未报告评论家训练/验证损失曲线。
3. **随机步重噪声的理论依据？** 实验显著优于最后一步重放，论文归因于“编辑全局构图而非局部细节”<sup>[[1]](https://arxiv.org/abs/2612.03900)</sup> Fig. 6，但缺乏从分数匹配视角的形式化解释（如不同时间步分数场对生成器梯度的贡献差异）。
4. **EMA 衰减与候选池大小的联合缩放定律？** 1.3B 视频实验用 $\beta=0.995, K=8$；33B 音视频实验未报告超参；14B 视频实验未报告 $K$。大模型、长上下文（81 帧）下最优超参是否迁移，直接影响复现成本。
5. **能否统一处理“奖励模型本身的不确定性”？** 当前框架视奖励为确标量。若引入奖励集成或贝叶斯奖励模型，正负分布构建可纳入不确定性（如仅选奖励均值高且方差低的样本入正），可能进一步提升鲁棒性。

---

**一句话总结**：DiffusionPOND 证明了“少步生成器的 RL 后训练不需要教师、不需要奖励梯度、不需要似然”，仅凭黑箱奖励驱动的在线分布匹配即可在 4 NFE 下跨模态、跨规模、跨架构取得 SOTA 级收益，其吸引-对比梯度分解与随机步重放等工程洞察为后续工作提供了可复用的范式组件。
