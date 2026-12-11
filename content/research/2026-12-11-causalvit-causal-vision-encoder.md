---
title: 因果结构化视觉编码：在百万 Token 下用常数内存保留精细语义
date: '2026-12-11'
summary: >-
  CausalViT 通过 3:1 混合骨干网络（KDA+MoTA）在严格因果约束下实现百万级视觉 Token 的常数历史记忆编码，配合
  PatchSelector 与 D2S-OPD 实现 60%–75% Token 压缩且近无损，确立了长视频/长上下文视觉表征的可复用架构范式。
tags:
  - 视觉编码器
  - 因果注意力
  - 长视频理解
  - Token 压缩
  - 架构设计
generated: true
model: 'nvidia/nemotron-3-ultra-550b-a55b:free'
sources:
  - 'n': 1
    title: 'CausalViT: A Native Causal Vision Encoder at Million-Token Scale'
    url: 'https://arxiv.org/abs/2612.11463'
---

## 问题

多模态大语言模型（MLLM）向小时级视频、实时流与多轮智能体任务演进，使视觉感知成为核心瓶颈 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。现有视觉编码范式陷入两难：逐帧独立编码（如 SigLIP、Qwen2.5-VL 的视觉塔）丢弃时序动态，将长上下文推理压力全推给 LLM；全时空注意力（如 VideoMAE、DeepSeek Sparse Attention）虽恢复跨帧交互，却因二次方算力与显存随视频长度超线性增长，难以支撑百万 Token 规模与实时交互 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。

核心矛盾在于：**如何在保留精细空间语义的同时，以有界代价建模因果时序依赖？** 这要求编码器同时满足三点：帧内双向交互保证空间细节；跨帧严格因果（仅访问历史帧）适配流式与自回归场景；历史记忆随视频长度常数化，算力线性缩放。主流 ViT 与时空注意力架构均未在单一骨干中同时解决这三点。

## 核心思路

CausalViT 的答案是**原生因果混合骨干**：在同一编码器内，以 3:1 比例交替堆叠线性注意力块（Kimi Delta Attention, KDA）与帧注意力块，前者用固定大小循环状态压缩长程时序上下文，后者通过 Mixture-of-Time Attention (MoTA) 在有界近邻窗口内直接访问历史帧的局部空间细节。两者共享“帧内双向、跨帧因果”的统一归纳偏置，且 KDA 的循环状态与 MoTA 的 KV 缓存均与视频长度无关，实现常数历史记忆。

为进一步降低下游 LLM 的预填开销，CausalViT 引入 **PatchSelector**——一个仅依赖视觉特征的查询无关稀疏选择器，在编码器冻结前提下通过字幕似然奖励与 GRPO 训练，再配合稠密到稀疏的在策略蒸馏适配下游解码器。这种“编码器内因果建模 + 编码后查询无关压缩”的分离设计，使压缩表示可跨查询复用、跨解码器迁移。

## 方法细节

### 3:1 混合因果骨干

CausalViT 采用 24 层编码器，划分为 6 组，每组 **3 个 KDA 块 + 1 个 MoTA 块**（Figure 3 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>）。统一视觉路径处理图像与视频：原生分辨率补丁嵌入后，静态图像作为单帧序列进入；视频则在帧级强制因果——当前帧补丁双向全注意力，跨帧仅可见历史帧。

**KDA：通道级衰减的固定状态循环**  
Stage 1 继承 Gated DeltaNet (GDN) <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>，其逐头共享标量遗忘门。Stage 2 转为 KDA <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>，将标量门替换为**通道级衰减向量** $\boldsymbol{\gamma}_h \in \mathbb{R}^{d_k}$，使每个键通道在同一固定状态 $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$ 内学习独立保留时域。采用 Kimi Linear 的 key-first 约定，状态更新与读出为：

$$
\begin{aligned}
\mathbf{S}_t &= \mathbf{S}_{t-1} \odot \sigma(\boldsymbol{\gamma}_h) + \mathbf{k}_t \mathbf{v}_t^\top \odot \mathbf{g}_t \\
\mathbf{o}_t &= \mathbf{q}_t^\top \mathbf{S}_t
\end{aligned}
\tag{1}
$$

其中 $\mathbf{g}_t$ 为写入门。为实现**函数保持转换**，论文复制 GDN 所有预训练参数，并为每通道添加零初始化残差 $\Delta\boldsymbol{\gamma}_h$（偏置初始化为 $-\infty$ 使 $\sigma(\Delta\boldsymbol{\gamma}_h)=0$），使公式 (1) 在步零精确复现 GDN，随后 Stage 2 微调通道保留时域 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。

**MoTA：门控联合 Softmax 的有界历史分支**  
为补足 KDA 压缩状态丢失的精细局部细节，MoTA 将 MoDA 的跨源键值混合延伸至时间维。查询位置 $(t, i)$ 的候选集 $\mathcal{C}_{t,i}$ 包含：当前帧所有补丁（双向），以及前 $w$ 帧中以 $i$ 为中心的 $k \times k$ 空间邻域（严格因果，排除越界与不可用历史）<sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>：

$$
\mathcal{C}_{t,i} = \{(t, j) \mid j \in \text{frame } t\} \cup \{(t-\tau, j) \mid \tau \in [1,w],\, j \in \mathcal{N}_k(i)\}
\tag{3}
$$

注意力分数计算中，当前帧 logits 不调制，历史 logits 经**头共享、查询条件门** $g_{h}(\Delta t, \Delta p)$ 调制，随后对全候选集做**单次联合 Softmax** <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>：

$$
\alpha_{t,i \to \tau,j} = \frac{\exp\bigl(s_{t,i \to \tau,j} \cdot \mathbb{1}_{\tau=0} + s_{t,i \to \tau,j} \cdot g_h(\tau, j-i) \cdot \mathbb{1}_{\tau>0}\bigr)}{\sum_{(\tau',j') \in \mathcal{C}_{t,i}} \exp(\cdots)}
\tag{4}
$$

该联合 Softmax 可**精确分解**为帧内分支与历史分支，通过各自分支的 log-sum-exp 归一化合并（公式 5 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>），从而将稠密当前帧交给 FlashAttention，稀疏历史分支交给 **Halo-Shared TileLang 核**——每个查询瓦片共享一个 $2D$ 历史光环，将 K/V 加载量从朴素的 $k^2 w$ 降至 $k^2 + w$ 量级 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。实验设定 $k=7, w=4$，每查询最多 196 个历史候选，历史 KV 缓存常数为 $4 \times P$（$P$ 为每帧补丁数）<sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。

**连续时间编码**  
针对变帧率，编码帧索引 $t$、经过秒数 $\Delta t$、因果采样间隔 $\Delta \tau$（$t$ 处时间戳差），采用傅里叶与归一化对数特征，经仿射层投影加到帧内所有补丁嵌入上。仅依赖历史时间戳，严格因果；无时间戳（含静态图像）时时间通道置零，保留帧序特征 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。

### 两阶段视觉预训练

**Stage 1：20B 图文对建立空间与文本丰富语义**  
- 数据：中英混合网络图文、重标注、OCR 导向样本；SigLIP 2 打分并重标低分图像，最终 20B 对。  
- 输入：NaViT 式原生分辨率，每图像像素面积上限 $1024^2$（约 256–1024 补丁）<sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。  
- 初始化：直接从 Qwen3.5-0.8B-LM（3 GDN + 1 Attention）加载权重，显著加速视觉语义收敛 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。  
- 目标：全局池化视觉表征联合 **SigLIP**（成对 sigmoid 对齐）与 **SuperClass**（去重词表在线 IDF 平滑目标，强化判别性概念）<sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。  
- 优化：Muon + Moonlight RMS 缩放，峰值学习率 $2 \times 10^{-3}$；logit scale 上限 30 稳定几何 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。  
- 两阶段学习率衰减：先 ~12B 样本 $2 \times 10^{-3}$，再 ~9B 样本 $1 \times 10^{-3}$。

**Stage 2：5B 图文 + 100 万小时视频激活因果时序建模**  
- 激活三大时序扩展：GDN→KDA 函数保持转换、MoTA 有界历史分支、连续时间编码。  
- 数据：通用场景、文本密集、空间关系、科普数学、动作事件等标注字幕或 QA。  
- 监督：接入大规模 LLM（参数量未详述），通过视觉语言投影器做**多模态语言建模**，仅在目标响应 Token 上计算 NLL（公式 8 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>）。  
- 两阶段训练：对齐期冻结 Stage 1 骨干与 LLM，仅训练 KDA 衰减残差、MoTA 历史门、时间编码（学习率 $1 \times 10^{-4}$）；联合期全参数解冻（骨干 $5 \times 10^{-5}$，投影器 $1 \times 10^{-4}$，LLM $2 \times 10^{-5}$）<sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。训练后剥离 LLM，导出冻结 CausalViT 供下游迁移。

### PatchSelector 与解码器适配

**查询无关评分与分块 Top-K**  
冻结 CausalViT 输出空间合并后的特征 $\mathbf{F} = [\mathbf{f}_1,\dots,\mathbf{f}_N]$，每 Token 携带时空坐标。PatchSelector 提取**时序差分**（首帧用零向量）与**八邻域空间对比**，经共享投影后拼接 Token 特征、有效性标志，送入共享 MLP，再由三个预算头输出保留比率 $\rho \in \{0.25, 0.4, 0.6\}$ 对应的重要性分数 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>：

$$
\mathbf{s}^{(\rho)} = \text{Head}_\rho\bigl(\text{MLP}([\mathbf{f}_t; \Delta_t \mathbf{f}; \{\mathbf{f}_{t,\text{nbr}}\}; \mathbf{m}])\bigr)
\tag{10}
$$

推理时单次打分，**按时间分块**按长度比例分配配额，块内确定性 Top-K 选取，防止单一密集段耗尽预算 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。

**字幕似然奖励与 GRPO 训练**  
冻结投影器与字幕 LLM，对保留子集 $\tilde{\mathbf{F}}$ 计算目标 Token 负对数似然 $\mathcal{L}_{\text{cap}}$，引入**视觉加权质量** $Q_{\text{vis}}$：以全特征、空特征为基线归一化，并按“移除视觉输入后损失增量”加权字幕 Token，聚焦视觉落地词汇（公式 12–13 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>）。**质量门控预算奖励** $R_{\text{bud}}$ 以 Hermite 平滑门耦合质量区间与预算容忍区间，要求二者同时高分（公式 14 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>）。最终奖励 $R = Q_{\text{vis}} \cdot R_{\text{bud}}$。

训练采用**分块校准 Bernoulli 策略**：块内分数标准化后加可微偏置校准平均保留率至目标配额（公式 15 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>）。每视频每预算采样一组候选掩码，组内相对归一化（GRPO）更新选择器参数 $\theta_{\text{sel}}$，骨干、投影器、LLM 全程冻结 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。

**稠密到稀疏在策略蒸馏 (D2S-OPD)**  
教师/学生同初始化自下游 LLM 检查点。学生在选中 Token $\tilde{\mathbf{F}}$ 上生成回滚 $\mathbf{y}$，教师在全 Token $\mathbf{F}$ 上评估相同前缀，按 Token 顺序对齐响应位置，最小化**全词表反向 KL**（公式 17 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>）。仅更新学生骨干参数，实现解码器对压缩输入的适配 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。

## 证据与结果

**图像检索与理解（Stage 1）**  
零样本图文检索（Flickr30K、COCO、XM3600 中英）超越 SigLIP/SigLIP 2；下游图像理解基准平均 **+3.40 分** 领先主流视觉编码器 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。

**冻结编码器长视频（Stage 2）**  
在 VideoMME、LongVideoBench 等长视频基准上，冻结 CausalViT 配合下游 LLM 显著优于同规模主流编码器，验证因果时序建模在小时级视频上的迁移性 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。

**Token 压缩与推理加速**  
- Qwen3.5-0.8B-LM：PatchSelector **移除 75% Token**，均值下降仅 **0.38 分**；  
- Qwen3.5-4B + D2S-OPD：**移除 60% Token**，均值下降 **0.22 分**；  
- 256K 上下文下 LLM 预填 **2.23× 加速** <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。

**单层扩展性对比**  
4M Token 下 KDA 前向延迟 ~0.8 s、峰显存 ~12 GiB；对比实现的 DeepSeek Sparse Attention (DSA) 延迟 ~45 s、显存 ~120 GiB，延迟比 **56×** <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。KDA 线性扫描更新、固定状态，MoTA 有界窗口，双骨干共同锚定常数历史记忆。

**消融关键发现**  
- LLM 权重初始化显著优于随机初始化；Muon 收敛快于 AdamW；logit scale 30 优于 20/100 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。  
- 因果视频编码优于逐帧编码 + LLM 聚合，验证骨干内时序建模必要性 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。  
- MoTA 历史窗口 $w=4, k=7$ 足够：注意力高度集中于近邻，更大窗口收益边际 <sup>[[1]](https://arxiv.org/abs/2612.11463)</sup>。

## 我们的看法

### 方法成立的前提
1. **因果性与有界窗口足以捕获任务相关时序依赖**。MoTA 仅回看 4 帧、$7\times7$ 空间邻域，假设长程依赖可由 KDA 压缩状态传递。若任务需精确对齐数十帧前的细微空间细节（如长视频中的物体重识别、精细动作定位），有界窗口可能成为瓶颈。  
2. **通道级衰减能自动发现多时间尺度**。KDA 赋予每通道独立保留时域，隐含假设视频语义可分解为若干固有时间常数的通道混合。若场景呈现强非平稳、跨通道耦合的时序动态，标量门或更复杂的状态转移（如矩阵衰减）可能更优。  
3. **查询无关压缩适用于“视觉证据选择”而非“推理路由”**。PatchSelector 仅看视觉特征，适合字幕生成、检索类任务；若下游任务需依据问题动态聚焦（如 “视频第 12 分钟红车转弯时车牌号”），查询无关选择可能丢弃关键证据。论文未在显式视觉问答定位任务上评测此点。  
4. **两阶段预训练依赖大规模 LLM 作为 Stage 2 监督信号源**。Stage 2 使用的“大规模 LLM”规模、架构、能力未详述，其质量直接上限视觉编码器的时序建模上限。若无同等级 LLM，复现 Stage 2 效果存疑。

### 可能失效的场景
- **极低帧率/大时隙视频**：连续时间编码虽建模间隔，但 MoTA 固定回看帧数 $w=4$ 可能覆盖的物理时间跨度不足；KDA 状态需跨越极长间隔传播，衰减门能否学会“跨间隔保持”未验证。  
- **高密度时空交互**：如拥挤场景多目标跟踪、细粒度手势识别，局部 $7\times7$ 邻域可能漏掉关键交互对象。  
- **分布外模态/任务**：Stage 1 20B 数据虽大，但若下游涉及医学影像、遥感、工业检测等专业领域，冻结编码器的迁移性需实测。  
- **PatchSelector 与 D2S-OPD 的级联误差**：选择器误判关键 Token → 蒸馏学生在错误压缩分布上过拟合 → 推理时灾难性遗忘。论文仅报告平均下降，未给出最坏情况或分布尾部指标。

### 与已有工作的关系
- **线性注意力/循环视觉骨干**：KDA 源自 DeltaNet/GDN 系谱，通道级衰减是对标量门的自然泛化；3:1 混合骨干呼应 Mamba/RetNet 等“全局压缩 + 局部注意力”范式，但**严格帧级因果**与**视觉原生分辨率**是差异化贡献。  
- **稀疏时空注意力**：MoTA 与 MoDA、LongNet、DeepSeek Sparse Attention 同属“全局 + 局部”家族，创新点在于**联合 Softmax 精确分解**与 **Halo-Shared 核**实现训练推理一体化的高效因果局部注意力。  
- **视觉 Token 压缩**：PatchSelector 继承 Re2Re、ToMe、FastV 等“无查询选择”思路，但**多预算头 + 分块配额 + 字幕似然奖励 + D2S-OPD** 形成完整闭环，且强调跨查询缓存与跨解码器复用，工程落地性强。  
- **两阶段预训练**：SigLIP + SuperClass 双目标、LLM 权重初始化、Muon 优化、logit scale 上限，均为近期大规模视觉语言预训练的最佳实践集成（Seed1.5-VL、SigLIP 2、Moonlight 等），非单点创新但系统集成得当。

### 值得追问的问题
1. **KDA 与 MoTA 的最优比例为何是 3:1？** 论文未给出比例搜索证据；不同任务（短视频 vs 小时级、高动作 vs 静态监控）是否需要动态调整？  
2. **通道级衰减的可解释性**：各通道学到的保留时域是否对应可识别的语义尺度（如场景切换、物体运动、背景静止）？可否引导初始化？  
3. **PatchSelector 的预算头泛化**：三个固定保留率（25%/40%/60%）能否覆盖任意压缩预算？若需 10% 或 90%，是否需重训或插值？  
4. **D2S-OPD 的计算开销**：蒸馏需教师在全 Token 上前向，学生在稀疏 Token 上生成回滚，相当于每步 1.5–2× 全量训练成本。在百亿参数 LLM 上是否可承受？有无更廉价的对齐方式（如特征蒸馏、Logit 匹配）？  
5. **Stage 2 数据构成细节**：100 万小时视频中字幕与 QA 比例、时长分布、帧率分布、是否去重/质量过滤，论文未详述。这些直接决定因果建模的上限。  
6. **推理时 KV 缓存管理**：MoTA 历史 KV 缓存常数虽小，但 KDA 状态需跨层、跨步传递；在多轮对话、长流式推理中，状态重置、检查点、内存碎片化如何处理？论文未涉及工程化部署细节。

---

**总评**：CausalViT 将“因果”写入视觉编码器结构内核，以 3:1 混合骨干在百万 Token 下守住常数历史记忆，并给出了从预训练、压缩选择到解码器适配的完整工程链路。其核心假设——**长程压缩状态 + 有界精细局部 + 查询无关选择**——在当前长视频/长上下文任务上经受住了规模化验证。但因果建模的表达力上界、压缩选择的任务无关性边界、以及两阶段预训练对超大 LLM 的依赖度，仍是后续工作需实证拆解的关键变量。
