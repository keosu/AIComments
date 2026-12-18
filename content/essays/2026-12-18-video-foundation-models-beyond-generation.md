---
title: 视频基础模型的三条退出生成的路径
date: '2026-12-18'
summary: >-
  三篇最新工作表明，视频预训练对机器人的真正价值在于可复用的动力学表征而非像素生成：Cosmos-Latent-Policy 冻结主干仅取潜变量，TAM 把
  3D 跟踪器直接改作策略，Echo-RoboWorld 退守为带溯源的合成数据平台。评测标准与数据瓶颈随之重构。
tags:
  - 世界模型
  - 机器人策略
  - 视频预训练
  - 合成数据
  - 表征学习
generated: true
model: 'nvidia/nemotron-3-ultra-550b-a55b:free'
sources:
  - 'n': 1
    title: >-
      Cosmos-Latent-Policy: Video Foundation Model is Action Policy Learner in
      Latent Space
    url: 'https://arxiv.org/abs/2612.23913'
  - 'n': 2
    title: >-
      Track Action Model: Repurposing a 3D Point Tracker as a Generalizable
      Manipulation Policy
    url: 'https://arxiv.org/abs/2612.22942'
  - 'n': 3
    title: Action-Conditioned Video World Model as a Generalist Robotic Data Platform
    url: 'https://arxiv.org/abs/2612.18985'
  - 'n': 4
    title: >-
      HiDream Video: Advancing Physical and Causal Intelligence from Native
      Generation to Agentic, Programmable, and Interactive Worlds
    url: 'https://arxiv.org/abs/2612.22396'
  - 'n': 5
    title: 'Native LAM: World Model to VLA in One DiT | explainx.ai Blog'
    url: >-
      https://explainx.ai/blog/native-lam-pawlicy-sensetime-world-model-vla-november-2026
  - 'n': 6
    title: >-
      Pretrained to Imagine, Fine-Tuned to Act: The Rise of World-Action Models
      | NVIDIA Technical Blog
    url: >-
      https://developer.nvidia.com/blog/pretrained-to-imagine-fine-tuned-to-act-the-rise-of-world-action-models
  - 'n': 8
    title: >-
      Action-Conditioned Video World Model as a Generalist Robotic Data Platform
      | alphaXiv
    url: 'https://www.alphaxiv.org/abs/2612.18985'
  - 'n': 9
    title: Echo-RoboWorld beats DreamDojo 75.32 to 58.79 on ERWBench | AI Weekly
    url: >-
      https://aiweekly.co/alerts/echo-roboworld-beats-dreamdojo-7532-to-5879-on-erwbench
---

视频基础模型正在经历一场静默的范式迁移：不再以生成像真的像素为终点，而是把预训练得到的动力学先验、几何结构、因果一致性剥离出来，分别接入策略网络、动作读出头、合成数据流水线。Cosmos-Latent-Policy 把 Cosmos3-Nano 的视频生成器冻结，仅在其潜空间挂一个百万参数级的轻量网关与动作专家 <sup>[[1]](https://arxiv.org/abs/2612.23913)</sup>；Track Action Model（TAM）直接把基于视频扩散的 3D 点跟踪器 TrackCraft3R 改造成零样本操作策略，连像素解码器都不要 <sup>[[2]](https://arxiv.org/abs/2612.22942)</sup>；Echo-RoboWorld 则把动作条件视频世界模型 MiniMax H3 改装成“审计级”合成数据平台，生成的每一帧都绑定原始指令动作与来源溯源 <sup>[[3]](https://arxiv.org/abs/2612.18985)</sup><sup>[[8]](https://www.alphaxiv.org/abs/2612.18985)</sup><sup>[[9]](https://aiweekly.co/alerts/echo-roboworld-beats-dreamdojo-7532-to-5879-on-erwbench)</sup>。三条路径殊途同归：视频预训练的沉淀价值不在渲染保真度，而在可复用的动力学表征。这倒逼两个根本问题——当生成保真度不再是目标函数，世界模型的评测标准该换成什么；当合成数据开始携带 provenance 与指令动作，数据规模与数据可信度哪个才是机器人泛化的真实瓶颈。

## 潜空间里的动作专家：冻结主干、只取先验

Cosmos-Latent-Policy 的核心洞察极其朴素：视频世界模型生成器的条件潜状态，已经编码了提示词所需的运动先验，策略只需读取这些状态，根本不必触发生成器的迭代去噪过程 <sup>[[1]](https://arxiv.org/abs/2612.23913)</sup>。作者用约 100 万可学习查询构成“潜网关”，作为冻结的视觉语言推理器与视频生成器之间唯一的条件接口；再接一个轻量动作专家，从查询状态读取任务语义、从视觉状态读取空间细节，完全不注意力文本。两阶段训练：先用生成器原生的去噪目标在网页、自我中心、机器人视频上对齐网关，再仅用动作监督在多本体上中训练动作专家。

结果令人注目：在 LIBERO-Plus 上对扰动初始状态的鲁棒性达 88.1%，超越所有对比的 World-Action Models（WAMs）；SimplerEnv 上全面领先；LIBERO 与 RoboTwin 2.0 与最强基线持平。参数量仅 9B，却比 16B 的基座 WAM 少 2.7 倍后训练 FLOPs、1.9 倍 GPU 小时，动作分块延迟降低 5 倍。实机五任务平均成功率 81.0%，基线最好仅 54.5% <sup>[[1]](https://arxiv.org/abs/2612.23913)</sup>。

这不仅是工程上的裁剪，更暴露了主流 WAMs 的结构性冗余：把“预测未来像素”与“预测动作”强耦合在同一生成流程里，既浪费算力又引入了不必要的外观建模噪声。Cosmos-Latent-Policy 证明，视频预训练学到的运动先验早已浓缩在潜空间几何里——只要网关对齐得当，生成器就是多余的负担。这与 Native LAM / PAWlicy 同期提出的“冻结主干、缓存潜变量作动力学教师”思路不谋而合 <sup>[[5]](https://explainx.ai/blog/native-lam-pawlicy-sensetime-world-model-vla-november-2026)</sup><sup>[[6]](https://developer.nvidia.com/blog/pretrained-to-imagine-fine-tuned-to-act-the-rise-of-world-action-models)</sup>，标志着“冻结视频主干 + 轻量潜空间适配器”正在成为一种可复用的范式原语。

## 几何作为接口：把 3D 跟踪器直接改成策略

TAM 走得更彻底：它甚至不保留视频生成器的潜空间，而是把视频扩散 3D 点跟踪器 TrackCraft3R 直接改造为操作策略 <sup>[[2]](https://arxiv.org/abs/2612.22942)</sup>。TrackCraft3R 本身是将预训练视频扩散 Transformer 迁移到参考锚定的 3D 跟踪，其注意力机制把初始 RGB 外观与 3D 几何连接到跨帧运动，使潜变量天然与初始场景对齐。TAM 保留这种参考锚定结构，从单帧 RGB-D 与指令出发，预测稠密 3D 场景运动；动作头在任务相关点位读取这些运动潜变量，结合初始 3D 几何与机器人状态，一次前向传播解码出完整的机器人位姿序列与夹爪命令。

关键设计有二：一是“参考动作读出”，将运动潜变量与其初始几何、空间关系显式配对，使动作预测直接建立在场景布局变化之上；二是“稠密轨迹监督全程保持”，动作监督通过读出头反传到共享预测潜变量，轨迹目标在动作学习全程保持激活，迫使表征持续建模场景运动而非退化为纯动作拟合。预训练仅用 4 万合成演示，但每个演示都包含时空对齐的精确机器人动作与稠密 3D 轨迹，两种监督作用于同一交互 <sup>[[2]](https://arxiv.org/abs/2612.22942)</sup>。

零样本实机测试中，TAM 能处理遮挡、干扰物、倾倒等复杂情况，超越视频生成流水线与仿真训练的 VLM 策略；仅 10 条真机演示即可学新任务、适应全新布局，预测轨迹与动作同步适应物体位姿变化 <sup>[[2]](https://arxiv.org/abs/2612.22942)</sup>。这揭示了一个被低估的事实：稠密 3D 点轨迹比像素生成更适合做“动作的几何接口”。它天然提供几何监督、运动条件动作生成，且不需要建模外观合理性——视觉合理性不等于几何或物理一致性 <sup>[[2]](https://arxiv.org/abs/2612.22942)</sup>，这是视频生成范式长期回避的缺口。TAM 的成功暗示，未来的“世界模型”评测若仍盯着 FID/FVD，恐怕是在测错指标。

## 合成数据的审计层：从生成器退守为数据平台

Echo-RoboWorld 选择了第三条路：不做策略，专做数据 <sup>[[3]](https://arxiv.org/abs/2612.18985)</sup><sup>[[8]](https://www.alphaxiv.org/abs/2612.18985)</sup><sup>[[9]](https://aiweekly.co/alerts/echo-roboworld-beats-dreamdojo-7532-to-5879-on-erwbench)</sup>。它适配 MiniMax H3 到机器人头部相机视角，将同步的末端执行器目标投影进每个视图引导双臂，生成“审计包（H-pack）”：完整生成片段 + 原始指令动作 + 来源溯源，**不打任务成功标签**。在八个共享 WorldArena 场景上，其美学质量（AQ）更高、FID 与 FVD 更低；在强调运动一致性与端点保真度的 ERWBench 上，Overall 75.32 对 DreamDojo 58.79 <sup>[[9]](https://aiweekly.co/alerts/echo-roboworld-beats-dreamdojo-7532-to-5879-on-erwbench)</sup>。

更关键的是两个受控实验。其一，固定初始帧、场景描述、采样噪声，分别用记录轨迹、静止指令、反向轨迹生成反事实未来，隔离指令对生成运动的因果影响——这是视频生成模型罕见地被当作“可干预模拟器”来审视。其二，在固定更新步数的持续世界-动作预训练中，将 Mixture-H 从小规模扩大到大规模不同时间窗，保外动作损失单调下降；RoboTwin 微调实验中，用生成头部视图替换仿真头部视图，替换率适中时 clean Elo 提升显著，过高反而伤害 clean 性能尽管随机化下有增益 <sup>[[3]](https://arxiv.org/abs/2612.18985)</sup><sup>[[8]](https://www.alphaxiv.org/abs/2612.18985)</sup>。

Echo-RoboWorld 的定位极其清醒：它不宣称生成的视频“逼真”，而宣称生成的数据“对齐”。每个 H-pack 自带 provenance 与指令动作，使得下游训练能区分“模型幻觉出的运动”与“受指令驱动的运动”，也能追溯数据来源。这把合成数据从“不可信的像素堆”升级为“可审计的训练样本”。但代价显而易见：生成保真度不再是优化目标，取而代之的是动作跟随精度、运动一致性、端点保真度、以及与真实分布的分布偏移控制。评测体系随之重构：ERWBench 取代 VBench，动作损失取代 FVD，clean Elo 与随机化 Elo 的张力取代单一成功率。

## 评测标准的断层：当生成保真度不再是目标

三项工作共同暴露了当前评测体系的滞后。视频生成社区仍以 VBench、FID、FVD、AQ 为荣，但 Cosmos-Latent-Policy 根本不生成视频，TAM 生成的是 3D 轨迹而非像素，Echo-RoboWorld 甚至主动弱化美学质量而强化动作跟随与运动一致性。HiDream Video 尽管仍在推进原生生成的物理因果智能，但其引入的 API World Bench——38 个任务族、1064 个回合，评测物理一致性、因果响应、反事实行为——才是更贴近机器人需求的评测方向 <sup>[[4]](https://arxiv.org/abs/2612.22396)</sup>。HiDream-A1 在该基准上 82.7 对纯视频生成器最高 62.4 的差距，直观展示了“显式机制与保持世界状态”对“原生生成”的结构性优势 <sup>[[4]](https://arxiv.org/abs/2612.22396)</sup>。

这意味着：世界模型的评测必须从“生成质量”转向“动力学保真度与可控性”。具体指标应包含：(1) 潜空间动力学一致性——冻结主干下，潜变量演化是否符合物理约束；(2) 动作条件下的运动因果响应——反事实指令是否产生几何合理的运动差异；(3) 几何/轨迹层面的长程一致性——稠密 3D 跟踪或点图预测的漂移率；(4) 合成数据的分布对齐度——用于下游策略训练时的 held-out action loss、clean/randomized Elo 张力、替换率的最优点。这些指标不再关心像素是否锐利，而关心表征是否可复用、动作是否可审计、动力学是否可干预。

## 规模与可信的博弈：合成数据的真实瓶颈在哪里

Echo-RoboWorld 的实验揭示了一个反直觉的瓶颈：合成数据不是越多越好。在 RoboTwin 微调中，适度替换仿真头部视图提升 clean Elo，过度替换反而降至仿真-only 基线以下 <sup>[[3]](https://arxiv.org/abs/2612.18985)</sup><sup>[[8]](https://www.alphaxiv.org/abs/2612.18985)</sup>。这说明合成数据引入的分布偏移在 clean 条件下会伤害性能，只在随机化条件下因多样性获益。同理，持续预训练中扩大 Mixture-H 虽然单调降低 held-out action loss，但这是否会在极限处遭遇“合成数据崩塌”仍未知 <sup>[[3]](https://arxiv.org/abs/2612.18985)</sup>。

更深层的张力在于 provenance 与 scale 的权衡。Echo-RoboWorld 通过审计包把 provenance 写死在数据里，使得每个样本可追溯、可加权、可过滤。但 provenance 的维护成本随规模线性增长，且依赖上游演示的动作记录质量。TAM 选择在合成阶段就生成“时空对齐的动作与稠密轨迹”，从源头保证几何-动作对齐，但合成器本身的物理保真度成为上限。Cosmos-Latent-Policy 则完全绕过合成数据，直接在真实/网页/自我中心视频上对齐潜网关，再用少量真实动作数据中训练——它赌的是“视频预训练已包含足够运动先验，只需潜空间对齐”。

这三条路径对应三种押注：Cosmos 押注**预训练表征的泛化性**，TAM 押注**几何监督的结构性**，Echo 押注**可审计合成数据的可控性**。真实的瓶颈可能不在数据量级，而在**“可验证的动作-运动对齐”能否以可扩展的方式获得**。当前所有工作要么依赖昂贵的真实演示（Cosmos 中训练、TAM 微调），要么依赖合成器的物理保真度（TAM 预训练、Echo 生成），要么依赖人工审计流程。尚未出现一种能自举地、大规模地、低成本地产出“带 provenance 的高保真动作-运动对齐数据”的机制。

## 值得跟踪的信号：潜空间动力学一致性基准的出现

一个可在 12 个月内验证的判断：将出现首个**不含像素生成指标、专门评测“冻结视频主干潜空间动力学一致性与动作可读性”**的公开基准，且该基准会被主流 WAM 论文作为主要对比实验引用。信号包括：(1) 类 ERWBench 但面向潜空间的基准，测试冻结主干下潜变量对反事实动作的响应、长程滚动的几何漂移、跨本体的潜空间对齐难度；(2) 主流视频基础模型发布时开始附带“冻结主干下的动作探针评测报告”，而非仅报告生成指标；(3) 合成数据平台开始竞争“单位算力下的 held-out action loss 下降率”而非 FVD。

若该基准出现并被采纳，将标志着视频基础模型在机器人领域的评测范式正式完成从“生成质量”到“动力学表征可用性”的切换。在此之前，所有号称“世界模型”的视频生成器，在机器人语境下都只是半成品——它们生成的像素或许逼真，但没人知道其潜空间里住着怎样的物理规律。
