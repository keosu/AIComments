---
title: 机器人的瓶颈不在大脑，而在小脑：具身智能的天花板正在移向执行层
date: '2026-12-16'
summary: >-
  语义规划已由视觉语言模型基本解决，具身智能的核心落地差距转移到了毫秒级闭环控制、扰动恢复与算力预算的三重约束上；评价标准应从任务成功率转向「延迟—扰动—算力」约束下的稳定性。
tags:
  - 具身智能
  - 视觉语言动作模型
  - 仿真训练
  - 实时控制
  - 评价体系
generated: true
model: 'nvidia/nemotron-3-ultra-550b-a55b:free'
sources:
  - 'n': 1
    title: AI taught robots to think. Now they need to learn to move.
    url: 'https://www.technologyreview.com/2026/12/15/1152972/robots-learn-to-move/'
  - 'n': 2
    title: >-
      Lento 1.0: Unlocking Real-time Generalist Robot-Use Agents via
      Minimal-Complete Interfaces
    url: 'https://arxiv.org/abs/2612.18627'
  - 'n': 3
    title: >-
      Benchmarking and Improving Robot Policies under Timing Shifts of
      Uncontrolled Partners
    url: 'https://arxiv.org/abs/2612.17541'
  - 'n': 4
    title: >-
      Ash drives a real robot arm from an 8 GB Jetson, with skills learned in
      simulation
    url: 'https://huggingface.co/blog/MultiverseComputingCAI/ash-on-a-real-robot-arm'
  - 'n': 5
    title: 'AuxGeoWAM: Auxiliary Geometry Denoising for World Action Models'
    url: 'https://arxiv.org/abs/2612.21728'
  - 'n': 6
    title: >-
      Reinforcement Learning for Real-Time Vision-Language-Action Policies |
      alphaXiv
    url: 'https://www.alphaxiv.org/abs/2609.18207'
  - 'n': 7
    title: >-
      TurboVLA: Real-Time Vision-Language-Action Model at 32 Hz on an RTX 4090
      with less than 1 GB VRAM (J
    url: 'https://www.youtube.com/watch?v=YlSVLmxwkZ4'
---

当前具身智能的主流叙事仍在为「大脑」加冕：更大的视觉语言模型（VLM）、更长的思维链、更广的互联网数据。但落地一线的现实是，语义理解与任务规划——即诺贝尔奖得主卡尼曼口中的「系统 2」——已基本由前沿模型接管，真正卡住机器人的，是毫秒级的闭环执行、不可预测的物理扰动、以及边缘端算力预算这三重耦合约束。如果训练侧仍在加码几何与语义监督，而部署侧卡在延迟与鲁棒性，那么具身智能的评价标准必须从单一的任务成功率，转向「延迟—扰动—算力」三重约束下的稳定性。

## 语义规划已非瓶颈：System 2 的红利正在递减

过去两年，OpenAI、Anthropic 等前沿实验室的进展已将机器人的规划能力推向「够用」阈值。VLM 能够从单张照片生成物理仿真场景、产出数千条训练轨迹，并将真实任务成功率从 56% 提升至 75% <sup>[[1]](https://www.technologyreview.com/2026/12/15/1152972/robots-learn-to-move/)</sup>；大模型作为规划器，已能在开放指令与跨环境迁移上超越专用视觉运动策略 <sup>[[2]](https://arxiv.org/abs/2612.18627)</sup>。这意味着「想清楚做什么」不再是核心短板。MIT 的 Pulkit Agrawal 直言：任何数量的语义理解、互联网数据或人类演示视频，都无法解决执行层的可靠性与速度问题 <sup>[[1]](https://www.technologyreview.com/2026/12/15/1152972/robots-learn-to-move/)</sup>。Lento 1.0 的实验更具说服力：在同一任务上，仅靠模仿学习在最理想的仿真演示下，成功率卡在 80% 左右；引入强化学习让控制器自我练习接触后，从 50 条演示起步即达 98% <sup>[[1]](https://www.technologyreview.com/2026/12/15/1152972/robots-learn-to-move/)</sup>。语义规划的边际收益已递减，执行层的边际收益才刚刚开始。

## 执行层的三重约束：延迟、扰动、算力的耦合困境

执行层的难点不在于单一指标，而在于三者的强耦合。首先是延迟：专有 VLM 通过远程 API、冗长思维链与累积视觉历史推理，单轮延迟达数秒量级，导致观测在动作执行时已过时，产生分布偏移 <sup>[[6]](https://www.alphaxiv.org/abs/2609.18207)</sup>。Lento 1.0 通过极简完备接口（Min ARI）与云边协同推理，将网络排除的端到端延迟压至 0.89 秒，比 GPT-6 Astra 快逾 10 倍 <sup>[[2]](https://arxiv.org/abs/2612.18627)</sup>；Ash-Droid 在 8 GB Jetson Orin Nano 上单次决策仅 230 毫秒，功耗约 21 瓦 <sup>[[4]](https://huggingface.co/blog/MultiverseComputingCAI/ash-on-a-real-robot-arm)</sup>。其次是扰动：CollaParte 基准揭示，当搭档暂停 8–16 秒时，基于动作分块的策略成功率从 46% 坠至 10%——策略知晓「做什么」，却不知「何时做」，因为训练目标中泄露了等待后的离开动作，导致开环执行 <sup>[[3]](https://arxiv.org/abs/2612.17541)</sup>。最后是算力：π0.5 36 亿参数无法装入 8 GB 显存，Ash-Droid 将参数砍至 1.51 亿，显存占用从 7.6 GB 降至 3.3 GB，推理加速 1.7 倍 <sup>[[4]](https://huggingface.co/blog/MultiverseComputingCAI/ash-on-a-real-robot-arm)</sup>；TurboVLA 更在 RTX 4090 上以不足 1 GB 显存跑出 32 Hz <sup>[[7]](https://www.youtube.com/watch?v=YlSVLmxwkZ4)</sup>。这三重约束相互制约：降延迟需小模型，小模型泛化弱需更强监督，更强监督又需仿真并行产生海量数据，数据规模又倒逼推理效率。

## 仿真与强化学习：唯一能规模化生产「小脑」数据的路径

既然人类演示无法提供接触力、恢复动作与毫秒级反应，且真机试错成本高、风险大，仿真配合强化学习成为唯一可规模化的「小脑」数据工厂。Agrawal 团队在仿真中让机械臂以不同物体、重量、摩擦、柔软度尝试任务数百万次，并主动注入干扰与失败，使控制器学会恢复 <sup>[[1]](https://www.technologyreview.com/2026/12/15/1152972/robots-learn-to-move/)</sup>；三小时仿真相当于真机百天经验。Ash-Droid 仅用数百条仿真轨迹（脚本专家+光真实渲染），零真机演示即在实体臂上完成拿笔入杯、递零食给移动人手等任务 <sup>[[4]](https://huggingface.co/blog/MultiverseComputingCAI/ash-on-a-real-robot-arm)</sup>。AuxGeoWAM 则在训练期引入辅助几何扩散变换器，以地面真值 XYZ 点图监督视觉特征，推理时移除几何分支，无需部署端深度感知即在四项真机任务中比基线高 22.5 个百分点 <sup>[[5]](https://arxiv.org/abs/2612.21728)</sup>。这些工作指向同一机制：仿真提供几何与动力学地面真值，强化学习在分布外扰动中搜索恢复策略，训练时几何监督与推理时架构解耦，三者结合才能在算力受限的边缘端跑出鲁棒的高频闭环。

## 评价体系的范式迁移：从成功率到「延迟—扰动—算力」稳定性

现有基准多报单一成功率，掩盖了部署真实痛点。CollaParte 证明：同一策略在演示节奏下 46% 成功，节奏一变即跌至 10%，若用预言机按搭档就绪信号释放动作，成功率复原至 46% <sup>[[3]](https://arxiv.org/abs/2612.17541)</sup>——失败不在「不会」，而在「不等」。Lento 1.0 在八大仿真基准与三实体机器人上零样本迁移，并报告 0.89 秒端到端延迟 <sup>[[2]](https://arxiv.org/abs/2612.18627)</sup>；Ash-Droid 给出中位数与 99 分位延迟、显存、功耗全维度表格 <sup>[[4]](https://huggingface.co/blog/MultiverseComputingCAI/ash-on-a-real-robot-arm)</sup>。这些指标才是决定能否落地的关键。未来的评价标准应至少包含：端到端延迟分位数、扰动注入下的成功率衰减曲线、单位算力/功耗下的吞吐率。只有在「延迟—扰动—算力」三维约束面上给出 Pareto 前沿，才能区分「演示视频好看」与「车间能用」。

## 值得跟踪的信号：边缘部署、接口极简化、几何监督的训练时解耦

三个方向值得持续跟踪。一是边缘原生模型：Ash-Droid、TurboVLA、Lento 1.0 均指向「模型住进机器人身体」——参数量、显存、功耗、延迟四指标同降，这是规模化部署的硬门槛 <sup>[[2]](https://arxiv.org/abs/2612.18627)</sup><sup>[[4]](https://huggingface.co/blog/MultiverseComputingCAI/ash-on-a-real-robot-arm)</sup><sup>[[7]](https://www.youtube.com/watch?v=YlSVLmxwkZ4)</sup>。二是 Agent-Robot Interface（ARI）的极简化：Lento 发现接口表达力与有限数据方差呈倒 U 型，Min ARI 仅保留语义空间定地、3D 相对运动、闭环自纠正三大原语，反而让紧凑 VLM 逼近专有模型 <sup>[[2]](https://arxiv.org/abs/2612.18627)</sup>。三是几何监督的训练时解耦：AuxGeoWAM 以辅助分支在训练期注入地面真值几何梯度，推理期切除，避免了部署端深度估计误差与计算开销 <sup>[[5]](https://arxiv.org/abs/2612.21728)</sup>。这三个信号若在未来 12 个月内汇聚——即同一模型在边缘端跑通 Min ARI、以训练时几何监督实现零样本扰动恢复、并给出完整的「延迟—扰动—算力」曲面——将标志着具身智能从「大脑竞赛」正式进入「小脑工程」阶段。
