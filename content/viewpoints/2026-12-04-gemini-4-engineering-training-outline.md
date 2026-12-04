---
title: Gemini 4 工程能力训练：DeepMind 核心成员公开场次仅露大纲
date: '2026-12-04'
person: Melvin Johnson & Omar Sanseviero
role: Google DeepMind 核心研究员、Hugging Face 开发者关系负责人
summary: >-
  材料仅为播客章节目录，未提供 Melvin Johnson 与 Omar Sanseviero
  的实质观点内容；本文据此梳理其宣称讨论的技术主题，并指出缺乏原文支撑下无法形成实质评述的局限。
tags:
  - Google DeepMind
  - Gemini 4
  - 后训练
  - 智能体评估
  - TPU 协同设计
generated: true
model: 'nvidia/nemotron-3-ultra-550b-a55b:free'
sources:
  - 'n': 1
    title: >-
      How Gemini 4 Put Google DeepMind Back at the Frontier — Melvin Johnson &
      Omar Sanseviero
    url: >-
      https://latent.space/p/how_gemini_4_put_google_deepmind_back_at_the_frontier_melvin_johnson_omar_sanseviero/
---

## 背景

Melvin Johnson 是 Google DeepMind 的资深研究科学家，长期主导大模型后训练与推理能力建设；Omar Sanseviero 现任 Hugging Face 开发者关系负责人，曾在 Google 参与 Gemma 等开放模型生态工作。两人于 2026 年在「AI Engineer CODE」大会上共同出席 Latent Space 播客现场录制，主题为「Gemini 4 如何学会做真实工程工作」<sup>[[1]](https://latent.space/p/how_gemini_4_put_google_deepmind_back_at_the_frontier_melvin_johnson_omar_sanseviero/)</sup>。材料 <sup>[[1]](https://latent.space/p/how_gemini_4_put_google_deepmind_back_at_the_frontier_melvin_johnson_omar_sanseviero/)</sup> 仅包含播客的章节时间轴与极简话题标题，未提供对话逐字稿、幻灯片核心结论或演示细节。

## 核心观点

受限于材料 <sup>[[1]](https://latent.space/p/how_gemini_4_put_google_deepmind_back_at_the_frontier_melvin_johnson_omar_sanseviero/)</sup> 仅为章节目录，无法提炼两人在会上系统阐述的实质观点。目录所列话题暗示了可能的讨论方向，但不等同于观点本身：

1. **模型族谱与分工**：标题提及「Carbon, Hydrogen, and which model to use for which job」，暗示 Gemini 4 可能采用多规格模型协同（如大模型规划+小模型执行），但未给出具体架构、路由策略或性能权衡。
2. **工程级评估范式**：「Why a correct patch can still fail the mergeability test」与「Grading like an engineering reviewer」指出评估已超越功能正确性，转向可合并性、代码风格、CI 通过率等工程指标，但缺乏指标定义、基准构建细节与量化结果。
3. **长周期智能体任务**：「What changes when agents take on multi-day engineering tasks」暗示关注上下文管理、状态持久化、人机介入点等长程任务挑战，但未披露具体机制或失败模式分析。
4. **内部实战数据飞轮**：「How 100,000+ internal Antigravity users shape post-training」揭示 Google 内部代码助手 Antigravity 为后训练提供大规模真实交互数据，但未说明数据清洗、偏好标注、RLHF/RLAIF 具体流程，也未给出数据量与性能提升的相关性证据。
5. **软硬协同与边缘部署**：「TPU co-design and Gemma 3n’s per-layer embeddings」表明训练与推理硬件协同、层级嵌入压缩等技术下沉至 Gemma 3n，但无性能功耗对比、内存占用或量化精度损失数据。

## 论证与依据

上述全部推断仅基于材料 <sup>[[1]](https://latent.space/p/how_gemini_4_put_google_deepmind_back_at_the_frontier_melvin_johnson_omar_sanseviero/)</sup> 的章节标题与单句描述。材料未提供：
- 任何直接引语或核心论点表述
- 训练目标函数、奖励模型设计、数据混合比例等技术细节
- 基准测试数值（如 SWE-bench、内部工程基准通过率）
- 消融实验或对比实验结果
- 失败案例分类与根因分析

因此，无法在「论证与依据」一节给出人物观点的支撑链条；现有材料仅能确认两人「在公开场合宣称将讨论上述话题」这一元事实 <sup>[[1]](https://latent.space/p/how_gemini_4_put_google_deepmind_back_at_the_frontier_melvin_johnson_omar_sanseviero/)</sup>。

## 我们的看法

**材料不足以支撑实质评述**。章节目录虽勾勒出 Gemini 4 工程能力建设的完整技术链条（模型分工→评估体系→长程任务→数据飞轮→软硬协同），符合业界从「解题」走向「做工程」的演进逻辑，但缺乏原文支撑时，任何对「训练目标如何设计」「数据构成何种比例」「评估体系如何落地」的细化解读均属推测。

**存疑点**：
- Antigravity 的 10 万内部用户规模若属实，数据质量方差、隐私脱敏、分布偏移（内部代码库 vs 开源/企业代码）如何处理？目录未提。
- 「Mergeability test」若成核心指标，需定义静态分析规则集、CI 环境一致性、人工审查一致性基线，否则易陷入 Goodhart 定律。
- TPU 协同设计与 Gemma 3n 的层级嵌入若为同一技术栈下沉，需说明是否复用 Gemini 4 训练时的并行策略、通信库（如 Pathways），否则「协同」易成营销词汇。

**有分量的反对/质疑视角**（基于公开文献而非材料 <sup>[[1]](https://latent.space/p/how_gemini_4_put_google_deepmind_back_at_the_frontier_melvin_johnson_omar_sanseviero/)</sup>）：
- 部分研究者认为「工程评估基准」极易过拟合，主张保留通用推理基准（如 ARC-AGI、MMLU-Pro）作为上界约束。
- 长程任务的「多日」表述若缺乏人工介入频率、检查点成本、回滚成功率等量化指标，难以与现有 Devin、OpenDevin 等智能体基线比较。
- 闭源模型的内部数据飞轮难以复现，开放研究社区更关注可复现的合成数据生成与开源偏好数据集（如 CodeUltraFeedback）的边际收益。

**结论**：材料 <sup>[[1]](https://latent.space/p/how_gemini_4_put_google_deepmind_back_at_the_frontier_melvin_johnson_omar_sanseviero/)</sup> 仅具备「议程公开」的新闻价值，不具备「观点披露」的学术参考价值。若需形成前沿参考，须等待完整逐字稿、幻灯片或技术报告发布，并以此为依据重写评述。
