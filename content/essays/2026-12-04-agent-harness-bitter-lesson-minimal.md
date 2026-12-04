---
title: 智能体基础设施的「苦涩教训」时刻：从预设决策走向极简通用 Harness
date: '2026-12-04'
summary: >-
  Freehand 等实践证明，Agent 能力跃迁不再源于精心设计的领域流程，而是极简的 Shell、Memory、Meter
  三件套让模型自主决策；工程投入正从「写死逻辑」转向「提供通用环境」，这与模型训练的苦涩教训形成精确呼应。
tags:
  - 智能体
  - 基础设施
  - 苦涩教训
  - Freehand
  - FrontierCS 2
generated: true
model: 'nvidia/nemotron-3-ultra-550b-a55b:free'
sources:
  - 'n': 1
    title: 'Freehand: The Bitter Lesson Comes to Agent Harnesses'
    url: 'https://arxiv.org/abs/2612.02442'
  - 'n': 2
    title: 'Delete the Paper, Beat the Authors: Introducing FrontierCS 2'
    url: 'http://bair.berkeley.edu/blog/2026/12/02/fcs2/'
  - 'n': 3
    title: Bringing dots to more people in ChatGPT
    url: 'https://openai.com/index/bringing-dots-to-more-people-in-chatgpt'
  - 'n': 4
    title: Momentic builds software tests that adapt as products change
    url: 'https://openai.com/business/customer-stories/momentic'
  - 'n': 5
    title: 'Sage-Interaction, an Omni Interaction Model with Agentic Task Delegation'
    url: 'https://arxiv.org/abs/2612.02084'
---

「苦涩教训」正式抵达智能体基础设施层：当模型能力跨越临界点，那些曾让弱模型勉强可用的预设工作流、固定工具集、硬编码超时与阈值压缩，不再是拐杖，而成了牢笼。Freehand 在五大领域、三大家族的前沿模型上以 5.1 分均值优势、49% 更低成本、17–62% 更快速度全面击败 Codex、Claude Code、Gemini CLI 等第一方 Harness，其唯一的设计准则是——给模型一个 Shell、一份自主内存、一个计费仪表，然后退出决策回路 <sup>[[1]](https://arxiv.org/abs/2612.02442)</sup>。这不是工程技巧的微调，而是 Agent 基础设施范式的根本性倒置：从「为模型决策」转向「让模型具备决策的杠杆」。

## 从拐杖到牢笼：预设决策的边际收益递减

主流 Harness 的演进路径清晰可见：Codex 捆绑数千字行为规约与二十余个调用入口，Claude Code 内置二十多个工具并注入周期性运行时提醒，Gemini CLI 强制研究–策略–执行三阶段生命周期，即便号称轻量的 Pi 也规定文件必须如何读写 <sup>[[1]](https://arxiv.org/abs/2612.02442)</sup>。每一项预设——提示词规定「如何切入任务」、工具集与超时固化「如何行动」、阈值压缩决定「记住什么」——都是在模型见到任务前由工程师代为做出的决策。这些决策在早期模型上确实有效：固定的 30 秒命令超时能拦截卡在交互提示符的弱 Agent，但当同一超时切断前沿模型预期运行数分钟的优化计算时，一次 Terminal-Bench 任务就会把一次等待变成 334 次轮询，成本飙升十倍以上 <sup>[[1]](https://arxiv.org/abs/2612.02442)</sup>。预设的代价不再是边际的，它随着模型能力的增长而呈指数级放大。

Freehand 的实验揭示了一个清晰的相变：在较弱模型上，第一方 Harness 仍胜出；但在前沿模型上，预设决策的边际收益不仅归零，还转为负值。这与 Sutton 的「苦涩教训」形成精确同构——人类注入的领域知识在短期内提升性能，长期却会被通用方法（此处为模型自主的运行时判断）超越并淘汰 <sup>[[1]](https://arxiv.org/abs/2612.02442)</sup>。区别在于，模型训练的教训发生在参数空间，而 Harness 的教训发生在推理时的控制回路：谁掌握「下一步做什么」「等多久」「留什么证据」的决定权，谁就掌握了智能的上限。

## 三件套的极简主义：Shell、Memory、Meter 的机制分析

Freehand 的极简架构并非「什么都不给」，而是把决策杠杆完整交还模型。Shell 以原生 Bash 为唯一执行原语，模型用它已流利掌握的语言构建任务所需的任意抽象，并自主设定每条命令的超时——不再需要工程师预判「这个任务大概跑多久」<sup>[[1]](https://arxiv.org/abs/2612.02442)</sup>。Memory 以文件形式落地：对话历史以提供商原生消息格式写入环境，剪裁陈旧日志、压缩已完成子任务、检查点落盘，统统变成模型用同一 Shell 就能完成的动作；甚至可以把截图直接插入上下文，无需专门的视觉工具即获得视觉能力 <sup>[[1]](https://arxiv.org/abs/2612.02442)</sup>。Meter 则在每轮结束后只汇报上下文大小、Token 数、累计成本、已用时长——告知现状，从不指导行动。这 200 字的运行时描述取代了数千字的行为规约，把「如何解决任务」的全部搜索空间还给模型 <sup>[[1]](https://arxiv.org/abs/2612.02442)</sup>。

这种设计的经济学含义深刻：预设决策的固定开销（Token、轮次、工程维护）在每个任务上反复摊销，而通用环境的边际成本随模型能力增长趋近于零。当模型学会根据报错、测试结果、耗时估计动态调整策略时，它获得的不是某个任务的技巧，而是可迁移的元认知能力——这正是「通用方法最终胜出」在推理时基础设施层面的体现。Freehand 同时做到更高分、更低费、更快速，打破了工程直觉中的「三角权衡」，本质上是因为它消除了「预设与实况不匹配」带来的系统性浪费。

## 基准测试的实证：FrontierCS 2 与真实研发任务的对齐

如果只有受控实验，结论仍嫌单薄。FrontierCS 2 把验证场景推向了真实的计算机科学研发：从 48 篇已发表论文的代码仓库中删除核心贡献，要求 Agent 在五小时内把它写回并超越作者原版——在作者的工作负载、作者的隐藏测试集、作者的每一项指标上全面获胜 <sup>[[2]](http://bair.berkeley.edu/blog/2026/12/02/fcs2/)</sup>。这是对「Agent 能否完成二年级博士生一周的工作」的直接检验。Claude Opus 5.5 在自带 Harness 下以 58% 通过率（28/48）领跑，Gemini 4 Carbon/Argon 与 Claude Sonnet 5.5 紧随其后；但同一模型换用不同 Harness 即构成不同 Agent，Harness 已成为能力的关键变量 <sup>[[2]](http://bair.berkeley.edu/blog/2026/12/02/fcs2/)</sup>。

更关键的是，FrontierCS 2 的评分机制暴露了传统基准的盲区：单一平均分会掩盖「以质量换速度」的虚假胜利。在 KV Compaction 任务上，Claude Opus 5.5 综合得分超过人类参考，却在 24 篇文章中的 2 篇上未达准确率阈值，导致整个运行判定失败 <sup>[[2]](http://bair.berkeley.edu/blog/2026/12/02/fcs2/)</sup>。这种「全指标全通过」的严格标准，倒逼 Agent 必须在长时程中自主权衡速度与质量、自主决定何时提交最终补丁——这正是 Freehand 类极简 Harness 赋予模型的决策自主性在真实研发流中的体现。基准从「解谜」转向「做研究」，Harness 从「规定流程」转向「提供环境」，两者指向同一终点。

## 产品层面的投影：从被动响应到主动委托

OpenAI 的 dots 与 Momentic 的 Mo 从产品侧印证了同一趋势。dots 不再等待用户逐条指令，而是主动监控账单、比价、追踪公寓、协调排班、搭建网站并持续挖掘线索 <sup>[[3]](https://openai.com/index/bringing-dots-to-more-people-in-chatgpt)</sup>；Momentic 的 Mo 则在工程师推代码的同时自主发现新工作流、维护测试套件、甚至以真实用户方式在 Web、移动、桌面端 bug-bash 并交付可复现的复现步骤 <sup>[[4]](https://openai.com/business/customer-stories/momentic)</sup>。二者的共同特征是：模型获得了跨越单次对话的长时程自主性，且不再依赖预设的垂直领域流程。dots 的「主动助手」与 Mo 的「AI QA 工程师」本质上都是在通用环境中运行的长程 Agent——它们需要的不是为每个场景写死的逻辑，而是 Shell 级的执行权、可持久化的自主记忆、以及对成本与进度的实时感知。

Sage-Interaction 进一步把这种自主性推向实时交互前台：前端模型维持全双工音视频对话，后端模型异步执行长任务，完成后结果无缝注入进行中的对话 <sup>[[5]](https://arxiv.org/abs/2612.02084)</sup>。这种前后端协同架构，正是「Shell + Memory + Meter」在多模态实时场景的自然延伸——前端是低延迟的交互 Shell，后端是拥有独立内存与预算的执行 Shell，Meter 则体现为对延迟与 Token 预算的实时感知。当交互层与执行层解耦，Agent 才能真正承担「持续协作」而非「单轮问答」的角色。

## 可检验的判断与值得跟踪的信号

第一个可检验判断：在未来 12–18 个月内，主流前沿模型的第一方 Harness 将显著削减预设组件——行为规约将压缩至百字量级，工具集将收敛为通用 Shell 入口，硬编码超时与阈值压缩将被运行时 Meter 取代。验证信号：Claude Code、Codex CLI、Gemini CLI 的发布日志中，预设工具数量、系统提示词长度、硬编码超时参数的单调下降趋势。

第二个判断：Harness 竞争的护城河将从「领域特定工作流库」转移至「环境保真度与反馈带宽」。谁能提供更接近真实生产环境的 Shell（完整的系统调用、真实的文件系统、真实的网络栈）、更低延迟的 Memory 读写（原生格式、零序列化开销）、更高分辨率的 Meter（逐 Token、逐毫秒的成本与进度反馈），谁就能在模型能力继续攀升时承接更多智能涌现。验证信号：开源 Harness 与云厂商沙箱在「环境完整性指标」（可用系统调用覆盖率、文件系统一致性、网络栈真实性）上的军备竞赛。

第三个判断：基准测试的下一代标准将不再是静态任务集，而是像 FrontierCS 2 这样「以删除构建任务、以作者代码为基线、以隐藏负载为裁决」的持续演进基准。这会倒逼 Harness 从「过拟合基准」转向「提升通用环境质量」。验证信号：新发布的 Agent 基准是否采用「减法构建 + 作者基线 + 隐藏评测」范式，以及榜单排名与真实研发代理任务成功率的相关性是否显著高于传统基准。

苦涩教训从不承诺捷径，它只指出方向：把工程精力花在扩大模型自主决策的可行空间上，而不是在缩小这个空间的预设规则上打磨。Freehand、FrontierCS 2、dots、Mo、Sage-Interaction 这组看似分散的实践，正在同一条轨迹上汇合——智能体基础设施的终局，不是更聪明的脚手架，而是最透明的环境。
