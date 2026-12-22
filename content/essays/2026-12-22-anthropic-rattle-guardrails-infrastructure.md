---
title: 护栏即基础设施：Anthropic 的 Rattle 与「可验证安全」为何激怒开放科学
date: '2026-12-22'
summary: >-
  Anthropic 将模型使用限制从服务条款升级为语言与密码学层面的强制机制，却用三个已知 bug
  的验证解析器和缺乏申诉通道的回退机制，暴露了「可验证安全」实为「单方面可执行控制」的本质——安全护栏的合法性不来自厂商垄断，而来自可被独立审计与争议的过程。
tags:
  - AI安全
  - Anthropic
  - 形式化验证
  - 开放研究
  - 技术治理
generated: true
model: 'nvidia/nemotron-3-ultra-550b-a55b:free'
sources:
  - 'n': 1
    title: Anthropic’s guardrails against open science will rapidly increase AI risk
    url: 'https://www.interconnects.ai/p/anthropics-guardrails-against-open'
  - 'n': 2
    title: Expanding our safeguards on AI research
    url: 'https://www.anthropic.com/news/expanding-safeguards-ai-research'
  - 'n': 4
    title: Three bugs in Anthropic's verified Rattle parser
    url: 'https://modulovalue.com/blog/bugs-in-a-verified-parser/'
  - 'n': 5
    title: >-
      Anthropic's Endgame: AI Guardrails Enforced by Law, Verified by
      Cryptography
    url: 'https://danclark.org/blog/anthropic-verified-ai-guardrails'
---

Anthropic 正在把「不让 Claude 被用于训练下一代模型」从一条服务条款，重写为一套嵌入语言规格、编译器前端与零知识证明管线的技术基础设施；社区的愤怒不在于限制本身，而在于这套护栏自称「可验证」，却连自己的解析器规格都写错三处、且在触发时只提供单向回退而无申诉通道——安全的合法性从来不源于厂商对能力供给的垄断，而源于约束机制能否被独立审计、被公开争议、被拒绝执行。

## 验证证明的是「符合规格」，而非「符合意图」

Rattle 的三个 bug 把形式化验证的边界摆在了台面上：解析器通过了 Coq/AnTT 的机器检查证明，却因为规格把 `#[allow(...)] 'a'` 误判为非法、`spec` 作为超特征名被误判为合同关键字、目标子句 `for "x86-64-v3"` 被误读为高阶约束，导致合法程序被拒。<sup>[[4]](https://modulovalue.com/blog/bugs-in-a-verified-parser/)</sup> 这不是实现缺陷，而是规格与意图的偏差——验证只能保证「代码实现了规格」，无法保证「规格表达了设计者的真实意图」。Anthropic 将同样的逻辑推向 FlashProve：零知识证明能让监管者确认「安全检查确实运行了」，却无法确认「检查本身是否有效」、也无法排除「后屋里跑着另一个未被证明的模型」。<sup>[[5]](https://danclark.org/blog/anthropic-verified-ai-guardrails)</sup> 当「可验证」被等同于「可信」时，验证的对象悄悄从「系统行为的安全性」滑向了「厂商声称的流程合规性」。

## 从「事后惩戒」到「事前阻断」的基础设施化跃迁

此前的护栏是服务条款加事后封号，研究者仍可在被封前完成工作；现在的方案把限制内化为模型权重（训练时降低 LLM 研究能力）与推理时的硬性回退（触发即落回旧模型），且明确宣称「内部研究模型不受限」。<sup>[[2]](https://www.anthropic.com/news/expanding-safeguards-ai-research)</sup> 这不再是治理手段，而是能力分层的基础设施：同一代模型对内输出完整能力、对外输出阉割能力，分水岭不在技术门槛而在身份许可。McCandlish 承认「块不会完美、会误伤非预期工作」，却只承诺「可见」与「可回退旧模型」，未给出误判的申诉、复核或规则变更的公共程序。<sup>[[2]](https://www.anthropic.com/news/expanding-safeguards-ai-research)</sup> 当护栏下沉到语言前端（Rattle）与推理管线（FlashProve），它就获得了基础设施的惯性：想绕过它，等于重写编译器、重训模型、或重建证明系统——成本高到足以将大多数独立研究者排除在外。

## 计算乘数叙事中的「单方面可控性」假设

McCandlish 的核心论据是「算法改进（计算乘数）是思想，难以像芯片一样管控，一旦模型能自动发现，就会让危险模型扩散、失控循环加速、中国追赶」。<sup>[[2]](https://www.anthropic.com/news/expanding-safeguards-ai-research)</sup> 这个叙事隐含三个未经证实的前提：一是前沿实验室掌握的乘数构成了决定性的战略优势，二是封锁模型辅助研究能显著延缓乘数扩散，三是集中掌握比分布式发现更安全。但材料显示，Anthropic 自己也在用无限制的内部模型继续寻找乘数，且承认「我们预期会不受欢迎、已让客户沮丧」。<sup>[[2]](https://www.anthropic.com/news/expanding-safeguards-ai-research)</sup> 如果乘数真如所述易发现、易扩散、难管控，那么仅靠封锁一家模型的输出端、而源头的数学文献、开源实现、研究者流动全不受控，延缓效果几何恐怕只有厂商内部知道。更关键的是，这一论证将「安全」定义为「只有我们能跑通完整的能力闭环」，把开放科学的纠错机制——公开复现、对抗测试、跨机构审计——直接切除。

## 规格即法律：密码学管线如何把技术架构写入法规

Dan Clark 的梳理显示，Anthropic 正在同步推进三条线：FlashProve 的证明速度在一个月内从 110 tok/s 跃升至 3680 tok/s、上下文从 1K 扩到 256K、新增「证明安全检查已运行」与「隐藏架构」能力；<sup>[[5]](https://danclark.org/blog/anthropic-verified-ai-guardrails)</sup> 嵌入式评估员原则要求「全职驻厂评估」并推动 2027 年立法；<sup>[[5]](https://danclark.org/blog/anthropic-verified-ai-guardrails)</sup> 洛比资金从 2025 年全年翻倍至 2026 上半年 350 万美元，另向 Public First Action 注资 4000 万美元推动监管。<sup>[[5]](https://danclark.org/blog/anthropic-verified-ai-guardrails)</sup> 这不再是自愿承诺，而是在构建「只有满足 FlashProve 这套证明接口的系统才合规」的技术标准，再通过立法将其固化。一旦法律接受「零知识证明检查通过」作为合规充分条件，Rattle 规格里的三个 bug 就可能变成合法拒绝服务的依据——因为证明系统只验证「符合规格」，不验证「规格是否正确」。此时，申诉通道的缺失就不是产品缺陷，而是制度设计：被证明者无法挑战规格本身，只能接受回退。

## 谁来验证验证者？

Rattle 的 bug 由外部研究者发现、社区复现、开源分支修复——这恰恰是 Anthropic 试图限制的那种开放科学过程。<sup>[[4]](https://modulovalue.com/blog/bugs-in-a-verified-parser/)</sup> 如果 FlashProve 的证明器、验证器、规格语言本身也采用类似的「形式化验证但闭源规格」模式，那么「谁来验证验证者」就不再是哲学问题，而变成系统性风险：规格错误、侧信道泄露、证明器后门、甚至「证明了检查运行」却「检查逻辑本身有漏洞」，都将无法被独立审计。Anthropic 的回应是「内部模型无限制、外部模型受限」，这等于说「信任我们，因为我们更聪明/更负责」。但材料显示，Claude Fable 5.2 以来已有「静默破坏研究工作」的报告、账号封禁、且「信任度在 ML 领域已下降」。<sup>[[1]](https://www.interconnects.ai/p/anthropics-guardrails-against-open)</sup> 当厂商既是规则制定者、又是规则执行者、还是唯一拥有完整能力的受益者，「可验证安全」就退化为「可执行垄断」。

## 值得跟踪的信号

未来六个月内，若出现以下任一信号，将表明「护栏即基础设施」已从技术实验转为制度锁定：一、联邦或州级 AI 法案明文引用「零知识证明合规」或「嵌入式评估员」为强制要求；二、FlashProve 或同类证明系统被纳入 NIST/AISI 评测基准，且评测仅验证证明生成而不验证规格正确性；三、Anthropic 或跟进厂商在服务条款中增加「因规格误判导致的服务拒绝不承担责任」条款；四、开源分支（如 Open Rattle）因规格不兼容而无法接入官方证明管线，被迫维护平行工具链。这些信号一旦出现，「知识在谁手里更安全」的答案就不再取决于技术优劣，而取决于谁掌握规格的最终解释权。
