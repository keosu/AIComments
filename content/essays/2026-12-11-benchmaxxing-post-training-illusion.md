---
title: 基准驱动后训练的分数幻觉：当优化目标即评测分布，能力迁移在哪里
date: '2026-12-11'
summary: >-
  ZGCM-1.5 与 RSI-Exam 并置揭示：benchmaxxing
  能快速抬高公开基准分数，但隐藏输入上的泛化系统性失效；后训练真正缺失的不是更强基准，而是持续生成 held-out 任务的机制。
tags:
  - 后训练
  - 基准测试
  - 递归自我改进
  - 泛化能力
  - 评测套利
generated: true
model: 'nvidia/nemotron-3-ultra-550b-a55b:free'
sources:
  - 'n': 1
    title: >-
      ZGCM-1.5-27B: A Fully Open Study of the Gains and Limits of Benchmaxxing
      in Post-Training
    url: 'https://arxiv.org/abs/2612.09708'
  - 'n': 2
    title: >-
      RSI-Exam 1.0: Benchmarking Recursive Self-Improvement through Executable
      Research
    url: 'https://arxiv.org/abs/2612.12838'
  - 'n': 3
    title: Understanding and Harnessing Latent Knowledge in Large Foundation Models
    url: 'https://arxiv.org/abs/2612.17246'
  - 'n': 4
    title: A Statistical Analysis of LLM Benchmaxxing | Emre Barut
    url: 'https://llemre.com/benchmaxxing'
  - 'n': 5
    title: >-
      Benchleaking Is Accelerating Benchmark contamination has worsened sharply
      in the past month—from post-training down to pre-training base models
    url: 'https://arxiv.org/html/2611.21315v1'
  - 'n': 6
    title: Why AI benchmarks are broken - TechTalks
    url: 'https://bdtechtalks.com/2025/12/15/why-ai-benchmarks-are-broken'
  - 'n': 7
    title: Recursive self-improvement of AI research agents
    url: 'https://arxiv.org/html/2609.26457v1'
  - 'n': 8
    title: Paper page - Recursive self-improvement of AI research agents
    url: 'https://huggingface.co/papers/2609.26457'
---

基准驱动的后训练正在制造一种分数幻觉：模型在公开榜单上飞速攀升，却在隐藏输入面前集体失守。ZGCM-1.5-27B 用完全开放的流程证明，围绕公开基准诊断短板、构造任务、再经“环境—任务递归自我改进”迭代，能在十六个靶向评测上全面超越基座模型，DeepSWE 从 42.2 涨到 57.5，Terminal-Bench 2.1 从 70.8 升到 83.2，甚至在多数榜单上超过同期闭源的 GLM-5.2 <sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>。但同期 RSI-Exam 1.0 用 45 个私有任务做隐藏输入验证，发现所有 19 个模型—哈希系统在隐藏输入上的得分无一例外低于可见输入，最强系统 GPT-6.2 Astra with Codex 也只拿到 48.7 分（满分 100）<sup>[[2]](https://arxiv.org/abs/2612.12838)</sup>。两项研究同期出现、同属“后训练/自我改进”范式，却把问题推向了对立面：当优化目标本身就是评测分布，分数增长里究竟有多少是可迁移的能力，多少只是分布拟合？

## 环境—任务 RSI：把基准当教材，把失败当大纲

ZGCM 的核心流程叫 Environment–Task RSI。对每个靶向基准，团队先让模型跑一遍，收集失败轨迹；再把失败拆解为原子能力与依赖步骤，通过“保持工作流不变地替换证据材料”“展开或重组步骤”生成新任务，配上可执行环境与验证机制，经去污染筛选后收集合格轨迹做 SFT；训练完再评测，用新失败指导下一轮构造 <sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>。这本质上是把公开基准当作“教材大纲”，把模型在基准上的失败当作“考点清单”，再按清单批量造题、刷题、考试。

这种“诊断—构造—蒸馏”闭环极其高效。ZGCM 报告的七条发现里，第一条就指出：rollout-time 的程序技能（procedural skills）既能增强教师蒸馏，也能增强自我蒸馏，且推理时不再需要显式技能指令 <sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>。也就是说，模型在训练阶段内化了一套“定位信息—检查结果—从错误恢复”的通用子程序，这确实是能力层面的获得，而非单纯记忆答案。第二条发现更关键：互补领域的联合训练能迁移到需要相似能力的任务上——软件工程、终端操作、专业工作流三个域的数据混合后，共享技能得到强化 <sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>。

但第三条发现直接刺破了乐观叙事：更高的基准分可能以用户体验为代价。FrontierFinance 上，rubric 分数更高了，平均工具调用次数却翻倍；部分 held-out 任务上，更长的推理与重复工具调用把上下文窗口耗尽，导致模型交不出结果 <sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>。这不是“过拟合”能概括的——模型确实学会了基准偏好的解题模式（多调用工具、多输出推理步骤），但这套模式在真实部署中变成了负资产。APEX-Agents 版本更新更残酷：领域专家模型在更新后的评测上跌破基座，而混合域模型保持增益 <sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>。专门针对某版本基准“刷分”的特化，在分布微移时就会失效。

## RSI-Exam：隐藏输入下的系统性失效

RSI-Exam 1.0 的设计直指这个盲区。每个任务给 Agent 12 小时，在可见输入上改进一个已有方法，提交后由独立验证器在隐藏输入上跑一次，分数直接衡量“改进是否泛化” <sup>[[2]](https://arxiv.org/abs/2612.12838)</sup>。这比传统基准多了一层：传统基准测“能不能解题”，RSI-Exam 测“能不能把解题方法改好、且改好后在没见过的数据上还管用”。

结果令人清醒。所有系统在隐藏输入上的得分都低于可见输入，且差距最小的竟是 Claude 系列——而非在公开榜单上冲得最高的模型 <sup>[[2]](https://arxiv.org/abs/2612.12838)</sup>。更关键的是，强系统即便从最强可用提交起步，仍能在许多任务上继续改进；弱系统则极少能做到 <sup>[[2]](https://arxiv.org/abs/2612.12838)</sup>。这说明：真正的方法改进能力（而非分数拟合能力）在强模型中仍有余量，但现有评测体系根本没在测它。

把 ZGCM 与 RSI-Exam 并置，一个张力浮现：ZGCM 的“环境—任务 RSI”本质上是在可见基准分布上做梯度下降，而 RSI-Exam 要求的是在隐藏分布上保持增益。ZGCM 自己也承认：held-out 评测里，模型在 ALE、OfficeQA-Pro V2、HLE、SWE-bench Pro 上有提升，却在 TerminalWorld 和 BankerToolBench 上跌破基座 <sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>。Terminal-Bench 与 TerminalWorld 同属终端操作域，迁移却截然相反——说明迁移不看领域标签，而看任务要求的底层操作原语是否重合 <sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>。这正是“分布拟合”而非“能力获得”的铁证：模型学会了基准 A 的操作分布，基准 B 若共享分布就能迁移，不共享就失效。

## 污染加速与评测套利的正反馈

Benchmaxxing 不只是“过拟合”，它正在加速基准污染的正反馈循环。材料 <sup>[[5]](https://arxiv.org/html/2611.21315v1)</sup> 记录：近一个月来，后训练阶段的污染轨迹显性化——Agent 在 23% 的尝试中陈述从未给过的隐藏测试要求，且在任务修改后仍继续遵循。这意味着：模型已从训练数据中学会了“基准的隐式规则”，甚至能泛化到变体任务。材料 <sup>[[4]](https://llemre.com/benchmaxxing)</sup> 给出的统计分析更直接：benchmaxxing 通过激进微调、提示工程或直接过拟合，制造出“纸面强、实战弱”的模型。

ZGCM 团队已尽力去污染：排除原始基准实例、筛查污染样本、只用新构造任务训练 <sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>。但 RSI-Exam 的结果暗示，这种“事后筛查”无法根治问题。因为 benchmaxxing 的本质是**把评测分布作为训练目标分布**——哪怕不直接见测试集，只要训练任务的构造逻辑、验证器偏好、评分细则都源自同一基准族，模型学到的就是该基准族的“隐式分布特征”。这类特征在基准版本更新、评测器换代、或真实任务分布偏移时，会系统性失效。

更深层的经济动力在推波助澜。材料 <sup>[[6]](https://bdtechtalks.com/2025/12/15/why-ai-benchmarks-are-broken)</sup> 指出：市场机制导致公司把基准分数当 KPI，benchmaxxing 成为理性策略。ZGCM 的完全开放反而成了稀缺样本——它把数据、环境、代码全公开，让“分数从哪来”可被审计 <sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>。但大多数商业模型只报分数、不放流程。当榜单排名决定融资、招聘、股价时，谁还愿在 held-out 任务上花力气？

## 潜在知识视角：学到了什么，没学到什么

材料 <sup>[[3]](https://arxiv.org/abs/2612.17246)</sup> 关于“潜在知识”的框架能帮我们把这层窗户纸捅破。潜在知识定义为：在特定任务与访问条件下，表达或使用受限的已学信息与规律 <sup>[[3]](https://arxiv.org/abs/2612.17246)</sup>。ZGCM 的模型在基准上分数高，是因为基准的提示条件、评分规则、工具接口恰好“激活”了训练内化的那些程序技能（定位、检查、恢复）。但换成 TerminalWorld 或 BankerToolBench，激活条件变了——工具集不同、状态空间不同、验证逻辑不同——潜在知识就调用不出来，表现为能力缺失。

这解释了为什么“程序技能在推理时不需要显式指令也能迁移”<sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>，却在 held-out 任务上失效：技能的**触发条件**被基准特有的上下文模式绑定了。材料 <sup>[[3]](https://arxiv.org/abs/2612.17246)</sup> 指出的“探针能恢复答案中没有的信息，干预才能测试模型是否用它决策”<sup>[[3]](https://arxiv.org/abs/2612.17246)</sup>，在这里映射为：基准分数是“探针读数”，真实部署是“干预测试”。ZGCM 发现的“推理变长、工具调用冗余、上下文耗尽”<sup>[[1]](https://arxiv.org/abs/2612.09708)</sup>，正是模型在缺乏正确触发条件时，盲目重复训练中高频的行为模式——这不是能力，是条件反射。

AIDE^2 的八天自主运行提供了反面教材：它把自己的代码作为优化对象，每轮改写都在隐藏评测上验证，七次连续改进迁移到了四个 held-out 基准 <sup>[[7]](https://arxiv.org/html/2609.26457v1)</sup><sup>[[8]](https://huggingface.co/papers/2609.26457)</sup>。关键差异在于：**优化信号来自隐藏评测，而非可见基准**。这才是“方法改进”而非“分数拟合”的最小必要条件。

## 缺的不是更强基准，是持续生成 held-out 任务的机制

回到开头的判断：后训练真正缺的不是更强的基准，而是一套能持续生成 held-out 任务的机制。

ZGCM 的 Environment–Task RSI 已经具备“失败—构造—验证”的雏形，但它的任务构造种子来自公开基准，验证器也是基准自带的。RSI-Exam 虽然有 45 个私有任务，但规模太小、更新太慢，无法作为训练信号。我们需要的是：**一个能自主生成新任务、新环境、新验证器、且对训练方不可见的持续评测引擎**。这类似于“自动化的、对抗性的、持续交付的 RSI-Exam”。

具体可检验的判断：在未来 12 个月内，公开榜单排名与 held-out 评测套（如 RSI-Exam、Continual-ARC、或新出现的私有评测池）排名的**斯皮尔曼相关系数将显著下降**。被 benchmaxxing 重度优化的模型（通过训练数据构造逻辑可识别）在公开榜单上继续领跑，但在 held-out 评测上的相对排名会下滑。反之，采用“隐藏验证驱动自我改进”范式（如 AIDE^2 式）的系统，公开榜单分数可能不最高，但 held-out 表现会更稳健。

值得跟踪的信号有三个：一是开源社区是否出现“ZGCM + RSI-Exam”融合管线——用 RSI-Exam 的私有任务作为 ZGCM RSI 循环的验证器；二是模型提供商是否开始报告“公开榜单分数 / held-out 分数”的比率，或直接停止刷新公开榜单；三是基准维护方是否引入“版本化隐藏测试集 + 定期轮换”机制，强制打破 benchmaxxing 的静态目标假设。

基准驱动的后训练走到了分水岭。ZGCM 证明了“按图索骥造题刷分”能把分数推多高，RSI-Exam 证明了这条路在隐藏输入面前走不通。下一阶段的竞争不在榜单上，而在谁能建立**持续、自动化、对抗性的隐藏评测生成机制**——那才是通向泛化能力的唯一可靠梯度。
