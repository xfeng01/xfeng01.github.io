---
title: "NeurIPS 2026 Recap: Research Trends and Diffusion Language Models"
description: "Research trends at NeurIPS over the past three years and a closer look at 115 papers on diffusion language models."
date: 2026-12-16
lang: zh
translationKey: NeurIPS2026-Recap
tags:
  - NeurIPS
  - Diffusion Language Models
  - Generative Models
---

上周在 Atlanta 参加了 NeurIPS 2026。七月份写 [ICML Recap](/blog/zh/ICML2026-Recap/) 的时候，主要看了一下 Diffusion Language Models 相关的工作。这次想写得稍微广一些，先看一下过去三年 NeurIPS 研究方向的变化，再单独说一下 DLM。

## 1 NeurIPS 的研究趋势

### 1.1 主会录用论文数两年间接近翻倍

NeurIPS Main Track 录用的论文从 [2024 年的 4,037 篇](https://media.neurips.cc/Conferences/NeurIPS2024/NeurIPS2024-Fact_Sheet.pdf)增加到 [2025 年的 5,290 篇](https://blog.neurips.cc/2025/09/30/reflections-on-the-2025-review-process-from-the-program-committee-chairs/)，今年到了 [7,899 篇](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-main-track-review-process/)。这三年的录用率一直在 25% 左右。

一个方向今年即使比去年多了 50% 的论文，在 Main Track 里的占比也基本没变。所以我更关心各个方向的相对变化。下面是一些关键词在 NeurIPS [2024](https://neurips.cc/Downloads/2024)、[2025](https://neurips.cc/Downloads/2025) 和 [2026](https://neurips.cc/Downloads/2026) 年日程标题里的占比。

<figure style="overflow-x:auto">
<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="过去三年 NeurIPS 日程标题中的关键词占比" viewBox="0 0 720 351" style="display:block;width:100%;min-width:570px;max-width:720px;margin:auto;font:15px system-ui,sans-serif;fill:#233349">
<desc>Agent(s) / Agentic 2.28%, 3.78%, 8.10%. Reasoning 1.95%, 6.24%, 5.27%. Diffusion 6.52%, 6.10%, 5.27%. Flow Matching 0.39%, 0.59%, 1.45%. World Model(s) 0.35%, 0.61%, 1.04%. VLA 0.07%, 0.32%, 0.95%. GRPO / RLVR¹ 0.00%, 0.20%, 0.61%. Diffusion LM² 0.04%, 0.24%, 0.58%</desc>
<path d="M0 37H720 M0 149H720 M0 348H720" stroke="#cbd5e1"/><path d="M0 74H720 M0 111H720 M0 200H720 M0 237H720 M0 274H720 M0 311H720" stroke="#eef2f5"/>
<g font-weight="600"><text x="3" y="24">标题关键词</text><text x="255" y="24" text-anchor="middle">2024</text><text x="436" y="24" text-anchor="middle">2025</text><text x="617" y="24" text-anchor="middle">2026</text></g>
<g><text x="3" y="61">Agent(s) / Agentic</text><text x="3" y="98">Reasoning</text><text x="3" y="135">Diffusion</text><text x="3" y="187">Flow Matching</text><text x="3" y="224">World Model(s)</text><text x="3" y="261">VLA</text><text x="3" y="298">GRPO / RLVR¹</text><text x="3" y="335">Diffusion LM²</text></g>
<g fill="#9fadb9"><path d="M183 56h27.2 M183 93h23.3 M183 130h78.0 M183 182h25.5 M183 219h22.7 M183 256h4.2 M183 293h0.0 M183 330h2.8" fill="none" stroke="#9fadb9" stroke-width="12"/></g>
<g text-anchor="end" style="font-variant-numeric:tabular-nums"><text x="340" y="61">2.28%</text><text x="340" y="98">1.95%</text><text x="340" y="135">6.52%</text><text x="340" y="187">0.39%</text><text x="340" y="224">0.35%</text><text x="340" y="261">0.07%</text><text x="340" y="298">0.00%</text><text x="340" y="335">0.04%</text></g>
<g fill="#547691"><path d="M364 56h45.2 M364 93h74.6 M364 130h72.9 M364 182h38.5 M364 219h39.5 M364 256h20.9 M364 293h13.2 M364 330h15.4" fill="none" stroke="#547691" stroke-width="12"/></g>
<g text-anchor="end" style="font-variant-numeric:tabular-nums"><text x="521" y="61">3.78%</text><text x="521" y="98">6.24%</text><text x="521" y="135">6.10%</text><text x="521" y="187">0.59%</text><text x="521" y="224">0.61%</text><text x="521" y="261">0.32%</text><text x="521" y="298">0.20%</text><text x="521" y="335">0.24%</text></g>
<g fill="#097165"><path d="M545 56h96.8 M545 93h63.0 M545 130h63.0 M545 182h94.7 M545 219h67.8 M545 256h62.2 M545 293h39.6 M545 330h38.2" fill="none" stroke="#097165" stroke-width="12"/></g>
<g text-anchor="end" style="font-variant-numeric:tabular-nums" font-weight="600" fill="#00675f"><text x="702" y="61">8.10%</text><text x="702" y="98">5.27%</text><text x="702" y="135">5.27%</text><text x="702" y="187">1.45%</text><text x="702" y="224">1.04%</text><text x="702" y="261">0.95%</text><text x="702" y="298">0.61%</text><text x="702" y="335">0.58%</text></g>
</svg>
<figcaption>每年按标题去重，共 4,614、5,947 和 9,245 条，包含论文、报告和 workshop。同一标题可以计入多行。上下两组横条的刻度不同。VLA 包含全称。¹ 包含 verifiable reward(s)。² 匹配 Diffusion Language Model(s) 和 Diffusion Large Language Model(s)。</figcaption>
</figure>

### 1.2 LLM Agents 的论文占比增长最快

2024 年，标题里出现 Diffusion 的次数差不多是 Agent 的三倍。今年 Agent 已经超过了 Diffusion 和 Reasoning。这一点和 [NeurIPS Atlas](https://mohammadi.cv/neurips/2026/) 按标题和摘要做的聚类结果也很一致。LLM Agents 的论文占比从去年的 2.9% 增加到了今年的 6.8%，是占比增幅最大的方向。

我觉得更有意思的是[这些 Agent 论文的分布](https://mohammadi.cv/neurips/2026/appendix.html)。做工具调用、网页和 GUI 操作评测的有 113 篇，做可靠性和效率的有 88 篇。长期记忆这个方向，去年只有 7 篇，今年已经有 66 篇了。

### 1.3 评测方法本身成为独立的研究贡献

今年 NeurIPS 把 Datasets & Benchmarks Track 改名为 [Evaluations & Datasets Track](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-evaluations-datasets-track/)，明确把评测方法、工具和审计也纳入了贡献范围。这个 Track 的有效投稿从去年的 2,064 篇增加到了今年的 3,757 篇。

在 Agent 相关的工作里也能看到这个趋势。[AgentAbstain](https://arxiv.org/abs/2607.10059) 评测 Agent 在信息不足时能否暂停执行，[MemContract](https://openreview.net/forum?id=BT1m6pIA81) 把记忆的更新、失效和删除分开来测。以前看一个任务的成功率，很难区分模型究竟在哪一步出了问题。现在这些能力都有了单独的评测。

### 1.4 可验证奖励和训练稳定性成为大模型后训练的重点

按 [NeurIPS Atlas 的分类](https://mohammadi.cv/neurips/2026/appendix.html)，过去一年，使用可验证奖励的 GRPO 类工作在全部论文中的占比从 0.32% 增加到了 0.71%，同期偏好优化从 0.97% 降到了 0.57%。今年大模型后训练里论文最多的一类是 RL 的训练动态和稳定性。

今年的 [Best Papers](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/) 里也有一篇做后训练的工作，[Nemotron-Cascade](https://arxiv.org/abs/2512.13607)。不同任务的 rollout 长度和验证成本差别很大，分阶段做 RL 就可以分别选择训练策略。以前说到多任务训练，我首先想到的是不同任务的数据怎么混合。现在连训练过程本身也可以按任务拆开了。

### 1.5 世界模型与机器人策略学习的结合更加紧密

过去两年，标题里提到 World Model 和 Vision-Language-Action（VLA）的比例分别从 0.35% 和 0.07% 增加到了 1.04% 和 0.95%。

这两个方向有一部分工作已经很难分开了。一类是让模型同时学习预测未来的画面和机器人的动作，比如 [Fast-WAM](https://arxiv.org/abs/2603.16666) 和 [RynnVLA-002](https://openreview.net/forum?id=2uT2MbEwuy)。另一类是把学到的 world model 当作模拟环境，用 RL 训练 VLA，比如 [RAW-Dream](https://openreview.net/forum?id=HhIHL25t1u)。

## 2 Diffusion Language Models

### 2.1 生成顺序与并行解码仍是最大的研究方向

上面那张图里，Diffusion 在标题里的占比连续两年下降，Flow Matching 和 Diffusion LM 的占比却都在上升。这次我整理了 [115 篇 DLM 相关的论文](/blog-data/neurips2026-recap/dlm-papers.csv)，其中有 1 篇 Oral 和 7 篇 Spotlight。按主要研究方向大致分了一下类。

| 方向 | 篇数 | 代表工作 |
| --- | ---: | --- |
| 生成顺序与并行解码 | 20 | [DEMASK](https://arxiv.org/abs/2604.02560)、[PSD](https://arxiv.org/abs/2605.15609) |
| 多模态与应用 | 15 | [Tri-Modal Masked Diffusion](https://openreview.net/forum?id=NBUCuy2uaq)、[Text-Based World Models](https://openreview.net/forum?id=tmE031m5iF) |
| 离散模型与预训练 | 12 | [Quokka](https://openreview.net/forum?id=VV80K0h5rJ)、[From Next-Token to Next-Block](https://arxiv.org/abs/2512.06776) |
| 理论、机制与评估 | 11 | [Reasoning with Undecoded Tokens](https://arxiv.org/abs/2602.03769)、[TUBE](https://openreview.net/forum?id=1P9BKutXbt) |
| 后训练与蒸馏 | 11 | [DiSPO](https://arxiv.org/abs/2602.06462)、[DACA-GRPO](https://openreview.net/forum?id=vjbVsKvLXq) |
| 引导采样与多样性 | 10 | [Denoising Time Matters](https://openreview.net/forum?id=AZvYD2Qmwj)、[SIGMA](https://openreview.net/forum?id=QeHRu4aPnt) |
| 连续表示与 latent diffusion | 10 | [RePlaid](https://arxiv.org/abs/2605.18530)、[Cola DLM](https://arxiv.org/abs/2605.06548) |
| 安全与隐私 | 10 | [CURE](https://openreview.net/forum?id=XF2UgJwAIj)、[LLaDA-Guard](https://openreview.net/forum?id=oIxNRF9huQ) |
| 推理系统与计算复用 | 8 | [EntropyCache](https://arxiv.org/abs/2603.18489)、[Flash-dLLM](https://openreview.net/forum?id=UsksaoFwxx) |
| 纠错与重新采样 | 8 | [Renoise Consistency](https://openreview.net/forum?id=Z2nVkaW60X)、[Frequency-Aware Remasking](https://openreview.net/forum?id=9FRE7icSIG) |

生成顺序和并行解码有 **20 篇**，加上推理系统、纠错与重新采样，一共 36 篇，接近三分之一。排在第二位的是多模态与应用，有 **15 篇**。除了用同一个模型生成文本、图像和语音，也有人开始用 DLM 给 Agent 做 world model。

### 2.2 并行解码研究更加重视端到端推理效率

之前看并行解码的文章，我一般会先看一次 forward pass 平均能生成多少个 tokens。这个数字相同的两个方法，如果每一步要重新计算的位置和读写的数据量不同，实际的速度也可能差很多。

这次看到的 [Flash-dLLM](https://openreview.net/forum?id=UsksaoFwxx) 和 [Polestar](https://openreview.net/forum?id=AsdJ0sPsgT) 都把并行解码和 KV cache 放在一起设计。对这类工作，我会更关注相同生成质量下实际测出来的 latency 和 throughput。

### 2.3 自回归与扩散模型的融合覆盖训练和推理

之前在 ICML 看到的 [WeDLM](https://arxiv.org/abs/2512.22737) 已经在复用 AR 的 causal attention 和 KV cache。今年 NeurIPS 上，这种结合有两个方向。

[From Next-Token to Next-Block](https://arxiv.org/abs/2512.06776) 和 [FLARE](https://openreview.net/forum?id=jqyH7mRtP7) 从预训练好的 AR 模型出发，把它转成 DLM。[Orthrus](https://openreview.net/forum?id=fwaVRSuVPd) 和 [BASTION](https://openreview.net/forum?id=bggNOfjAjb) 则保留 AR 模型，用 diffusion 并行生成候选 tokens，加速 AR 推理。

### 2.4 去噪轨迹为后训练与安全对齐提供了新的信号

一段文本可以按很多种顺序生成。即使最后的答案相同，中间每一步做的决定也可能很不一样。

做 RL 的 [DiSPO](https://arxiv.org/abs/2602.06462) 和 [DACA-GRPO](https://openreview.net/forum?id=vjbVsKvLXq) 都尝试利用中间状态来做 credit assignment。这 115 篇里唯一的 Oral [CURE](https://openreview.net/forum?id=XF2UgJwAIj) 则在回答还没生成完的时候估计风险，利用 DLM 可以修改已有 tokens 的特点做安全对齐。

### 2.5 连续扩散语言模型形成了两条文本表示路线

我个人最感兴趣的还是 Continuous DLM。这次整理到的 10 篇里，有 7 篇直接在 token 的连续表示上做生成，包括 [ELF](https://arxiv.org/abs/2605.10938)、[LangFlow](https://arxiv.org/abs/2604.11748) 和 [RePlaid](https://arxiv.org/abs/2605.18530)。另外 3 篇，[Cola DLM](https://arxiv.org/abs/2605.06548)、[LDLM](https://arxiv.org/abs/2605.07933) 和 [DiLaDiff](https://openreview.net/forum?id=l1EueDpKBW)，用 encoder 把文本映射到 latent space，再学习 latent 的分布。

从 ICML 到 NeurIPS，我自己关心的问题也有了一点变化。之前我想得比较多的是，给定一串 tokens，哪些可以并行生成，哪些需要按顺序生成。现在我觉得，**选择用什么变量来表示一段文本，也会影响其中有多少依赖需要通过生成顺序来解决。** 这和我最近在 [ABAB vs. BAAB](/blog/zh/abab-baab/) 里讨论的问题刚好联系起来了。
