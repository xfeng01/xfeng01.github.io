---
title: "NeurIPS 2026 Recap: Research Trends and Diffusion Language Models"
description: "Research trends at NeurIPS over the past three years and a closer look at 115 papers on diffusion language models."
date: 2026-12-16
lang: en
translationKey: NeurIPS2026-Recap
topic: Recaps
tags:
  - NeurIPS
  - Diffusion Language Models
  - Generative Models
---

I was in Atlanta last week for NeurIPS 2026. My [ICML recap](/blog/ICML2026-Recap/) in July focused mostly on diffusion language models. This time I'd like to start with a few shifts in research at NeurIPS over the past three years, then come back to DLMs.

## 1 Research Trends at NeurIPS

### 1.1 Main Track Acceptances Nearly Doubled in Two Years

The NeurIPS main track grew from [4,037 papers in 2024](https://media.neurips.cc/Conferences/NeurIPS2024/NeurIPS2024-Fact_Sheet.pdf) to [5,290 in 2025](https://blog.neurips.cc/2025/09/30/reflections-on-the-2025-review-process-from-the-program-committee-chairs/) and [7,899 this year](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-main-track-review-process/). The acceptance rate stayed around 25% throughout.

A research area could have 50% more papers than last year and barely change its share of the main track. I was more interested in which areas grew faster than the conference itself. Here's how often a few terms appeared in titles across the NeurIPS programs for [2024](https://neurips.cc/Downloads/2024), [2025](https://neurips.cc/Downloads/2025) and [2026](https://neurips.cc/Downloads/2026).

<figure style="overflow-x:auto">
<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Keyword shares in NeurIPS program titles" viewBox="0 0 720 351" style="display:block;width:100%;min-width:570px;max-width:720px;margin:auto;font:15px system-ui,sans-serif;fill:#233349">
<desc>Agent(s) / Agentic 2.28%, 3.78%, 8.10%. Reasoning 1.95%, 6.24%, 5.27%. Diffusion 6.52%, 6.10%, 5.27%. Flow Matching 0.39%, 0.59%, 1.45%. World Model(s) 0.35%, 0.61%, 1.04%. VLA 0.07%, 0.32%, 0.95%. GRPO / RLVR¹ 0.00%, 0.20%, 0.61%. Diffusion LM² 0.04%, 0.24%, 0.58%</desc>
<path d="M0 37H720 M0 149H720 M0 348H720" stroke="#cbd5e1"/><path d="M0 74H720 M0 111H720 M0 200H720 M0 237H720 M0 274H720 M0 311H720" stroke="#eef2f5"/>
<g font-weight="600"><text x="3" y="24">Title keyword</text><text x="255" y="24" text-anchor="middle">2024</text><text x="436" y="24" text-anchor="middle">2025</text><text x="617" y="24" text-anchor="middle">2026</text></g>
<g><text x="3" y="61">Agent(s) / Agentic</text><text x="3" y="98">Reasoning</text><text x="3" y="135">Diffusion</text><text x="3" y="187">Flow Matching</text><text x="3" y="224">World Model(s)</text><text x="3" y="261">VLA</text><text x="3" y="298">GRPO / RLVR¹</text><text x="3" y="335">Diffusion LM²</text></g>
<g fill="#9fadb9"><path d="M183 56h27.2 M183 93h23.3 M183 130h78.0 M183 182h25.5 M183 219h22.7 M183 256h4.2 M183 293h0.0 M183 330h2.8" fill="none" stroke="#9fadb9" stroke-width="12"/></g>
<g text-anchor="end" style="font-variant-numeric:tabular-nums"><text x="340" y="61">2.28%</text><text x="340" y="98">1.95%</text><text x="340" y="135">6.52%</text><text x="340" y="187">0.39%</text><text x="340" y="224">0.35%</text><text x="340" y="261">0.07%</text><text x="340" y="298">0.00%</text><text x="340" y="335">0.04%</text></g>
<g fill="#547691"><path d="M364 56h45.2 M364 93h74.6 M364 130h72.9 M364 182h38.5 M364 219h39.5 M364 256h20.9 M364 293h13.2 M364 330h15.4" fill="none" stroke="#547691" stroke-width="12"/></g>
<g text-anchor="end" style="font-variant-numeric:tabular-nums"><text x="521" y="61">3.78%</text><text x="521" y="98">6.24%</text><text x="521" y="135">6.10%</text><text x="521" y="187">0.59%</text><text x="521" y="224">0.61%</text><text x="521" y="261">0.32%</text><text x="521" y="298">0.20%</text><text x="521" y="335">0.24%</text></g>
<g fill="#097165"><path d="M545 56h96.8 M545 93h63.0 M545 130h63.0 M545 182h94.7 M545 219h67.8 M545 256h62.2 M545 293h39.6 M545 330h38.2" fill="none" stroke="#097165" stroke-width="12"/></g>
<g text-anchor="end" style="font-variant-numeric:tabular-nums" font-weight="600" fill="#00675f"><text x="702" y="61">8.10%</text><text x="702" y="98">5.27%</text><text x="702" y="135">5.27%</text><text x="702" y="187">1.45%</text><text x="702" y="224">1.04%</text><text x="702" y="261">0.95%</text><text x="702" y="298">0.61%</text><text x="702" y="335">0.58%</text></g>
</svg>
<figcaption>Shares of 4,614, 5,947 and 9,245 distinct titles, including papers, talks and workshops. Rows can overlap. The top three rows and the bottom five use different bar scales. VLA includes the full phrase. ¹ Includes verifiable reward(s). ² Matches Diffusion Language Model(s) and Diffusion Large Language Model(s).</figcaption>
</figure>

### 1.2 The Share of Papers on LLM Agents More Than Doubled

In 2024, roughly three times as many titles mentioned diffusion as agents. This year, agents overtook both diffusion and reasoning. The [NeurIPS Atlas](https://mohammadi.cv/neurips/2026/), which groups papers by title and abstract, tells a similar story. The share of papers on LLM agents rose from 2.9% to 6.8% in a year, the largest increase of any area.

I found the [breakdown within agent research](https://mohammadi.cv/neurips/2026/appendix.html) particularly interesting. There were 113 papers on benchmarks for tool use, web tasks and GUI interaction, and 88 on reliability and efficiency. Long-term memory alone went from 7 papers last year to 66 this year.

### 1.3 NeurIPS Recognizes Evaluation Methods as Research Contributions

NeurIPS renamed the Datasets & Benchmarks track [Evaluations & Datasets](https://blog.neurips.cc/2026/12/04/reflections-on-the-neurips-2026-evaluations-datasets-track/) this year, explicitly recognizing evaluation methods, tools and audits as contributions in their own right. Valid submissions to the track rose from 2,064 to 3,757 in a year.

You can see this shift in the agent papers too. [AgentAbstain](https://arxiv.org/abs/2607.10059) tests whether agents hold off on acting when information is missing. [MemContract](https://openreview.net/forum?id=BT1m6pIA81) evaluates memory updates, expiration and deletion separately. A single task success rate makes it hard to tell where an agent went wrong. We're starting to get separate evaluations for those abilities.

### 1.4 Verifiable Rewards and Training Stability Are Priorities in LLM Post-Training

In the [Atlas breakdown](https://mohammadi.cv/neurips/2026/appendix.html), GRPO-style methods with verifiable rewards grew from 0.32% to 0.71% of all papers over the past year. Preference optimization fell from 0.97% to 0.57%. The largest topic in LLM post-training this year was the dynamics and stability of RL training.

[Nemotron-Cascade](https://arxiv.org/abs/2512.13607), one of this year's [best papers](https://blog.neurips.cc/2026/12/08/neurips-2026-best-paper-awards/), is a good example of how the task shapes post-training. Rollout lengths and verification costs vary considerably across tasks. I used to think about multitask training mostly in terms of the data mixture. Here the authors give each domain its own RL stage and training strategy.

### 1.5 World Models and Robot Policy Learning Are Converging

Over the past two years, the share of titles mentioning world models rose from 0.35% to 1.04%. For vision-language-action models (VLAs), it rose from 0.07% to 0.95%.

Some of these papers fit equally well in both groups. [Fast-WAM](https://arxiv.org/abs/2603.16666) and [RynnVLA-002](https://openreview.net/forum?id=2uT2MbEwuy) train models to predict both future observations and robot actions. Another approach, illustrated by [RAW-Dream](https://openreview.net/forum?id=HhIHL25t1u), uses a learned world model as the environment for training a VLA with RL.

## 2 Diffusion Language Models

### 2.1 Generation Order and Parallel Decoding Remain the Largest Topic

In the chart above, the share of titles mentioning diffusion fell two years in a row, while the shares for flow matching and diffusion LMs both rose. I put together a list of [115 DLM papers](/blog-data/neurips2026-recap/dlm-papers.csv), including one oral and seven spotlights. Here's a rough breakdown by topic.

| Topic | Papers | Representative work |
| --- | ---: | --- |
| Generation order and parallel decoding | 20 | [DEMASK](https://arxiv.org/abs/2604.02560), [PSD](https://arxiv.org/abs/2605.15609) |
| Multimodal models and applications | 15 | [Tri-Modal Masked Diffusion](https://openreview.net/forum?id=NBUCuy2uaq), [Text-Based World Models](https://openreview.net/forum?id=tmE031m5iF) |
| Discrete models and pretraining | 12 | [Quokka](https://openreview.net/forum?id=VV80K0h5rJ), [From Next-Token to Next-Block](https://arxiv.org/abs/2512.06776) |
| Theory, mechanisms and evaluation | 11 | [Reasoning with Undecoded Tokens](https://arxiv.org/abs/2602.03769), [TUBE](https://openreview.net/forum?id=1P9BKutXbt) |
| Post-training and distillation | 11 | [DiSPO](https://arxiv.org/abs/2602.06462), [DACA-GRPO](https://openreview.net/forum?id=vjbVsKvLXq) |
| Guided sampling and diversity | 10 | [Denoising Time Matters](https://openreview.net/forum?id=AZvYD2Qmwj), [SIGMA](https://openreview.net/forum?id=QeHRu4aPnt) |
| Continuous representations and latent diffusion | 10 | [RePlaid](https://arxiv.org/abs/2605.18530), [Cola DLM](https://arxiv.org/abs/2605.06548) |
| Safety and privacy | 10 | [CURE](https://openreview.net/forum?id=XF2UgJwAIj), [LLaDA-Guard](https://openreview.net/forum?id=oIxNRF9huQ) |
| Inference systems and reuse | 8 | [EntropyCache](https://arxiv.org/abs/2603.18489), [Flash-dLLM](https://openreview.net/forum?id=UsksaoFwxx) |
| Error correction and resampling | 8 | [Renoise Consistency](https://openreview.net/forum?id=Z2nVkaW60X), [Frequency-Aware Remasking](https://openreview.net/forum?id=9FRE7icSIG) |

I counted **20 papers** on generation order and parallel decoding. Adding inference systems, error correction and resampling brings the total to 36, nearly a third of the list. The second-largest individual group was multimodal models and applications, with **15 papers**. These range from generating text, images and speech with a single model to using a DLM as a world model for agents.

### 2.2 Parallel Decoding Research Is Shifting Toward End-to-End Efficiency

When I read a paper on parallel decoding, I used to look first at the average number of tokens generated per forward pass. Two methods with the same average can run at very different speeds depending on how many positions they recompute and how much data they move at each step.

Both [Flash-dLLM](https://openreview.net/forum?id=UsksaoFwxx) and [Polestar](https://openreview.net/forum?id=AsdJ0sPsgT) design their decoding strategies around KV caching. For this line of work, I'm more interested in the latency and throughput the authors measure at comparable generation quality.

### 2.3 Hybrid Approaches Span Training and Inference

At ICML, [WeDLM](https://arxiv.org/abs/2512.22737) was already reusing causal attention and KV caching from autoregressive models. At NeurIPS, I saw two ways of combining the two model families.

[From Next-Token to Next-Block](https://arxiv.org/abs/2512.06776) and [FLARE](https://openreview.net/forum?id=jqyH7mRtP7) start with a pretrained AR model and convert it into a DLM. [Orthrus](https://openreview.net/forum?id=fwaVRSuVPd) and [BASTION](https://openreview.net/forum?id=bggNOfjAjb) keep the AR model and use diffusion to draft tokens in parallel, speeding up AR inference.

### 2.4 Denoising Trajectories Provide Signals for Post-Training and Safety

A DLM can generate the same text in many different orders. Two identical answers can come from quite different decisions along the way.

[DiSPO](https://arxiv.org/abs/2602.06462) and [DACA-GRPO](https://openreview.net/forum?id=vjbVsKvLXq) use intermediate states for credit assignment in RL. [CURE](https://openreview.net/forum?id=XF2UgJwAIj), the one oral on my list, estimates risk while a response is still taking shape and uses the DLM's ability to revise earlier tokens to steer it toward a safer completion.

### 2.5 Continuous DLMs Follow Two Approaches to Text Representation

Continuous DLMs are still the part of the field I'm most interested in. Seven of the ten papers in this group work directly with continuous representations of individual tokens, including [ELF](https://arxiv.org/abs/2605.10938), [LangFlow](https://arxiv.org/abs/2604.11748) and [RePlaid](https://arxiv.org/abs/2605.18530). The other three, [Cola DLM](https://arxiv.org/abs/2605.06548), [LDLM](https://arxiv.org/abs/2605.07933) and [DiLaDiff](https://openreview.net/forum?id=l1EueDpKBW), use an encoder to map text into a latent space and learn a distribution over those latents.

My own interests have shifted a bit since ICML. In July I was thinking mostly about which tokens we could generate in parallel and which ones we'd have to generate in sequence. I now think **the way we represent text also affects how much of the dependence between tokens we have to handle through generation order.** That's the idea I explored recently in [ABAB vs. BAAB](/blog/abab-baab/).
