---
title: "Some Thoughts on Denoiser Parameterization and Training in Continuous Diffusion Language Models"
description: "A comparison of latent prediction, posterior prediction, and their learning objectives in continuous language diffusion."
date: 2026-12-13
lang: zh
translationKey: denoiser-parameterization
tags:
  - Diffusion Models
  - Language Models
  - Representation Learning
---

之前在阅读 Continuous Diffusion Language Models 相关论文的时候，我注意到不同的文章在 denoiser 的设计和训练目标上采用了不同的方式。例如，LangFlow [1] 采用 Posterior Prediction + CE，Plaid [2] 和 RePlaid [3] 采用 Posterior Prediction + MSE，而 ELF [4] 则直接预测 latent，在 denoising 阶段使用 MSE，在最终的 decoding 阶段使用 CE。这里的分类主要针对 denoising 本身，而不是各个模型完整的 training objective。当然，我觉得最简单的想法是直接保留 Continuous Diffusion 原本的设计，也就是直接预测 latent，并使用 MSE 进行训练。但这种方式对于 Categorical Data 而言，是否也是一种容易学习的方式，其实并不清楚。

从 DeepMind 在 2022 年提出的 *Continuous Diffusion for Categorical Data*（CDCD）[5] 到现在，已经有不少工作尝试解决如何将 Continuous Diffusion 应用于离散数据的问题。虽然这些模型在实验结果上已经取得了很大的进展，但我觉得，我们对于 **Continuous Diffusion for Categorical Data 的 Learnability** 仍然缺乏足够深入的理解。

因此，我想通过这篇文章总结一下现阶段的一些思考，主要讨论三种不同的 denoiser parameterization 和 training objective 在最优解、loss geometry 以及 gradient signal 上究竟有什么区别。

## 1 Latent Prediction vs. Posterior Prediction

假设我们有一个固定的 embedding matrix $E\in\mathbb{R}^{V\times d}$，其中 $V$ 是 vocabulary size，$d$ 是 embedding dimension。令 $e_v\in\mathbb{R}^d$ 为第 $v$ 个 token 的 embedding，即 $E$ 的第 $v$ 行对应 $e_v^\top$。对于离散 token $y$，其连续表示为 $x=e_y$。

考虑如下 Gaussian corruption process：

$$
z_t=a_tx+b_t\epsilon,\qquad
\epsilon\sim\mathcal N(0,I).
$$

为简化符号，这里暂时省略 token 的位置下标，但默认 denoiser 可以观察整个 noisy sequence。同时，本文将 embedding 和 probability distribution 都表示为列向量，并暂时不考虑不同 diffusion time 上的 loss weighting。

### Latent Prediction + MSE

直接让神经网络预测 clean latent，即 $\hat x=f_\theta(z_t,t)$，并使用 MSE 进行训练：

$$
\mathcal L_{\mathrm{Latent-MSE}}
=\frac{1}{2}\mathbb E\|\hat x-x\|^2.
$$

其最优解为 conditional mean：

$$
f^*(z_t,t)=\mathbb E[x\mid z_t,t].
$$

由于 $x$ 只能取有限个 embedding，因此这个最优解也可以写为

$$
f^*(z_t,t)
=\sum_{v=1}^{V}p(y=v\mid z_t,t)e_v.
$$

令 $p=p(y\mid z_t,t)$ 为真实的 token posterior，则有

$$
f^*=E^\top p.
$$

这意味着，**对于具有固定 token embeddings 的离散数据，最优的连续 denoiser 实际上就是 token posterior 在 embedding space 中的期望。** 因此，我们既可以直接预测这个期望，也可以先预测 posterior，再计算其期望。

### Posterior Prediction + MSE

假设神经网络输出 vocabulary logits $g_\theta$，通过 softmax 得到预测的 posterior：

$$
q=\operatorname{softmax}(g_\theta(z_t,t)).
$$

然后通过 embedding matrix 将其映射回 continuous space：

$$
\hat x=E^\top q.
$$

我们仍然可以使用 MSE 来监督预测的 latent：

$$
\mathcal L_{\mathrm{Posterior-MSE}}
=\frac{1}{2}\mathbb E\|E^\top q-x\|^2.
$$

这种方式的最优解需要满足

$$
E^\top q^*=E^\top p,
$$

但并不要求 $q^*=p$。

### Posterior Prediction + CE

另外一种方式是直接使用 CE 来监督预测的 posterior：

$$
\mathcal L_{\mathrm{Posterior-CE}}
=-\mathbb E[\log q(y)].
$$

对于给定的 noisy input，其条件期望可以分解为

$$
\begin{aligned}
\mathcal R_{\mathrm{CE}}
&=-\sum_{v=1}^{V}p_v\log q_v\\
&=H(p)+D_{\mathrm{KL}}(p\|q).
\end{aligned}
$$

由于真实 posterior 的 entropy $H(p)$ 与模型参数无关，因此最小化 CE 等价于最小化预测 posterior 与真实 posterior 之间的 KL divergence，其最优解为

$$
q^*=p.
$$

在连续扩散的采样过程中，我们仍然可以通过 $\hat x=E^\top q$ 得到 denoising output。

因此，三种方法对应的最优解如下：

| Method | Prediction | Optimality Condition | Optimal Denoising Output |
|---|---|---|---|
| Latent + MSE | $\hat x$ | $\hat x=E^\top p$ | $E^\top p$ |
| Posterior + MSE | $q$ | $E^\top q=E^\top p$ | $E^\top p$ |
| Posterior + CE | $q$ | $q=p$ | $E^\top p$ |

在模型容量充分且优化达到最优的情况下，只要 posterior-based methods 在采样时使用 expected embedding，三种方法就可以得到相同的最优连续 denoiser。

因此，问题就变成了：**给定相同的最优 denoising function，哪种 parameterization 和 training objective 可以让神经网络更容易学习？**

## 2 MSE 和 CE 的本质区别是什么？

为了理解 MSE 和 CE 的区别，我们可以先固定 posterior parameterization，只考虑不同 loss function 对学习过程的影响。

假设真实 posterior 为 $p$，神经网络预测的 posterior 为 $q$。对于 MSE，利用 conditional mean 的性质，我们可以将其 conditional risk 分解为

$$
\begin{aligned}
\mathcal R_{\mathrm{MSE}}
=&\frac{1}{2}\|E^\top q-E^\top p\|^2\\
&+\frac{1}{2}\mathbb E_{y\sim p}
\|e_y-E^\top p\|^2.
\end{aligned}
$$

第二项是不可约误差，与模型的预测无关。因此，MSE 实际上在最小化

$$
\begin{aligned}
D_{\mathrm{MSE}}(p,q)
&=\frac{1}{2}\|E^\top(q-p)\|^2\\
&=\frac{1}{2}(q-p)^\top EE^\top(q-p).
\end{aligned}
$$

而对于 CE，去除真实 posterior 的 entropy 之后，我们实际在最小化

$$
D_{\mathrm{CE}}(p,q)=D_{\mathrm{KL}}(p\|q).
$$

如果令 $q=p+\delta$，那么在最优解附近（假设所有 $p_v>0$），有

$$
D_{\mathrm{KL}}(p\|p+\delta)
\approx\frac{1}{2}\sum_{v=1}^{V}\frac{\delta_v^2}{p_v}.
$$

因此，两种 loss function 在 probability space 中实际上引入了不同的几何结构：

$$
G_{\mathrm{MSE}}=EE^\top,\qquad
G_{\mathrm{CE}}(p)=\operatorname{diag}(1/p).
$$

其中，MSE 所衡量的距离取决于 embedding matrix $E$，而 CE 在局部所衡量的距离取决于真实的 posterior distribution $p$。前者关注 probability error 如何影响 expected embedding，后者则直接关注 probability error 本身。

举一个简单的例子，假设三个 token 的 embedding 分别为 $-1,0,1$，考虑两个不同的 posterior：

$$
p=(0.4,0.2,0.4)^\top,\qquad
q=(0.1,0.8,0.1)^\top.
$$

虽然两个分布完全不同，但它们具有相同的 expected embedding：

$$
E^\top p=E^\top q=0.
$$

因此，对于 embedding-space MSE 来说，这两个 posterior 没有区别，但 CE 可以区分它们。

实际上，对于语言模型，通常有 $V\gg d$，而

$$
\operatorname{rank}(EE^\top)\leq d.
$$

这意味着在 probability space 中存在大量不会影响 expected embedding 的方向，MSE 并不会对这些方向提供直接的监督。相比之下，CE 能够唯一确定真实的 posterior。

但这里有一个很有意思的问题：**如果连续扩散过程只需要 posterior mean，那么我们真的有必要让神经网络学习完整的 posterior 吗？**

从这个角度来看，CE 确实提供了更加完整的 posterior supervision，但它也要求神经网络学习更多的信息，而其中的一部分信息对于计算当前的连续 denoising update 并不是必要的。

当然，这些额外的监督也可能帮助神经网络形成更好的内部表示，从而间接改善 denoising function 的学习。但我觉得，这需要独立验证，而不能仅仅因为数据本身是离散的，就认为 CE 一定比 MSE 更适合学习 Continuous Diffusion。

## 3 Gradient Analysis

前面的分析主要关注不同训练目标的最优解以及它们如何衡量 prediction error。但对于神经网络而言，即使不同的 loss function 对应相同的最优 denoising function，它们所提供的 gradient signal 也可能完全不同。

### Latent + MSE

对于直接预测 latent 的方式，单个训练样本的 loss 为

$$
\mathcal L_{\mathrm{Latent-MSE}}
=\frac{1}{2}\|\hat x-x\|^2.
$$

关于网络输出的梯度为

$$
\nabla_{\hat x}\mathcal L_{\mathrm{Latent-MSE}}
=\hat x-x.
$$

对于给定的 noisy input，其条件期望为

$$
\mathbb E[\nabla_{\hat x}\mathcal L\mid z_t,t]
=\hat x-E^\top p.
$$

可以看到，这是一种非常直接的学习方式：网络输出的梯度就是 prediction residual，其负梯度的期望直接指向最优 denoising output。

### Posterior + MSE

对于 Posterior Prediction，网络输出 logits $g$，通过 softmax 得到 posterior $q$，然后计算 expected embedding：

$$
q=\operatorname{softmax}(g),\qquad
\hat x=E^\top q.
$$

对应的 loss 为

$$
\mathcal L_{\mathrm{Posterior-MSE}}
=\frac{1}{2}\|E^\top q-x\|^2.
$$

首先，关于 posterior 的梯度为

$$
\nabla_q\mathcal L
=E(E^\top q-x).
$$

令 softmax 的 Jacobian 为

$$
J_q=\operatorname{diag}(q)-qq^\top.
$$

根据 chain rule，关于 logits 的梯度为

$$
\nabla_g\mathcal L_{\mathrm{Posterior-MSE}}
=J_qE(E^\top q-x).
$$

进一步展开，第 $v$ 个 token 对应的 logit gradient 为

$$
\frac{\partial\mathcal L}{\partial g_v}
=q_v(e_v-\hat x)^\top(\hat x-x).
$$

这里有两个值得注意的地方。首先，某个 token 所获得的 gradient signal 不仅取决于它是否为正确答案，还取决于其 embedding direction 与当前 prediction residual 之间的关系。其次，这个 gradient signal 还会被当前的预测概率 $q_v$ 缩放。

特别地，对于真实 token $y$，由于 $x=e_y$，我们有

$$
\frac{\partial\mathcal L}{\partial g_y}
=-q_y\|\hat x-e_y\|^2.
$$

这意味着，即使模型的预测与真实 embedding 相差很大，只要当前赋予正确 token 的概率 $q_y$ 足够小，在固定且有界的 embedding space 中，该 token 所获得的 logit gradient 也可能非常小。

对于给定的 noisy input，其条件期望为

$$
\mathbb E[\nabla_g\mathcal L\mid z_t,t]
=J_qEE^\top(q-p).
$$

因此，Posterior + MSE 中的 probability prediction error 在传递到 logits 时，会受到 embedding geometry 和 softmax Jacobian 的共同影响。

### Posterior + CE

对于 CE，令 $s_y\in\mathbb R^V$ 为真实 token 对应的 one-hot vector，则

$$
\mathcal L_{\mathrm{Posterior-CE}}
=-s_y^\top\log q.
$$

关于 posterior 的梯度为

$$
\nabla_q\mathcal L
=-\frac{s_y}{q},
$$

其中除法为 element-wise division。经过 softmax Jacobian 后，可以得到一个非常简洁的结果：

$$
\nabla_g\mathcal L_{\mathrm{Posterior-CE}}
=q-s_y.
$$

对于给定的 noisy input，其条件期望为

$$
\mathbb E[\nabla_g\mathcal L\mid z_t,t]
=q-p.
$$

相比于 Posterior + MSE，CE 关于 logits 的梯度没有显式依赖 embedding geometry，softmax Jacobian 也在求导过程中与 CE 的梯度相消。

特别地，对于真实 token $y$，其 logit gradient 为

$$
\frac{\partial\mathcal L}{\partial g_y}
=q_y-1.
$$

因此，当 $q_y\to 0$ 时，有

$$
\begin{aligned}
\frac{\partial\mathcal L_{\mathrm{MSE}}}{\partial g_y}
&\to 0,\\
\frac{\partial\mathcal L_{\mathrm{CE}}}{\partial g_y}
&\to -1.
\end{aligned}
$$

也就是说，当模型给正确 token 分配了非常低的概率时，CE 仍然能够提供较强的 correction signal，而 Posterior + MSE 的 logit gradient 则可能已经非常小。我觉得这是两种 training objective 在优化过程中一个很重要的区别。

### Comparing the Learning Signals

将三种方法的条件期望梯度放在一起：

| Method | Output Space | Expected Output Gradient |
|---|---|---|
| Latent + MSE | Latent | $\hat x-E^\top p$ |
| Posterior + MSE | Logits | $J_qEE^\top(q-p)$ |
| Posterior + CE | Logits | $q-p$ |

可以看到，Latent + MSE 和 Posterior + CE 分别在 latent space 和 logit space 中提供了比较直接的误差信号，而 Posterior + MSE 则需要将 latent-space error 通过 embedding matrix 和 softmax Jacobian 反向传播到 logits。

进一步地，我们也可以比较三种方法在最优解附近的 curvature。考虑 conditional expected loss 关于网络输出的 Hessian，并假设 $q=p$ 且所有 $p_v>0$，则有

$$
\begin{aligned}
H_{\mathrm{Latent-MSE}}&=I_d,\\
H_{\mathrm{Posterior-MSE}}&=J_pEE^\top J_p,\\
H_{\mathrm{Posterior-CE}}&=J_p.
\end{aligned}
$$

其中 $J_p=\operatorname{diag}(p)-pp^\top$。因此，

$$
\begin{aligned}
\operatorname{rank}(H_{\mathrm{Latent-MSE}})&=d,\\
\operatorname{rank}(H_{\mathrm{Posterior-MSE}})&\leq d,\\
\operatorname{rank}(H_{\mathrm{Posterior-CE}})&=V-1.
\end{aligned}
$$

由于 $V\gg d$，Posterior + MSE 在 logit space 中存在大量没有二阶 curvature 的方向，而 CE 能够约束 probability simplex 中所有非冗余的方向。当然，这并不意味着 CE 在这些方向上都具有足够大的 curvature，也不意味着它一定具有更好的 optimization conditioning。

从这个角度来看，三种方法实际上构造了不同的学习问题：

- **Latent + MSE：** 直接在低维空间中学习连续扩散所需要的 posterior mean。
- **Posterior + MSE：** 在高维 categorical space 中进行预测，但通过低维 embedding space 提供监督。
- **Posterior + CE：** 直接监督完整的 categorical distribution，再从中提取连续扩散所需要的 posterior mean。

我觉得 Posterior + MSE 是其中一个比较特殊的设计。它引入了高维的 categorical parameterization，却仍然使用低维的 latent supervision。这种设计可能利用了 embedding codebook 的结构，但也引入了额外的梯度变换。

当然，这里分析的只是关于网络输出的梯度和 curvature，而不是关于神经网络参数的梯度和 Hessian。因此，这些数学性质并不足以直接决定三种方法的实际 learnability。

## 4 Some Thoughts

经过上面的分析，我觉得 **Denoiser Parameterization 和 Training Objective 应该被作为一个整体来考虑**，而不是单独讨论 MSE 和 CE 哪个更适合 Categorical Data。

Latent + MSE 的特点在于，它直接学习 Continuous Diffusion 所需要的统计量，并没有引入额外的 categorical prediction problem。但这种方式也没有显式利用 token codebook 的离散结构。神经网络是否能够有效地学习这种由离散数据产生的 conditional mean，仍然是一个值得研究的问题。

Posterior + CE 则提供了更加完整的监督，并且能够避免 Posterior + MSE 中显式的 probability-dependent gradient suppression。但另一方面，它要求网络学习完整的 posterior，而不是仅仅学习生成过程所需要的统计量。这些额外的信息究竟能够帮助网络学习更好的表示，还是增加了学习问题的复杂程度，我觉得目前还没有一个很清楚的答案。

另外，即使固定 prediction target 和 loss function，parameterization 本身也可能对 learnability 产生很大的影响。例如，Plaid [2] 中的 Output Prior 通过 Bayes' rule 将 posterior 分解为 analytical likelihood 和 learned contextual prior：

$$
p(y_i\mid z_t,t)
\propto
p(z_{t,i}\mid y_i,t)
p(y_i\mid z_{t,-i},t).
$$

这种设计并没有改变最优 denoising function，也没有改变 loss function，而是通过引入已知的 analytical structure，改变神经网络需要学习的内容以及训练过程中的 gradient signal。

这让我觉得，理解 Continuous Diffusion for Categorical Data 的 Learnability，可能至少需要考虑三个方面：

- **Representation：** 如何表示离散数据？
- **Parameterization：** 如何表示神经网络需要学习的函数？
- **Training Objective：** 如何对这个函数提供有效的监督？

目前，上面的分析主要建立在固定 token embeddings、给定 diffusion time 以及充分模型容量下的最优解之上，并没有考虑 learnable embeddings、不同时间的 loss weighting、有限训练计算量以及网络内部的 Learning Dynamics。因此，暂时还无法回答哪种设计是最好的。


当然，最终决定我们采用哪种 parameterization 和 training objective 的，还是模型的实际 performance。但如何更好地 evaluate 这些模型，我觉得本身也是一个值得研究的问题。


## References

[1] Chen et al. **LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling.** 2026. arXiv:2604.11748.

[2] Gulrajani and Hashimoto. **Likelihood-Based Diffusion Language Models.** NeurIPS 2023. arXiv:2305.18619.

[3] Yang et al. **Continuous Diffusion Scales Competitively with Discrete Diffusion for Language.** 2026. arXiv:2605.18530.

[4] Hu et al. **ELF: Embedded Language Flows.** 2026. arXiv:2605.10938.

[5] Dieleman et al. **Continuous Diffusion for Categorical Data.** 2022. arXiv:2211.15089.