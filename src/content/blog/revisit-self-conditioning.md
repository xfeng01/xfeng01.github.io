---
title: "Revisiting Self-Conditioning as Computation Reuse"
description: "Why can a denoiser improve its prediction on the same noisy input, and does that prediction still help at the next timestep?"
date: 2026-12-29
lang: zh
translationKey: revisit-self-conditioning
tags:
  - Diffusion Language Models
  - Self-Conditioning
---

[上次写 self-conditioning](/blog/zh/self-conditioning/) 的时候，我提到过，固定 $x_t$ 和 $t$，模型第一次的 prediction 完全由这两个输入决定。把这个 prediction 再传回去，其实没有给模型提供任何关于原文的新信息。最近我做了一个简单的实验，给一批文本加噪，固定带噪的输入和 timestep，用第一次的 prediction 作为 condition 再做一次 forward，embedding 的 MSE 就从 0.2504 降到了 0.2193。为什么把模型自己算出来的结果再告诉它一次，它反而能预测得更准？

<div class="example">

<samp>The <strong>keys</strong> to the cabinet <strong>are</strong> missing.</samp>

</div>

比如，给上面这句话里每个词的 embedding 都加上噪声。假设第一次 forward 的时候，模型已经比较准确地预测出了 `keys`，但受离动词更近的 `cabinet` 影响，把 `are` 预测成了 `is`。动词所在的位置从第一层就可以 attend 到第二个位置，但模型是在哪一层才知道第二个词是 `keys` 的呢？

如果一直到最后一层才判断出来，这个时候动词位置的最后一层 attention 也已经算完了。现在把整句话的 prediction 传回去，第二次 forward 的时候，动词位置在第一层做 attention 就有机会根据对 `keys` 的预测，把 `is` 改成 `are`。整个过程中，我们都没有告诉模型主语是 `keys`。**上一次 forward 到最后一层才算出来的结果，下一次 forward 从第一层开始就可以用了。**

## 1 Self-Conditioning as Recurrent Computation

假设 $z$ 是一段文本的 token embeddings，$x_t$ 是加噪之后的结果。用 `x` 表示当前的 $x_t$，`z_hat` 表示模型对 $z$ 的 prediction，sampling 代码可以简写成

```python
previous = zeros_like(x)
for t, t_next in schedule:
    z_hat = denoiser(x, t, previous)
    x = step(x, z_hat, t, t_next)
    previous = z_hat
```

这里 `z_hat` 用了两次。倒数第二行用它更新 `x`，最后一行把它单独存下来，作为下一次 forward 的 condition。其实即使删掉最后一行，上一次的 prediction 也已经通过更新后的 `x` 影响了下一次 forward。那为什么还要单独传一次？

以最简单的线性插值 $x_t=tz+(1-t)\epsilon$ 为例。令 $\hat z_t$ 为当前的 prediction，从 $t$ 到 $t+\Delta t$ 做一步 Euler update，

$$
\begin{aligned}
x_{t+\Delta t}
&=x_t+\Delta t\,\frac{\hat z_t-x_t}{1-t}\\
&=(1-\lambda)x_t+\lambda\hat z_t,
\end{aligned}
$$

其中 $t<1$，$\lambda=\Delta t/(1-t)$。在我用的 Transformer 里，每个位置把当前的 noisy embedding 和上一次预测的 clean embedding 拼起来，再做一个 linear projection。忽略 bias，省略位置下标，下一步的 input projection 可以写成

$$
\begin{aligned}
h^{(0)}
&= W_x x_{t+\Delta t}+W_m\hat z_t\\
&=(1-\lambda)W_x x_t
  +(\lambda W_x+W_m)\hat z_t.
\end{aligned}
$$

如果没有 self-conditioning，$x_t$ 和 $\hat z_t$ 在 input projection 里乘的是同一个矩阵 $W_x$，两者的相对权重由 Euler step 决定。加上 self-conditioning 以后，模型可以单独学习一个 $W_m$，决定怎么用上一次的 prediction。考虑一个极端的情况，令 $\Delta t=0$，这时候 $x_t$ 完全没变，但下一次 forward 的输入里仍然多了一项 $W_m\hat z_t$。

这也就是开头那个实验里两次 forward 的区别。如果每次都把 `previous` 设为 0，一个 deterministic 的网络算多少次都会得到同一个结果。保留 `previous` 以后，一个 $L$ 层的 Transformer 做两次 forward，就有了一条经过 $2L$ 层的计算路径。不过，两次 forward 共享参数，传回去的也只有预测的 clean embeddings。假如模型判断出了哪个词是主语，但这个判断只保留在某一层的 hidden states 里，下一次 forward 就没法直接读到它。

## 2 Denoising Error Decomposition

回到开头的问题。固定 $x_t$ 和 $t$，第二次 forward 究竟能降低哪一部分误差？用下标 $j$ 表示第 $j$ 次 forward，前两次 prediction 分别为

$$
\begin{aligned}
\hat z_1 &= f_\theta(x_t,t,0),\\
\hat z_2 &= f_\theta(x_t,t,\hat z_1).
\end{aligned}
$$

由于 $\hat z_1$ 是 $x_t$ 和 $t$ 的确定性函数，

$$
\mathbb E[z\mid x_t,t,\hat z_1]
=\mathbb E[z\mid x_t,t]
\equiv \mu_t(x_t).
$$

所以两次预测在 MSE 下的最优解完全一样。和[之前讨论 denoiser parameterization](/blog/zh/denoiser-parameterization/) 时一样，我们可以把任意一次 prediction 的期望误差分解为

$$
\begin{aligned}
\mathbb E\|z-\hat z_j\|^2
={}&\mathbb E\|z-\mu_t(x_t)\|^2\\
&+\mathbb E\|\mu_t(x_t)-\hat z_j\|^2.
\end{aligned}
$$

第一项是 Bayes risk。即使能精确算出 conditional mean，仍然会有这么大的误差。第二项是 excess risk，衡量的是做了 $j$ 次 forward 以后，模型算出来的结果和这个 conditional mean 还有多远。假设一次 forward 就可以精确算出 $\mu_t(x_t)$，那么下面这个完全忽略 condition 的函数

$$
f_\theta(x_t,t,m)=\mu_t(x_t)
$$

就已经同时达到了两次预测的最小 MSE。所以，如果我们只分析 optimal denoiser，其实很难看出为什么需要 self-conditioning。

那实际训练出来的模型呢？[Analog Bits](https://arxiv.org/abs/2208.04202) 在训练时以一半的概率把 condition 设为 0，另一半的概率用相同 $x_t$ 和 $t$ 下的第一次 prediction 作为 condition，梯度不经过第一次 forward。两种情况下监督的 target 都是 $z$。

我用一个在 OpenWebText 上训练了 20,000 steps 的 Transformer 做了一个简单的实验。从 validation set 里取 128 篇文本，加噪到 $t=0.3$。之后固定这 128 个 $x_t$，第一次把 condition 设为 0，后面每次都用上一次的 prediction。下面给出的是 embedding 的每维 MSE。

| 第几次 forward |      MSE ↓ |
| -------------: | ---------: |
|              1 |     0.2504 |
|              2 |     0.2193 |
|              4 | **0.2136** |
|              8 |     0.2174 |

我其实并不知道这 128 个 $x_t$ 对应的 conditional mean 是多少。但把两次 forward 的期望误差相减，第一项恰好消掉了。所以即使不知道 optimal denoiser 是什么，我们仍然可以估计做第二次 forward 以后，模型的 prediction 和 conditional mean 之间的每维均方距离减小了多少。在这个实验里，估计值就是 $0.2504-0.2193=0.0311$。

当然，第八次的 MSE 又比第四次高了一些。这里也可以看出，[fixed-point iteration](https://arxiv.org/html/2607.00714v1) 里关心的 $\hat z_{j+1}$ 和 $\hat z_j$ 有多接近，跟我们这里关心的 $\hat z_j$ 和 $\mu_t(x_t)$ 有多接近，是两个不同的问题。

## 3 Within-Step and Cross-Step Self-Conditioning

回到实际的 sampling，$x_t$ 和 $t$ 都会变。上一步的 prediction 是在另一个输入上算出来的，前面关于 conditional mean 的等式就不能直接套用了。我之前把直接用上一步的 prediction 理解成一个节省计算量的 trick。因为如果和训练时一样，在当前 timestep 先从 0 开始做一次 prediction，再拿它做 self-conditioning，每一步就需要两次 forward。但如果把省掉的这次 forward 加回来，上一步留下来的 prediction 还有没有用呢？

我比较了下面两种做法。每一步都做两次 forward，第二次都用当前这一步的第一次 prediction，唯一的区别是第一次 forward 的 condition 从哪里来。

<figure>
  <img src="/blog/revisit-self-conditioning/feedback.svg" alt="前两个 timestep 各做两次 forward。上面每一步都从零开始，下面把第一步第二次 forward 的输出传给第二步的第一次 forward。" width="448" height="164" style="max-width:560px">
  <figcaption>

示意图。每个 $f_\theta$ 代表一次 forward，箭头只表示 self-conditioning。上面每一步都从 0 开始，下面只有第一步从 0 开始。两种做法都会正常更新 $x_t$。

  </figcaption>
</figure>

固定当前的 $x_{t_k}$ 和 $t_k$，把模型看成关于 condition 的函数 $F_k(m)=f_\theta(x_{t_k},t_k,m)$。记 $m_k$ 为第 $k$ 步最后一次的 prediction，两种做法分别为

<div class="compare">
<div>
<p class="block-label">Within-step</p>

$$
m_k=F_k(F_k(0)).
$$

每一步从 0 开始，两次 forward 之间传一次 prediction。

</div>
<div>
<p class="block-label">Within-step + cross-step</p>

$$
m_k=F_k(F_k(m_{k-1})).
$$

只有第一步从 0 开始，之后每一步都接着上一步的 prediction 算。

</div>
</div>

两种做法都会用 $m_k$ 更新下一步的 diffusion state。只数图里单独传递 prediction 的箭头，做 32 步 sampling，第一种做法有 32 个，第二种有 63 个。多出来的 31 个恰好连接了相邻的 timesteps。

具体看一下图里的两个 timesteps。第一步还没有上一步的 prediction，所以从相同的初始噪声出发，两种做法得到的 $m_1$ 和 $x_{t_2}$ 都一样。到了第二步，一种做法用 0 作为第一次 forward 的 condition，另一种用 $m_1$，算出来的 prediction 就可能不一样了。但这次的 prediction 只用来给第二次 forward 做 self-conditioning，**真正用来更新 $x_{t_2}$ 的是第二次 forward 得到的 $m_2$**。所以，即使第一次的 prediction 不同，只要第二次得到的 $m_2$ 相同，下一步的输入 $x_{t_3}$ 就还是一样的。如果每一步都是这样，整条 sampling trajectory 就完全一样。

我用同一个模型、相同的初始噪声和 decoder，做了 32 步 Euler sampling。为了方便比较，也加上了每步只做一次 forward 的结果。每种设置生成 1,000 篇文本，下面是用 GPT-2 Large 计算得到的 Gen PPL。

| 初始 condition | 每步 1 次 |  每步 2 次 |
| -------------- | --------: | ---------: |
| 0              |    815.40 |     608.47 |
| 上一步的预测   |    431.84 | **315.77** |

直接用上一步的 prediction，只做 32 次 forward，Gen PPL 是 431.84。每一步都在当前 timestep 重新算一次，做了 64 次 forward，反而是 608.47。不过，我觉得更有意思的是最右边这一列。两种做法的第二次 forward 拿到的都已经是**当前 timestep 的 prediction**。区别在于，这个 prediction 本身是怎么算出来的。

<div class="claim">

同样做 64 次 forward，允许当前这一步的第一次 prediction 继续使用上一步的结果，Gen PPL 从 608.47 降到了 315.77。

</div>

这说明至少在一部分采样步里，做完两次 forward，初始 condition 的影响依然保留了下来。至于这个影响是如何逐步累积的，从最后的 Gen PPL 里看不出来。这里也只用了一个 training seed，而且右边一列的平均篇内 token entropy 同时从 5.709 降到了 5.543。仅凭这些结果还很难判断整体文本质量。

上次写 self-conditioning 的时候，我主要考虑的是同一个位置在 A 和 B 之间反复摇摆。如果上一次已经比较倾向于 A，下一次可能更容易继续预测 A。但回到 `keys` 的例子，如果 `keys` 和 `is` 都变得更稳定了，这句话还是错的。这里我们希望保留的是对 `keys` 的判断，希望改变的却是另一个位置对 `is` 的判断。

所以我现在比较想做一个简单的实验。仍然固定 $x_t$ 和 $t$，第二次 forward 时只把 `keys` 这个位置的 condition 置零，其他位置的 prediction 全部保留，然后看动词位置的 denoising error 会不会变大。这和我[之前讨论 ABAB 和 BAAB](/blog/zh/abab-baab/) 时遇到的问题很像。一个位置需要预测自己是四个 tokens 中的哪一个，但另一个位置只需要知道它属于 A 还是 B。在这里，动词可能也只需要知道主语的单复数。

再回头看最开始的那几行代码，我觉得最值得想的恰好是，最后两行用的是同一个 `z_hat`。我们根据怎么更新 $x_t$ 选择了 denoiser 的 prediction target，同时也就决定了下一次 forward 能直接复用什么。

<div class="claim claim-lead">

适合用来更新 diffusion state 的表示，是否也恰好是最值得传给下一次 forward 的表示？

</div>
