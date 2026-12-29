---
title: "ABAB vs. BAAB: What Makes a Representation Easy to Learn?"
description: "A four-token example of how the same discrete distribution can lead to different denoising problems."
date: 2026-12-15
lang: zh
translationKey: abab-baab
tags:
  - Diffusion Models
  - Language Models
  - Representation Learning
---

在[上一篇文章](/blog/zh/denoiser-parameterization/)里，我主要讨论了 Continuous Diffusion Language Models 中 denoiser 的 parameterization 和 training objective。不过，整篇文章里有一个假设，token embedding 是固定的。

其实我一直对另外一个问题更感兴趣。假设我们已经有了一张 embedding table，现在随便挑两个 tokens，交换一下它们的 embedding。当然，在最后 decode 的时候也把这两个 tokens 换回来。这样做会对 diffusion model 的学习产生多大的影响？

最开始想到这个问题的时候，我觉得多少应该会有一些影响。比如，把两个词的 embedding 交换之后，原来语义相近的词可能在 embedding space 里离得很远。但如果继续问，为什么语义相近的词放在一起，diffusion 就应该更容易学？我发现其实并不太好回答。

所以我考虑了一个非常简单的例子。整个 vocabulary 只有四个 tokens，每句话只有两个 tokens，embedding dimension 是 1。这样我们甚至可以把需要学习的函数直接写出来。

## 1 ABAB vs. BAAB

假设四个 tokens 分别为 $\textcolor{#9a5b13}{A_1,A_2},\textcolor{#0f766e}{B_1,B_2}$。生成第一个 token 的时候，从四个 tokens 中均匀采样。生成第二个 token 的时候，有 $90\%$ 的概率和第一个 token 属于同一组，剩下 $10\%$ 的概率属于另一组。确定组别之后，再从组内的两个 tokens 中均匀采样。

比如，给定第一个 token 是 $A_1$，第二个 token 的分布为

$$
(\textcolor{#9a5b13}{0.45,\ 0.45},\ \textcolor{#0f766e}{0.05,\ 0.05}).
$$

如果把第一个 token 换成 $A_2$，这个分布完全不变。所以对于第二个位置来讲，第一个位置究竟是 $A_1$ 还是 $A_2$，其实并不重要。知道它是 A 就够了。

现在考虑如下两种 token embeddings。为了方便，表格里给出的是 $u$，实际使用的 embedding 为 $x=u/\sqrt{5}$，使得 $\mathbb E[X^2]=1$。

| | $-3$ | $-1$ | $1$ | $3$ |
|---|:---:|:---:|:---:|:---:|
| ABAB | $\textcolor{#9a5b13}{A_1}$ | $\textcolor{#0f766e}{B_1}$ | $\textcolor{#9a5b13}{A_2}$ | $\textcolor{#0f766e}{B_2}$ |
| BAAB | $\textcolor{#0f766e}{B_1}$ | $\textcolor{#9a5b13}{A_1}$ | $\textcolor{#9a5b13}{A_2}$ | $\textcolor{#0f766e}{B_2}$ |

两者只交换了 $A_1$ 和 $B_1$ 的 embedding。

这里有一个很方便的性质。由于每个位置上四个 tokens 出现的概率都是 $1/4$，所以即使我们把某一个位置上的所有 embeddings 都收集起来，也完全无法区分这两种情况。给这个位置加上相同程度的 Gaussian noise，再让模型仅根据自己的 noisy input 做 denoising，对应的 optimal denoiser 也是完全一样的。

那么，如果允许它同时看到另外一个位置呢？

我用一个有两个 hidden layers 的 MLP 做了一个简单的实验，每层的 hidden dimension 是 32，activation function 为 tanh。两个位置共享同一个网络，输入分别为 $(z_{t,1},z_{t,2},t)$ 和 $(z_{t,2},z_{t,1},t)$，直接预测各自的 clean embedding，使用 MSE 进行训练。其中

$$
Z_{t,i}=tX_i+(1-t)\epsilon_i,\qquad
\epsilon_i\sim\mathcal N(0,1),
$$

两个位置的噪声相互独立，$t$ 从 $[0,1]$ 中均匀采样。

由于总共只有 16 种可能的 token pairs，我们可以直接估计生成分布和真实分布之间的 Total Variation Distance：

$$
\operatorname{TV}(P,Q)=\frac12\sum_{i,j}|P(i,j)-Q(i,j)|.
$$

每一步重新采样 256 对 tokens，使用 Adam 训练 6,000 steps。生成的时候从两个独立的标准高斯随机变量出发，将预测的 clean embedding 转换成 velocity：

$$
v_\theta(z_t,t)=\frac{f_\theta(z_t,t)-z_t}{1-t}.
$$

然后使用 40 步 Euler sampling，最后通过 nearest neighbor decode 回原来的 tokens。两种 embedding 使用相同的 5 个 random seeds，每个 seed 下的网络初始化、训练用的 token pairs 和噪声都一一对应。下面给出的是均值，Joint TV 后面是标准差。

| Embedding | Marginal TV ↓ | Joint TV ↓ | 两个 tokens 属于同一组的概率 |
|---|---:|---:|---:|
| ABAB | **0.065** | $0.197\pm0.059$ | 76.4% |
| BAAB | 0.089 | **$0.137\pm0.034$** | 93.0% |
| Data | 0 | 0 | 90.0% |

这里的 Marginal TV 只看第一个位置。ABAB 在这个指标上甚至还要好一些。

<div class="claim">

但如果把两个位置放在一起看，五个 seeds 下 BAAB 的 Joint TV 都更低。

</div>

实际上，TV distance 也可以写成 $\sup_{\mathcal A}|P(\mathcal A)-Q(\mathcal A)|$。对于 ABAB，单独取“两个 tokens 属于同一组”这个事件，就能给平均 Joint TV 一个 $0.9-0.764=0.136$ 的 lower bound。

为什么交换两个 tokens 的 embedding 会有这么大的影响？

## 2 What Does the Denoiser Need to Learn?

先暂时不考虑 noise。假设 A 对应 $-1$，B 对应 $+1$，用 $g(u)$ 表示每个坐标所对应的组别。

<div class="compare">
<div>
<p class="block-label">BAAB</p>

对于 BAAB，很容易判断一个 token 属于哪一组。只需要看这个点离原点有多远。具体来讲，在这四个点上，

$$
g_{\mathrm{BAAB}}(u)=\frac{u^2-5}{4}.
$$

</div>
<div>
<p class="block-label">ABAB</p>

对于 ABAB，同样可以通过多项式插值得到

$$
g_{\mathrm{ABAB}}(u)=\frac{u^3-7u}{6}.
$$

</div>
</div>

一个是二次函数，一个是三次函数。看到这里，似乎已经可以解释为什么 BAAB 更容易学习了。

但仔细想一下，如果我们只允许模型使用 linear function 呢？

对于 BAAB，A 组的两个点是 $-1,1$，B 组的两个点是 $-3,3$。两组的均值都是 0。而对于 ABAB，A 组的均值是 $-1$，B 组的均值是 $1$。

<div class="claim">

也就是说，如果只看一阶矩，ABAB 反而是有用的，BAAB 完全没有用。

</div>

这个区别在加噪之后仍然存在。令 $G=g(U)$，则

$$
\begin{aligned}
\mathbb E[Z_t\mid G]_{\mathrm{ABAB}}&=\frac{t}{\sqrt5}G,\\
\mathbb E[Z_t\mid G]_{\mathrm{BAAB}}&=0.
\end{aligned}
$$

但如果考虑二阶矩，对于 BAAB 有

$$
\mathbb E[Z_t^2\mid G]
=(1-t)^2+t^2\left(1+\frac45G\right).
$$

所以，仅仅讨论哪个 representation 更容易学习，好像还缺少一个条件。

> 我们允许模型以什么样的方式使用另外一个位置的信息？

## 3 一个位置究竟需要从另一个位置读到什么？

考虑固定的 $t$，为了方便，下面省略时间下标。记

$$
m(z)=\mathbb E[X\mid Z=z],\qquad
h(z)=\mathbb E[G\mid Z=z].
$$

$m(z)$ 是只看当前位置时的 optimal denoiser。$h(z)$ 则表示给定一个 noisy embedding，我们有多大把握判断它属于 A 还是 B。

这里我觉得比较有意思的一点是，虽然 diffusion 的 training target 是 $X$，但对于另外一个位置来讲，它真正需要的恰好是 $h(z)$。

具体来讲，令 $\rho=0.8$，上面的 joint distribution 可以写成

$$
p(u_1,u_2)=p(u_1)p(u_2)
\left[1+\rho g(u_1)g(u_2)\right].
$$

给定两个位置的 noisy inputs，对 $u_2$ 求和，可以得到

$$
p(u_1\mid z_1,z_2)
=p(u_1\mid z_1)
\frac{1+\rho g(u_1)h(z_2)}
{1+\rho h(z_1)h(z_2)}.
$$

因此，第一个位置的 optimal denoiser 为

$$
\begin{aligned}
f^*(z_1,z_2)
&=\mathbb E[X_1\mid z_1,z_2]\\
&=m(z_1)+
\frac{\rho\,c(z_1)h(z_2)}
{1+\rho h(z_1)h(z_2)},
\end{aligned}
$$

其中 $c(z)=\operatorname{Cov}(X,G\mid Z=z)$。

<div class="claim">

整个表达式中，$z_2$ 只通过 $h(z_2)$ 影响第一个位置的 prediction。

</div>

换句话说，假设第二个位置已经能够非常准确地预测自己的 clean embedding，但第一个位置仍然需要知道，如何从第二个位置的 noisy input 中提取出与自己有关的那部分信息。

那么，这个 $h$ 究竟长什么样子？

### 如果 noisy input 恰好落在某个 token 的 embedding 上呢？

把 $z_t$ 重新 scale 到原来的四个坐标上，令

$$
r=\frac{\sqrt5}{t}z_t,\qquad
\gamma=\frac{t^2}{(1-t)^2}.
$$

于是 $r=u+\sqrt{5/\gamma}\,\epsilon$，其中 $\gamma$ 就是 SNR。

对于 ABAB，假设我现在观察到 $r=1$。这个位置刚好对应 $A_2$ 的 embedding，那么它更有可能属于 A 还是 B？

直观上我会选 A。$A_2$ 确实是概率最大的那个 token。但仔细看一下，它左右两边距离为 2 的两个 tokens 都属于 B，而另一个属于 A 的 token 和它的距离是 4。

令 $q=\exp(-2\gamma/5)$，按照坐标从小到大的顺序，四个 tokens 的 posterior probability 正比于

$$
(\textcolor{#9a5b13}{q^4},\ \textcolor{#0f766e}{q},\ \textcolor{#9a5b13}{1},\ \textcolor{#0f766e}{q}).
$$

因此，

$$
P(G=+1\mid r=1)=\frac{\textcolor{#0f766e}{2q}}{\textcolor{#9a5b13}{q^4}+\textcolor{#0f766e}{2q}+\textcolor{#9a5b13}{1}}.
$$

当 $\mathrm{SNR}=1$ 时，这个概率约为 $52.7\%$。

<div class="claim">

也就是说，最有可能的 token 是 $\textcolor{#9a5b13}{A_2}$，但最有可能的组别却是 <span class="c-b">B</span>。

</div>

当 $\mathrm{SNR}=5$ 时，这个概率又降低到了 $21.3\%$。

<figure>
<div style="overflow-x:auto"><img src="/blog-data/abab-baab/abab-baab.png" alt="BAAB 和 ABAB 在两种 SNR 下的组别后验概率" style="max-width:none;min-width:600px"></div>
<figcaption>

图中纵轴为给定带噪坐标 $r$ 后属于 B 组的概率，即 $(1+h(z_t))/2$。右图标出了 $r=1$ 时的两个值。

</figcaption>
</figure>

<div class="compare">
<div class="is-a">
<p class="block-label">只传 top-1 prediction</p>

假设现在只把第二个位置的 top-1 prediction $A_2$ 告诉第一个位置，并把 $A_2$ 当成真实 token 使用，在还没有观察第一个位置自己的输入时，我们会认为它有 $90\%$ 的概率属于 <span class="c-a">A</span>。

</div>
<div class="is-b">
<p class="block-label">保留整个 posterior</p>

但如果保留第二个位置的整个 posterior，在 $\mathrm{SNR}=1$ 时，第一个位置属于 <span class="c-b">B</span> 的概率其实是 $0.1+0.8\times 0.527\approx52.2\%$。

</div>
</div>

连倾向的方向都反过来了。

事实上，对于 BAAB，判断属于 B 的概率始终随着 $|r|$ 增大而增大。对于 ABAB，情况就稍微复杂一些。令 $a=\gamma r/5$，$b=\exp(-4\gamma/5)$，将四个 Gaussian likelihood 分别相加，可以得到

$$
h_{\mathrm{ABAB}}(z_t)
=\frac{b\sinh(3a)-\sinh(a)}
{b\cosh(3a)+\cosh(a)}.
$$

分子可以写成

$$
\sinh(a)\left[b(3+4\sinh^2(a))-1\right].
$$

当 $\gamma$ 比较小时，只有 $a=0$ 这一个零点。但当

$$
\gamma>\frac54\log 3\approx1.37
$$

时，就会多出来两个零点。对于这里使用的 probability path，大约是在 $t=0.54$ 的时候。

所以在生成的前半段，ABAB 只需要根据 noisy input 的正负来判断哪一组更有可能。随着 noise 减小，原点附近的判断恰好要反过来。

## 4 Which One Is Easier to Learn?

前面一直在讨论 optimal denoiser。但即使我们知道这个函数具体长什么样子，怎么判断它好不好学呢？

先考虑一个简单的 approximation problem。和前面一样，用 $z_i$ 简写 $z_{t,i}$。假设第一个位置可以对自己的输入 $z_1$ 和时间 $t$ 做任意复杂的计算，但只能通过一个最高次数为 $d$ 的多项式来使用 $z_2$：

$$
f_d(z_1,z_2,t)=\sum_{k=0}^d a_k(z_1,t)z_2^k.
$$

这个设定可以单独控制模型使用 context 的能力。比如，$d=0$ 时，模型恰好可以学到只看自己的 optimal denoiser。$d=1$ 时，它还可以决定，在不同的 $z_1$ 和 $t$ 下，应该给 $z_2$ 多大的权重。

先看 BAAB。由于 A、B 两组都关于原点对称，即使已经知道了第一个 token，第二个位置的带噪坐标的条件均值仍然是 0。因此，

$$
\mathbb E[Z_2\mid Z_1,t]=0,\qquad
\mathbb E[X_1Z_2\mid Z_1,t]=0.
$$

对于任意给定的 $z_1$ 和 $t$，最优的 linear regression coefficient 为

$$
a_1^*(z_1,t)=
\frac{\operatorname{Cov}(X_1,Z_2\mid z_1,t)}
{\operatorname{Var}(Z_2\mid z_1,t)}=0.
$$

<div class="claim">

这意味着，无论 $a_0$ 和 $a_1$ 本身可以多么复杂，对于 BAAB，$d=1$ 和 $d=0$ 得到的最优解完全一样。

</div>

对于更高次的多项式，同样可以固定 $z_1,t$，通过 least squares 求出最优的系数。这里我直接用数值积分计算需要的 conditional moments，然后把求出来的 denoiser 放到和之前相同的 sampler 里，看最终生成的分布怎么样。

| Maximum Degree | ABAB Joint TV ↓ | BAAB Joint TV ↓ |
|---|---:|---:|
| 0 | 0.400 | 0.399 |
| 1 | **0.295** | 0.399 |
| 2 | 0.270 | **0.110** |
| 3 | 0.216 | **0.110** |
| 5 | 0.119 | **0.049** |
| 7 | 0.060 | **0.042** |
| Optimal Denoiser | 0.026 | 0.027 |

这里和最开始的 MLP 实验都使用同一组 16,384 个初始噪声样本（由 scrambled Sobol points 通过标准正态分布的逆 CDF 得到）来估计 TV。最后一行直接使用前面推导出的 $f^*$，仍然保留 40 步 Euler 的离散化误差和有限样本误差。

我觉得最有意思的是从 $d=1$ 到 $d=2$ 的变化。

<div class="claim">

如果模型只能线性地使用另外一个位置的信息，我会选择 ABAB。但只要允许模型多使用一个 $z_2^2$，我就会选择 BAAB。

</div>

另外，前面已经说过，ABAB 在四个点上的组别可以用三次多项式精确表示。那为什么到了 $d=3$，Joint TV 仍然有 0.216？因为加噪之后，模型需要处理整个实数轴上的 noisy inputs。我们刚才写出来的 $h(z_2)$，以及将它代入 posterior mean 后得到的函数，都已经不是三次多项式了。

### What About Neural Networks?

当然，最开始的 MLP 可以同时使用奇次和偶次的特征。仅仅因为 BAAB 可以用二次函数表示，就说神经网络一定先学会 BAAB，我觉得这个解释还不够充分。

所以我又看了一下，训练过程中这个 MLP 究竟学到了多少来自另一个位置的修正。

记 $r^*=f^*-m$。对于训练出来的网络，固定当前位置的输入，对另一个位置的输入按照条件分布取平均，再从网络输出中减掉这一项：

$$
r_\theta=f_\theta-\mathbb E[f_\theta\mid Z_1,t].
$$

这样，即使网络对当前位置的 denoising 本身还有一些误差，我们也可以单独比较它随 context 变化的那一部分。考虑下面这个量：

$$
\eta=1-\frac{\mathbb E[(r_\theta-r^*)^2]}
{\mathbb E[(r^*)^2]}.
$$

完全不使用 context 时，$\eta=0$。准确恢复 $r^*$ 时，$\eta=1$。如果使用了错误的 context，这个值也可以是负的。这里的期望同时对 $t$ 和真实数据加噪得到的 inputs 计算。

| Training Steps | ABAB | BAAB |
|---|---:|---:|
| 2,000 | 23.8% | 42.4% |
| 6,000 | 44.8% | 63.4% |

乍一看，似乎 BAAB 确实更容易学。但把分子和分母拆开看，6,000 步时，两者的绝对误差其实非常接近，分别是 0.00278 和 0.00268。差别较大的是分母，分别为 0.00504 和 0.00733。

这个结果我觉得也挺有意思。改变 embedding，连准确利用 context 理论上可以减少多少 MSE 都一起改变了。对于这两个模型，留下来的误差差不多，但相对于原来可以从 context 获得的收益，ABAB 丢掉的比例要大得多。

所以，前面的 polynomial regression 可以比较清楚地解释，在给定的函数空间里，什么样的依赖可以被表达。至于实际训练的 MLP 为什么会得到这样的结果，还需要进一步分析它的 learning dynamics。

## 5 What If We Use an Autoencoder?

回到我之前在 [What Should a Continuous Language Latent Represent?](/blog/zh/latent-represent/) 里考虑的一个问题。如果允许 decoder 根据 latent 继续生成文本，那么有些信息可以留给 decoder 去预测。但我现在想把这个自由度也去掉。假设 decoder 必须从 latent 里面把原来的每一个 token 都准确地还原出来，我们还能在多大程度上简化 diffusion 的任务？

在 ABAB 和 BAAB 的例子里，无论怎么交换 embedding，两个位置之间的 mutual information 都是一样的。因为我们只是在每个位置上分别做了一个可逆变换。

但如果允许 encoder 同时看两个 tokens 呢？

每个 token 刚好可以用两个 bits 表示。第一个 bit $S$ 表示属于 A 还是 B，第二个 bit $J$ 表示组内的编号。现在考虑如下 encoder：

$$
\begin{aligned}
Z_1&=(S_1,J_1),\\
Z_2&=(S_1\oplus S_2,J_2).
\end{aligned}
$$

其中 $\oplus$ 表示 XOR。原来第二个位置记录的是自己属于哪一组，现在它记录的是自己和第一个位置是否属于同一组。

要 decode 也很简单，再做一次 XOR 就可以了：

$$
S_1\oplus(S_1\oplus S_2)=S_2.
$$

由于无论第一个 token 是什么，两个 tokens 属于同一组的概率都是 0.9，所以 $S_1\oplus S_2$ 和第一个 token 相互独立。组内编号本身也是独立采样的。因此，

<div class="claim claim-lead">

$$
p(Z_1,Z_2)=p(Z_1)p(Z_2).
$$

</div>

现在只需要分别学习两个分布：

$$
\begin{aligned}
p(Z_1)&=(0.25,0.25,0.25,0.25),\\
p(Z_2)&=(0.45,0.45,0.05,0.05).
\end{aligned}
$$

当然，这个例子很特殊。我在构造数据的时候就知道这两个位置之间的关系，所以很容易手动写出这个 encoder。那如果只给一些数据，能不能把它找出来？

我做了一个很小的实验。四个 bits 中任选一个 bit 和另一个 bit 做 XOR，结果写回其中指定的一个位置，一共有 $4\times3=12$ 种选择。再加上什么都不做的 identity mapping，一共 13 个候选的 autoencoders。每一种都可以做到 100% reconstruction accuracy。

从真实分布采样 4,096 个 token pairs，只用这批样本估计两个位置的边缘熵，然后在这些候选中最小化

$$
\hat H(Z_1)+\hat H(Z_2).
$$

因为每个候选都是可逆的，$\hat H(Z_1,Z_2)$ 完全相同，所以这个目标等价于最小化两个 latents 的 empirical mutual information。

最后选出来的恰好是上面的变换。我把每两个 bits 重新映射回原来的四个码点，分别根据经验词频计算两个位置的单点 posterior mean。整个 diffusion 过程中，两个位置完全看不到对方。

| Encoder | Reconstruction Accuracy | $I(Z_1;Z_2)$ | Decoded Joint TV ↓ |
|---|---:|---:|---:|
| Identity | 100% | 0.531 bit | 0.400 |
| XOR | 100% | 0 bit | 0.010 |

这里的 mutual information 用真实分布计算，Joint TV 则是在 40 步采样并 decode 回原始 token pairs 之后计算的。这个实验只在 13 个可逆变换中做了搜索，denoiser 也可以解析计算。一般的 neural autoencoder 能否找到类似的变换，我还不清楚。

## 6 Some Thoughts

最开始我想问的是，ABAB 和 BAAB，哪个 representation 更好？

现在看来，即使只考虑四个 tokens，这个问题也可以有几个不同的答案。

- 只允许线性地读取 context 时，ABAB 更好。
- 允许二次项之后，BAAB 更好。
- 如果使用精确的 denoiser，在这里的采样设置下，两者又几乎没有区别。

但我觉得最后那个 XOR 的例子可能更有意思。从原始数据的角度看，生成两个相互独立的 tokens 显然是错的。换了一种编码之后，独立生成恰好又是正确的。每对 tokens 仍然用四个 bits 存储，decoder 也没有猜测任何一个 token。

<div class="claim">

只是把“第二个词是什么”这个问题的一部分，换成了“第二个词和第一个词有什么关系”。

</div>

当然，如果允许 encoder 和 decoder 做任意复杂的计算，我们很容易把原来希望 diffusion 学习的东西全部交给 autoencoder。这么做还有多大意义，我觉得是值得怀疑的。这个例子吸引我的地方在于，整个变换只需要一次 XOR。

所以我现在比较感兴趣的一个问题是：

<div class="claim claim-lead">

如果限制 encoder 和 decoder 的计算量，同时要求它们尽可能准确地重构原始数据，我们能否找到一个简单的变换，使得数据中原本很难被 diffusion 学习的依赖，变得容易学习？

</div>

对于真实的 language modeling，可能很难指望通过一个简单的变换就让不同位置完全独立。其实也没有必要。只要剩下的那些依赖，恰好是我们所使用的 denoiser 比较擅长学习的，就已经很好了。

## Code

[MLP 实验](/blog-data/abab-baab/code_assignment.py) · [Polynomial Regression、Contextual Correction 和 XOR 实验](/blog-data/abab-baab/denoising_geometry.py) · [画图代码](/blog-data/abab-baab/plot_posterior.py)
