---
title: "ABAB vs. BAAB: What Makes a Representation Easy to Learn?"
description: "A four-token example of how the same discrete distribution can lead to different denoising problems."
date: 2026-12-15
lang: en
translationKey: abab-baab
topic: Latents
tags:
  - Diffusion Models
  - Language Models
  - Representation Learning
---

In my [previous post](/blog/denoiser-parameterization/), I looked at denoiser parameterization and training objectives in continuous diffusion language models. Throughout that post, I assumed the token embeddings were fixed.

There's another question I've been more curious about. Suppose we already have an embedding table. Pick any two tokens and swap their embeddings, then undo the swap at decoding time. How much does that affect how well the diffusion model learns?

When I first thought about this, I expected the swap to have some effect. For example, words with similar meanings might end up far apart in embedding space. But why should putting similar words close together make the distribution easier for diffusion to learn? I found that harder to answer.

So I tried a very simple example. The vocabulary has four tokens, each sentence is two tokens long, and the embeddings are one-dimensional. We can even write down the function the model has to learn.

## 1 ABAB vs. BAAB

Let the four tokens be $\textcolor{#9a5b13}{A_1,A_2},\textcolor{#0f766e}{B_1,B_2}$. We sample the first token uniformly from the four. The second token belongs to the same group as the first with probability $90\%$ and to the other group with probability $10\%$. Once we choose the group, we sample uniformly from its two tokens.

For example, given that the first token is $A_1$, the distribution of the second token is

$$
(\textcolor{#9a5b13}{0.45,\ 0.45},\ \textcolor{#0f766e}{0.05,\ 0.05}).
$$

Choosing $A_2$ as the first token gives exactly the same distribution. For the second position, knowing that the first token belongs to group A is enough.

Now consider two ways to assign embeddings to the tokens. The table shows the unnormalized coordinates $u$. I use $x=u/\sqrt{5}$ as the actual embedding so that $\mathbb E[X^2]=1$.

| | $-3$ | $-1$ | $1$ | $3$ |
|---|:---:|:---:|:---:|:---:|
| ABAB | $\textcolor{#9a5b13}{A_1}$ | $\textcolor{#0f766e}{B_1}$ | $\textcolor{#9a5b13}{A_2}$ | $\textcolor{#0f766e}{B_2}$ |
| BAAB | $\textcolor{#0f766e}{B_1}$ | $\textcolor{#9a5b13}{A_1}$ | $\textcolor{#9a5b13}{A_2}$ | $\textcolor{#0f766e}{B_2}$ |

The only change is a swap of the embeddings for $A_1$ and $B_1$.

This gives us a useful property. Each of the four tokens appears with probability $1/4$ at either position, so the marginal embedding distribution is identical for both assignments. If we add the same amount of Gaussian noise and let the model denoise each position using only its own noisy input, the optimal denoiser is also identical.

What happens if we let it see the other position as well?

I ran a simple experiment with an MLP with two hidden layers, each of width 32, and tanh activations. The two positions share the same network. I feed it $(z_{t,1},z_{t,2},t)$ for the first position and $(z_{t,2},z_{t,1},t)$ for the second. It predicts the clean embedding at each position directly and is trained with mean squared error (MSE). I use

$$
Z_{t,i}=tX_i+(1-t)\epsilon_i,\qquad
\epsilon_i\sim\mathcal N(0,1),
$$

with independent noise at the two positions and $t$ sampled uniformly from $[0,1]$.

Since there are only 16 possible token pairs, we can directly estimate the total variation (TV) distance between the generated distribution and the true distribution,

$$
\operatorname{TV}(P,Q)=\frac12\sum_{i,j}|P(i,j)-Q(i,j)|.
$$

I train with Adam for 6,000 steps and sample a fresh batch of 256 token pairs at each step. For generation, I start from two independent standard Gaussian draws and convert the predicted clean embedding to a velocity using

$$
v_\theta(z_t,t)=\frac{f_\theta(z_t,t)-z_t}{1-t}.
$$

I take 40 Euler steps, then decode the embeddings back to tokens by nearest neighbor. I use the same five random seeds for both assignments. For each seed, the network initialization, training pairs, and noise are matched across the two runs. The table reports means, with standard deviations shown for joint TV.

| Embedding | Marginal TV ↓ | Joint TV ↓ | Probability Both Tokens Belong to the Same Group |
|---|---:|---:|---:|
| ABAB | **0.065** | $0.197\pm0.059$ | 76.4% |
| BAAB | 0.089 | **$0.137\pm0.034$** | 93.0% |
| Data | 0 | 0 | 90.0% |

Marginal TV here only measures the first position, where ABAB actually does a little better.

<div class="claim">

Looking at the two positions jointly, BAAB has lower TV for all five seeds.

</div>

We can also write TV distance as $\sup_{\mathcal A}|P(\mathcal A)-Q(\mathcal A)|$. For ABAB, the event that both tokens belong to the same group alone gives a lower bound of $0.9-0.764=0.136$ on the mean joint TV.

Why does swapping two embeddings make such a difference?

## 2 What Does the Denoiser Need to Learn?

Set the noise aside for a moment. Let $g(u)$ be the group label at coordinate $u$, with $-1$ for A and $+1$ for B.

<div class="compare">
<div>
<p class="block-label">BAAB</p>

For BAAB, the group is easy to read off from the token's distance to the origin. On these four points, we have

$$
g_{\mathrm{BAAB}}(u)=\frac{u^2-5}{4}.
$$

</div>
<div>
<p class="block-label">ABAB</p>

For ABAB, polynomial interpolation gives

$$
g_{\mathrm{ABAB}}(u)=\frac{u^3-7u}{6}.
$$

</div>
</div>

BAAB is quadratic and ABAB is cubic. At first, that seems like enough to explain why BAAB might be easier to learn.

What if the model can only use a linear function?

In BAAB, group A contains $-1,1$ and group B contains $-3,3$, so both groups have mean 0. In ABAB, group A has mean $-1$ and group B has mean $1$.

<div class="claim">

The first moment carries group information in ABAB. In BAAB, it vanishes for both groups.

</div>

This difference survives the addition of noise. Writing $G=g(U)$ gives

$$
\begin{aligned}
\mathbb E[Z_t\mid G]_{\mathrm{ABAB}}&=\frac{t}{\sqrt5}G,\\
\mathbb E[Z_t\mid G]_{\mathrm{BAAB}}&=0.
\end{aligned}
$$

For BAAB, the second moment does depend on the group,

$$
\mathbb E[Z_t^2\mid G]
=(1-t)^2+t^2\left(1+\frac45G\right).
$$

So asking which representation is easier to learn seems to leave something unspecified.

> How can the model use information from the other position?

## 3 What Does One Position Need to Know About the Other?

Let's fix $t$ and drop the time subscript for now. Define

$$
m(z)=\mathbb E[X\mid Z=z],\qquad
h(z)=\mathbb E[G\mid Z=z].
$$

Here $m(z)$ is the optimal denoiser when a position sees only its own input. The value $h(z)$ tells us which group is more likely given a noisy embedding and how strongly the posterior favors it.

What I find interesting is that the diffusion model is trained to predict $X$. The information the other position needs is $h(z)$.

With $\rho=0.8$, we can write the joint distribution as

$$
p(u_1,u_2)=p(u_1)p(u_2)
\left[1+\rho g(u_1)g(u_2)\right].
$$

Given the noisy inputs at both positions, summing over $u_2$ gives

$$
p(u_1\mid z_1,z_2)
=p(u_1\mid z_1)
\frac{1+\rho g(u_1)h(z_2)}
{1+\rho h(z_1)h(z_2)}.
$$

The optimal denoiser for the first position is therefore

$$
\begin{aligned}
f^*(z_1,z_2)
&=\mathbb E[X_1\mid z_1,z_2]\\
&=m(z_1)+
\frac{\rho\,c(z_1)h(z_2)}
{1+\rho h(z_1)h(z_2)},
\end{aligned}
$$

where $c(z)=\operatorname{Cov}(X,G\mid Z=z)$.

<div class="claim">

The second input $z_2$ affects the first position's prediction only through $h(z_2)$.

</div>

Even if the second position can predict its own clean embedding very accurately, the first position still has to extract the relevant group information from the second position's noisy input.

So what does $h$ look like?

### What If the Noisy Input Lands Exactly on a Token Embedding?

Rescale $z_t$ to the original coordinates by defining

$$
r=\frac{\sqrt5}{t}z_t,\qquad
\gamma=\frac{t^2}{(1-t)^2}.
$$

Then $r=u+\sqrt{5/\gamma}\,\epsilon$, where $\gamma$ is the signal-to-noise ratio (SNR).

Suppose we observe $r=1$ in ABAB. That is exactly where $A_2$ is embedded. Which group is more likely, A or B?

My first guess would be A. And $A_2$ is indeed the most probable individual token. But both neighbors, each at a distance of 2, belong to B. The other A token is 4 units away.

Let $q=\exp(-2\gamma/5)$. In order of increasing coordinate, the four token posterior probabilities are proportional to

$$
(\textcolor{#9a5b13}{q^4},\ \textcolor{#0f766e}{q},\ \textcolor{#9a5b13}{1},\ \textcolor{#0f766e}{q}).
$$

This gives

$$
P(G=+1\mid r=1)=\frac{\textcolor{#0f766e}{2q}}{\textcolor{#9a5b13}{q^4}+\textcolor{#0f766e}{2q}+\textcolor{#9a5b13}{1}}.
$$

At $\mathrm{SNR}=1$, this probability is about $52.7\%$.

<div class="claim">

The most likely token is $\textcolor{#9a5b13}{A_2}$. The most likely group is <span class="c-b">B</span>.

</div>

At $\mathrm{SNR}=5$, the probability of B drops to $21.3\%$.

<figure>
<div style="overflow-x:auto"><img src="/blog-data/abab-baab/abab-baab.png" alt="Posterior probability of group B for BAAB and ABAB at two SNR levels" style="max-width:none;min-width:600px"></div>
<figcaption>

The vertical axis shows the probability of group B given the noisy coordinate $r$, or $(1+h(z_t))/2$. The right panel marks the two values at $r=1$.

</figcaption>
</figure>

<div class="compare">
<div class="is-a">
<p class="block-label">Top prediction only</p>

Suppose we pass only the second position's top prediction $A_2$ to the first position and treat it as the true token. Before seeing the first position's own input, we would assign it a $90\%$ probability of belonging to group <span class="c-a">A</span>.

</div>
<div class="is-b">
<p class="block-label">Full posterior</p>

If we keep the full posterior at the second position, then at $\mathrm{SNR}=1$ the first position belongs to group <span class="c-b">B</span> with probability $0.1+0.8\times 0.527\approx52.2\%$.

</div>
</div>

Even the favored group flips.

For BAAB, the probability of group B always increases with $|r|$. The ABAB case is a little more complicated. Let $a=\gamma r/5$ and $b=\exp(-4\gamma/5)$. Summing the Gaussian likelihoods gives

$$
h_{\mathrm{ABAB}}(z_t)
=\frac{b\sinh(3a)-\sinh(a)}
{b\cosh(3a)+\cosh(a)}.
$$

We can write the numerator as

$$
\sinh(a)\left[b(3+4\sinh^2(a))-1\right].
$$

For small $\gamma$, the only zero is at $a=0$. Two more zeros appear under the condition

$$
\gamma>\frac54\log 3\approx1.37
$$

On the probability path used here, this happens around $t=0.54$.

So for roughly the first half of sampling, ABAB only needs the sign of the noisy input to decide which group is more likely. As the noise decreases, that decision reverses near the origin.

## 4 Which One Is Easier to Learn?

So far I've been looking at the optimal denoiser. Even if we know exactly what this function looks like, how do we tell how easy it is to learn?

Start with a simple approximation problem. As before, write $z_i$ for $z_{t,i}$. Suppose the first position can use any function of its own input $z_1$ and time $t$, while its dependence on $z_2$ is limited to a polynomial of degree at most $d$,

$$
f_d(z_1,z_2,t)=\sum_{k=0}^d a_k(z_1,t)z_2^k.
$$

This lets us vary how the model can use context. At $d=0$, the model can recover the optimal denoiser that uses only its own input. At $d=1$, it can also choose how much weight to give $z_2$ for each $z_1$ and $t$.

Start with BAAB. Both groups are symmetric about the origin, so even given the first token, the second position's noisy coordinate still has conditional mean zero. It follows that

$$
\mathbb E[Z_2\mid Z_1,t]=0,\qquad
\mathbb E[X_1Z_2\mid Z_1,t]=0.
$$

For any fixed $z_1$ and $t$, the optimal linear regression coefficient is

$$
a_1^*(z_1,t)=
\frac{\operatorname{Cov}(X_1,Z_2\mid z_1,t)}
{\operatorname{Var}(Z_2\mid z_1,t)}=0.
$$

<div class="claim">

So for BAAB, $d=1$ and $d=0$ give exactly the same optimal denoiser, however flexible $a_0$ and $a_1$ are.

</div>

For higher degrees, we can likewise fix $z_1,t$ and solve for the optimal coefficients by least squares. I used numerical integration to compute the conditional moments, then ran the resulting denoisers through the same sampler as before to see how well they recovered the joint distribution.

| Maximum Degree | ABAB Joint TV ↓ | BAAB Joint TV ↓ |
|---|---:|---:|
| 0 | 0.400 | 0.399 |
| 1 | **0.295** | 0.399 |
| 2 | 0.270 | **0.110** |
| 3 | 0.216 | **0.110** |
| 5 | 0.119 | **0.049** |
| 7 | 0.060 | **0.042** |
| Optimal Denoiser | 0.026 | 0.027 |

For both this experiment and the MLP experiment above, I estimate TV using the same set of 16,384 initial noise samples, obtained by applying the inverse standard normal CDF to scrambled Sobol points. The last row uses the exact $f^*$ derived above. It still includes discretization error from 40 Euler steps and finite-sample error.

The change from $d=1$ to $d=2$ is what I find most interesting.

<div class="claim">

If the model can only use the other position's input linearly, I'd choose ABAB. As soon as the model can also use $z_2^2$, I'd choose BAAB.

</div>

We saw earlier that a cubic polynomial can represent the ABAB group labels exactly at the four embedding coordinates. Why is joint TV still 0.216 at $d=3$? Once we add noise, the model has to handle inputs across the entire real line. The function $h(z_2)$ we derived above is already more complicated than a cubic, as is the posterior mean that uses it.

### What About Neural Networks?

The MLP from the first experiment can use both odd and even features. The fact that a quadratic represents the BAAB group labels exactly tells us very little about which representation a neural network learns first.

So I looked at how much of the correction from the other position the MLP learns during training.

Write $r^*=f^*-m$. For the trained network, I fix the current position's input, average the prediction over the conditional distribution of the other input, and subtract that average from the network's output,

$$
r_\theta=f_\theta-\mathbb E[f_\theta\mid Z_1,t].
$$

This lets us compare the part of the prediction that varies with context, even if the network still makes errors when denoising the current position. I measure it using

$$
\eta=1-\frac{\mathbb E[(r_\theta-r^*)^2]}
{\mathbb E[(r^*)^2]}.
$$

A denoiser that ignores context gets $\eta=0$. Recovering $r^*$ exactly gives $\eta=1$. Using context poorly can make the score negative. The expectations are taken over $t$ and noisy inputs drawn by corrupting samples from the true data distribution.

| Training Steps | ABAB | BAAB |
|---|---:|---:|
| 2,000 | 23.8% | 42.4% |
| 6,000 | 44.8% | 63.4% |

At first glance, it looks like BAAB really is easier to learn. But once we look at the numerator and denominator separately, the absolute squared errors at 6,000 steps are quite close, at 0.00278 for ABAB and 0.00268 for BAAB. The denominators differ more, at 0.00504 and 0.00733, respectively.

I find this interesting too. Changing the embeddings also changes how much an optimal use of context can reduce MSE. The two models have about the same amount of error left in their corrections, but that error accounts for a much larger share of the possible gain in ABAB.

The polynomial regression experiment tells us which dependencies a given function class can express. Understanding why the trained MLP behaves this way will take a closer look at its learning dynamics.

## 5 What If We Use an Autoencoder?

This brings me back to a question I considered in [What Should a Continuous Language Latent Represent?](/blog/latent-represent/). If the decoder can generate text conditioned on the latent, it can predict some of the information itself. Here I want to require exact reconstruction of every original token from the latents. How much can we still simplify the diffusion model's job?

In the ABAB and BAAB example, swapping embeddings leaves the mutual information between the two positions unchanged. Each swap is an invertible transformation applied separately at each position.

What if we let the encoder see both tokens at once?

Each token takes exactly two bits to represent. The first bit $S$ indicates its group, and the second bit $J$ indicates its index within the group. Consider the encoder

$$
\begin{aligned}
Z_1&=(S_1,J_1),\\
Z_2&=(S_1\oplus S_2,J_2).
\end{aligned}
$$

Here $\oplus$ denotes XOR. The second position now records whether it belongs to the same group as the first. It used to record its own group.

To decode, we apply XOR again,

$$
S_1\oplus(S_1\oplus S_2)=S_2.
$$

Since the two tokens belong to the same group with probability 0.9 for every possible first token, $S_1\oplus S_2$ is independent of the first token. The within-group indices are also sampled independently. Thus

<div class="claim claim-lead">

$$
p(Z_1,Z_2)=p(Z_1)p(Z_2).
$$

</div>

We now only need to learn two separate distributions,

$$
\begin{aligned}
p(Z_1)&=(0.25,0.25,0.25,0.25),\\
p(Z_2)&=(0.45,0.45,0.05,0.05).
\end{aligned}
$$

Of course, I built this example knowing exactly how the two positions were related, so writing down the encoder was easy. Could I find it from samples alone?

I ran a small experiment. Choose one of the four bits and replace it with its XOR with one of the other three bits. There are $4\times3=12$ such choices. Including the identity mapping gives 13 candidate autoencoders, each with 100% reconstruction accuracy.

I drew 4,096 token pairs from the true distribution, used this batch to estimate the marginal entropies of the two positions, and chose the candidate that minimized

$$
\hat H(Z_1)+\hat H(Z_2).
$$

Since every candidate is invertible, $\hat H(Z_1,Z_2)$ is the same for all of them. Minimizing the sum of the marginal entropies therefore amounts to minimizing the empirical mutual information between the two latents.

The search recovered exactly the transformation above. I mapped each pair of bits to one of the original four embedding coordinates and used the empirical frequencies at each position to compute its posterior mean. The two positions are denoised independently throughout sampling.

| Encoder | Reconstruction Accuracy | $I(Z_1;Z_2)$ | Decoded Joint TV ↓ |
|---|---:|---:|---:|
| Identity | 100% | 0.531 bit | 0.400 |
| XOR | 100% | 0 bit | 0.010 |

I compute mutual information under the true distribution and joint TV after 40 sampling steps and decoding back to the original token pairs. The search only considered 13 invertible transformations, and the denoiser can be computed analytically. I still don't know whether a general neural autoencoder could find a similar transformation.

## 6 Some Thoughts

I started with the question of which representation is better, ABAB or BAAB.

Even with four tokens, there are several answers.

- ABAB does better when the denoiser can only use context linearly.
- BAAB does better once we allow quadratic terms.
- With the exact denoiser, the two are almost indistinguishable under the sampling setup I used here.

I think the XOR example may be more interesting. Sampling the two original tokens independently gives the wrong distribution. After the change of representation, independently sampling the two latents gives exactly the right distribution after decoding. Each token pair still takes four bits, and decoding recovers both tokens deterministically.

<div class="claim">

We have turned part of the question “What is the second token?” into “How does the second token relate to the first?”

</div>

If we let the encoder and decoder do arbitrarily complicated computations, we could easily hand off everything we originally wanted diffusion to learn to the autoencoder. I'm not sure how much that would buy us. What draws me to this example is that the whole transformation takes a single XOR.

The question I'm most interested in now is this.

<div class="claim claim-lead">

If we limit the computation available to the encoder and decoder while asking them to reconstruct the original data as accurately as possible, can we find a simple transformation that makes difficult dependencies easier for diffusion to learn?

</div>

In real language modeling, it seems unlikely that a simple transformation could make different positions fully independent. It would already be enough for the remaining dependencies to be ones our denoiser can learn well.

## Code

[MLP experiment](/blog-data/abab-baab/code_assignment.py) · [Polynomial regression, contextual correction, and XOR experiments](/blog-data/abab-baab/denoising_geometry.py) · [Plotting code](/blog-data/abab-baab/plot_posterior.py)
