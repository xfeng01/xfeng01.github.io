---
title: "Revisiting Self-Conditioning as Computation Reuse"
description: "Why can a denoiser improve its prediction on the same noisy input, and does that prediction still help at the next timestep?"
date: 2026-12-29
lang: en
translationKey: revisit-self-conditioning
topic: Diffusion
tags:
  - Diffusion Language Models
  - Self-Conditioning
---

In my [earlier post on self-conditioning](/blog/self-conditioning/), I pointed out that for fixed $x_t$ and $t$, the model's first prediction is completely determined by those two inputs. Feeding it back tells the model nothing new about the original text. In a recent experiment, I added noise to a batch of documents and ran the model twice on the same noisy inputs at the same timestep, using its first prediction as the condition for the second pass. The embedding MSE dropped from 0.2504 to 0.2193. Why would giving the model a result it had computed itself help it make a better prediction?

<div class="example">

<samp>The <strong>keys</strong> to the cabinet <strong>are</strong> missing.</samp>

</div>

Suppose we add noise to every word embedding in this sentence. On the first pass, the model gets `keys` right, but the nearby singular noun `cabinet` leads it to predict `is` instead of `are`. The verb position can attend to the second position from the very first layer. But at which layer does the model figure out that the second word is `keys`?

If it takes until the last layer, then by the time the model figures this out, the last attention operation at the verb position is already over. Feed the predictions for the whole sentence back in, and the verb position can use the prediction for `keys` from the first layer of the second pass, potentially correcting `is` to `are`. We never told the model that the subject was `keys`. **A result that took until the last layer to compute on one pass is available from the first layer on the next.**

## 1 Self-Conditioning as Recurrent Computation

Let $z$ be the token embeddings of a piece of text and $x_t$ the embeddings after adding noise. With `x` denoting the current $x_t$ and `z_hat` the model's prediction of $z$, a simplified version of my sampling loop looks like this.

```python
previous = zeros_like(x)
for t, t_next in schedule:
    z_hat = denoiser(x, t, previous)
    x = step(x, z_hat, t, t_next)
    previous = z_hat
```

We use `z_hat` twice. The second-to-last line updates `x`, and the last line saves `z_hat` as the condition for the next pass. Even if we delete that last line, the previous prediction still affects the next pass through the updated `x`. What do we gain by passing it in separately?

Take the simple linear interpolation $x_t=tz+(1-t)\epsilon$. Let $\hat z_t$ be the current prediction. An Euler step from $t$ to $t+\Delta t$ gives

$$
\begin{aligned}
x_{t+\Delta t}
&=x_t+\Delta t\,\frac{\hat z_t-x_t}{1-t}\\
&=(1-\lambda)x_t+\lambda\hat z_t,
\end{aligned}
$$

where $t<1$ and $\lambda=\Delta t/(1-t)$. At each position, the Transformer I use concatenates the current noisy embedding with the clean embedding predicted on the previous pass and applies a linear projection. Omitting the bias and the position index, the input projection at the next step is

$$
\begin{aligned}
h^{(0)}
&= W_x x_{t+\Delta t}+W_m\hat z_t\\
&=(1-\lambda)W_x x_t
  +(\lambda W_x+W_m)\hat z_t.
\end{aligned}
$$

Without self-conditioning, the same matrix $W_x$ acts on $x_t$ and $\hat z_t$ in the input projection, and the Euler step determines their relative weights. With self-conditioning, the model can learn a separate matrix $W_m$ for the previous prediction. Now set $\Delta t=0$. The noisy input $x_t$ stays fixed, but the next pass still receives the extra term $W_m\hat z_t$.

This is the difference between the two passes in the experiment I started with. If I always set `previous` to zero, a deterministic network will give me the same result no matter how many times I run it. Keeping `previous` gives us a computational path through $2L$ layers in two passes through an $L$-layer Transformer. The two passes share parameters, though, and only the predicted clean embeddings pass through the self-conditioning input. If the first pass figured out which word was the subject but left that judgment entirely in an intermediate hidden state, the next pass has no direct access to it.

## 2 Denoising Error Decomposition

Back to the original question. For fixed $x_t$ and $t$, which part of the error can a second pass reduce? Let the subscript $j$ index forward passes. The first two predictions are

$$
\begin{aligned}
\hat z_1 &= f_\theta(x_t,t,0),\\
\hat z_2 &= f_\theta(x_t,t,\hat z_1).
\end{aligned}
$$

Since $\hat z_1$ is a deterministic function of $x_t$ and $t$,

$$
\mathbb E[z\mid x_t,t,\hat z_1]
=\mathbb E[z\mid x_t,t]
\equiv \mu_t(x_t).
$$

Both predictions have exactly the same optimum under MSE. As in my [post on denoiser parameterization](/blog/denoiser-parameterization/), we can decompose the expected error on any pass as

$$
\begin{aligned}
\mathbb E\|z-\hat z_j\|^2
={}&\mathbb E\|z-\mu_t(x_t)\|^2\\
&+\mathbb E\|\mu_t(x_t)-\hat z_j\|^2.
\end{aligned}
$$

The first term is the Bayes risk. We'd incur this much error even if we could compute the conditional mean exactly. The second term is the excess risk. It measures how far the model's prediction after $j$ passes is from that conditional mean. Suppose a single forward pass could compute $\mu_t(x_t)$ exactly. Then the function

$$
f_\theta(x_t,t,m)=\mu_t(x_t)
$$

would attain the minimum MSE on both passes while completely ignoring the condition. If we only look at the optimal denoiser, it's hard to see why we'd want self-conditioning in the first place.

This leaves the question of what a trained network actually does. During training, [Analog Bits](https://arxiv.org/abs/2208.04202) sets the condition to zero half the time. The other half, it uses a first prediction at the same $x_t$ and $t$ as the condition, stopping the gradient through that first pass. The target is $z$ in both cases.

I tried a simple experiment with a Transformer trained for 20,000 steps on OpenWebText. I took 128 documents from the validation set and added noise up to $t=0.3$. I held those 128 noisy inputs fixed, starting with a zero condition and feeding each prediction back into the next pass. The table gives the MSE per embedding dimension.

| Forward pass | MSE ↓ |
| ---: | ---: |
| 1 | 0.2504 |
| 2 | 0.2193 |
| 4 | **0.2136** |
| 8 | 0.2174 |

I don't know the conditional means for these 128 noisy inputs. But when we subtract the expected errors of the two passes, the Bayes risk cancels out. So even without knowing the optimal denoiser, we can estimate how much the second pass reduced the mean squared distance to the conditional mean. Here the estimate per dimension is $0.2504-0.2193=0.0311$.

The MSE on the eighth pass was a little higher than on the fourth. It's worth distinguishing two questions here. In a [fixed-point iteration](https://arxiv.org/html/2607.00714v1), we might ask how close $\hat z_{j+1}$ is to $\hat z_j$. For denoising, we care about how close $\hat z_j$ is to $\mu_t(x_t)$.

## 3 Within-Step and Cross-Step Self-Conditioning

During sampling, both $x_t$ and $t$ change. The previous step's prediction was computed on a different input, so we can't directly apply the conditional mean identity above. In my earlier post, I thought of reusing the previous step's prediction as a way to save computation. If we followed the training procedure and made a fresh prediction from zero at the current timestep before using it for self-conditioning, we'd need two forward passes per step. But if I put that forward pass back in, would the previous step's prediction still help?

I compared the two settings below. Both run the model twice per step, and the second pass always uses the first prediction at the current step. I only change the condition on the first pass.

<figure>
  <img src="/blog/revisit-self-conditioning/feedback.svg" alt="Two passes at each of the first two timesteps. The top row starts each step at zero. The bottom row passes the output of the second call at the first step to the first call at the next step." width="448" height="164" style="max-width:560px">
  <figcaption>

Schematic. Each $f_\theta$ is one forward pass. The arrows show only the self-conditioning inputs. The top row starts every step at zero. The bottom row starts only the first step at zero. Both update $x_t$ as usual.

  </figcaption>
</figure>

For the current $x_{t_k}$ and $t_k$, write the model as a function of the condition, $F_k(m)=f_\theta(x_{t_k},t_k,m)$. Let $m_k$ be the last prediction at step $k$.

<div class="compare">
<div>
<p class="block-label">Within-step</p>

$$
m_k=F_k(F_k(0)).
$$

Start every step at zero. Pass the prediction from the first call to the second.

</div>
<div>
<p class="block-label">Within-step + cross-step</p>

$$
m_k=F_k(F_k(m_{k-1})).
$$

Start only the first step at zero. Each subsequent step starts from the previous step's prediction.

</div>
</div>

Both settings use $m_k$ to update the diffusion state for the next step. If we count only the arrows in the figure, we get 32 in the first setting and 63 in the second over 32 sampling steps. The extra 31 arrows connect adjacent timesteps.

Consider the two timesteps in the figure. At the first step, neither setting has a previous prediction to use. Starting from the same noise, both therefore give the same $m_1$ and $x_{t_2}$. At the second step, the condition for the first pass is zero in one case and $m_1$ in the other, so the predictions may differ. We use each prediction only to condition the second pass. **It's the output of the second pass, $m_2$, that we use to update $x_{t_2}$.** Even if the first predictions differ, as long as both settings give the same $m_2$, the input to the next step, $x_{t_3}$, will be the same. If this holds at every step, the entire sampling trajectory is identical.

I ran 32 steps of Euler sampling with the same model, initial noise, and decoder. For comparison, I also included the results with one forward pass per step. I generated 1,000 documents per setting and used GPT-2 Large to compute generative perplexity (Gen PPL).

| Initial condition | 1 pass/step | 2 passes/step |
| --- | ---: | ---: |
| Zero | 815.40 | 608.47 |
| Previous step | 431.84 | **315.77** |

Reusing the previous step's prediction took 32 forward passes in total and gave a Gen PPL of 431.84. Computing a fresh prediction from zero at every timestep took 64 passes and gave a higher Gen PPL of 608.47. I'm more interested in the rightmost column, though. In both settings the second pass already receives a prediction **from the current timestep**. The difference is how that prediction was computed.

<div class="claim">

With 64 forward passes in both cases, letting the first pass of each step use the previous step's prediction lowered Gen PPL from 608.47 to 315.77.

</div>

So at least at some steps, the effect of the initial condition survived both passes. The final Gen PPL tells us little about how that effect accumulated. I also used just one training seed, and mean within-document token entropy fell from 5.709 to 5.543 in the rightmost column. It's hard to judge overall text quality from these results alone.

When I last wrote about self-conditioning, I was thinking mostly about a single position switching back and forth between A and B. If the previous prediction already leaned toward A, the next pass might be more likely to predict A again. But in the example with `keys`, if both `keys` and `is` become more stable, the sentence is still wrong. We'd like the model to keep its prediction for `keys` and change its prediction for `is` at a different position.

So there's a simple experiment I'd like to try. Hold $x_t$ and $t$ fixed again. On the second pass, zero out the condition just at `keys`, keeping the first predictions at every other position. Does the denoising error specifically at the verb go up? This reminds me of a question that came up in [ABAB vs. BAAB](/blog/abab-baab/). One position had to predict which of four tokens it was, but the other only needed to know whether it belonged to group A or B. Here, the verb may only need to know whether the subject is singular or plural.

Looking back at the sampling loop, what strikes me now is that the last two lines use the same `z_hat`. When we choose the denoiser's prediction target based on how we want to update $x_t$, we also decide what the next forward pass can reuse directly.

<div class="claim claim-lead">

Is the best representation for updating the diffusion state also the one we'd most like to pass on to the next forward pass?

</div>
