---
title: "Some Thoughts on Denoiser Parameterization and Training in Continuous Diffusion Language Models"
description: "A comparison of latent prediction, posterior prediction, and their learning objectives in continuous language diffusion."
date: 2026-12-13
lang: en
translationKey: denoiser-parameterization
topic: Latents
tags:
  - Diffusion Models
  - Language Models
  - Representation Learning
---

While reading papers on continuous diffusion language models, I noticed that different papers use different denoiser designs and training objectives. LangFlow [1] uses posterior prediction with cross-entropy (CE). Plaid [2] and RePlaid [3] use posterior prediction with mean squared error (MSE). ELF [4] predicts the latent directly, using MSE for denoising and CE for the final decoding step. These categories describe the denoising stage within each model's broader training objective. To me, the simplest approach is to carry over the original continuous diffusion design and train a model to predict the latent directly with MSE. How easy this is to learn for categorical data remains an open question.

Since DeepMind introduced *Continuous Diffusion for Categorical Data* (CDCD) [5] in 2022, many studies have explored how to apply continuous diffusion to discrete data. These models have made substantial empirical progress. I think we still have much to learn about **what makes continuous diffusion for categorical data learnable**.

In this post, I share my current thinking on how three combinations of denoiser parameterization and training objective differ in their optimal solutions, loss geometry, and gradient signals.

## 1 Latent Prediction vs. Posterior Prediction

Suppose we have a fixed embedding matrix $E\in\mathbb{R}^{V\times d}$, where $V$ is the vocabulary size and $d$ is the embedding dimension. Let $e_v\in\mathbb{R}^d$ be the embedding of token $v$, so the $v$th row of $E$ is $e_v^\top$. For a discrete token $y$, its continuous representation is $x=e_y$.

Consider a Gaussian corruption process given by

$$
z_t=a_tx+b_t\epsilon,\qquad
\epsilon\sim\mathcal N(0,I).
$$

For simplicity, I suppress the token position index and assume that the denoiser can observe the entire noisy sequence. I represent embeddings and probability distributions as column vectors and use uniform loss weighting across diffusion times for this analysis.

### Latent Prediction + MSE

We train the network to predict the clean latent $\hat x=f_\theta(z_t,t)$ directly by minimizing

$$
\mathcal L_{\mathrm{Latent-MSE}}
=\frac{1}{2}\mathbb E\|\hat x-x\|^2.
$$

The optimal prediction is the conditional mean

$$
f^*(z_t,t)=\mathbb E[x\mid z_t,t].
$$

Since $x$ can take only finitely many embedding values, we can also write the optimal solution as

$$
f^*(z_t,t)
=\sum_{v=1}^{V}p(y=v\mid z_t,t)e_v.
$$

Writing $p=p(y\mid z_t,t)$ for the true token posterior gives

$$
f^*=E^\top p.
$$

**For discrete data with fixed token embeddings, the optimal continuous denoiser is the expected embedding under the token posterior.** We can predict this expectation directly or compute it from a predicted posterior.

### Posterior Prediction + MSE

Suppose the network outputs a vector of vocabulary logits $g_\theta$. Applying softmax gives the predicted posterior

$$
q=\operatorname{softmax}(g_\theta(z_t,t)).
$$

We map the posterior back to continuous space using the embedding matrix to obtain

$$
\hat x=E^\top q.
$$

We can still supervise the predicted latent using the MSE objective

$$
\mathcal L_{\mathrm{Posterior-MSE}}
=\frac{1}{2}\mathbb E\|E^\top q-x\|^2.
$$

An optimal prediction satisfies

$$
E^\top q^*=E^\top p,
$$

The choice $q^*=p$ satisfies this condition, as does any other posterior with the same expected embedding.

### Posterior Prediction + CE

Another approach is to supervise the predicted posterior directly with the CE objective

$$
\mathcal L_{\mathrm{Posterior-CE}}
=-\mathbb E[\log q(y)].
$$

For a given noisy input, the conditional expectation of this loss decomposes as

$$
\begin{aligned}
\mathcal R_{\mathrm{CE}}
&=-\sum_{v=1}^{V}p_v\log q_v\\
&=H(p)+D_{\mathrm{KL}}(p\|q).
\end{aligned}
$$

The entropy $H(p)$ of the true posterior is independent of the model parameters, so minimizing CE is equivalent to minimizing the KL divergence between the true and predicted posteriors. This yields the optimum

$$
q^*=p.
$$

When sampling from the continuous diffusion model, we can still obtain the denoising output via $\hat x=E^\top q$.

The three methods have the following optimal solutions.

| Method | Prediction | Optimality Condition | Optimal Denoising Output |
|---|---|---|---|
| Latent + MSE | $\hat x$ | $\hat x=E^\top p$ | $E^\top p$ |
| Posterior + MSE | $q$ | $E^\top q=E^\top p$ | $E^\top p$ |
| Posterior + CE | $q$ | $q=p$ | $E^\top p$ |

With sufficient model capacity and optimization to a global minimum, all three methods yield the same optimal continuous denoiser when the posterior-based methods use the expected embedding during sampling.

**Given the same optimal denoising function, which combination of parameterization and training objective makes it easiest for a neural network to learn?**

## 2 How Do MSE and CE Differ?

To understand the difference between MSE and CE, we can fix the posterior parameterization and isolate the effect of the loss function on learning.

Let $p$ be the true posterior and $q$ the posterior predicted by the network. For MSE, the conditional mean lets us decompose the conditional risk as

$$
\begin{aligned}
\mathcal R_{\mathrm{MSE}}
=&\frac{1}{2}\|E^\top q-E^\top p\|^2\\
&+\frac{1}{2}\mathbb E_{y\sim p}
\|e_y-E^\top p\|^2.
\end{aligned}
$$

The second term is the irreducible error and is independent of the model's prediction. MSE therefore minimizes

$$
\begin{aligned}
D_{\mathrm{MSE}}(p,q)
&=\frac{1}{2}\|E^\top(q-p)\|^2\\
&=\frac{1}{2}(q-p)^\top EE^\top(q-p).
\end{aligned}
$$

For CE, removing the entropy of the true posterior leaves

$$
D_{\mathrm{CE}}(p,q)=D_{\mathrm{KL}}(p\|q).
$$

If we write $q=p+\delta$ and assume $p_v>0$ for all tokens, then near the optimum we have

$$
D_{\mathrm{KL}}(p\|p+\delta)
\approx\frac{1}{2}\sum_{v=1}^{V}\frac{\delta_v^2}{p_v}.
$$

The two loss functions thus induce different geometries in probability space given by

$$
G_{\mathrm{MSE}}=EE^\top,\qquad
G_{\mathrm{CE}}(p)=\operatorname{diag}(1/p).
$$

The MSE geometry depends on the embedding matrix $E$, whereas the local CE geometry depends on the true posterior $p$. MSE measures how probability errors affect the expected embedding. CE measures those errors directly in probability space.

For example, suppose three tokens have embeddings $-1,0,1$. Consider the two posteriors

$$
p=(0.4,0.2,0.4)^\top,\qquad
q=(0.1,0.8,0.1)^\top.
$$

These distinct distributions have the same expected embedding,

$$
E^\top p=E^\top q=0.
$$

Embedding-space MSE gives these two posteriors the same loss. CE can distinguish them.

In language models, we typically have $V\gg d$. We also have

$$
\operatorname{rank}(EE^\top)\leq d.
$$

Many directions in probability space leave the expected embedding unchanged, so direct MSE supervision is limited to directions that affect that embedding. CE uniquely identifies the true posterior.

**If continuous diffusion only needs the posterior mean, does the neural network need to learn the full posterior?**

CE provides more complete supervision by asking the network to learn additional information about the posterior. The current continuous denoising update uses only the posterior mean.

This additional supervision might help the network develop better internal representations and indirectly improve its ability to learn the denoising function. I think that calls for an empirical test. The fact that the data are discrete leaves open whether CE is better suited than MSE to learning continuous diffusion.

## 3 Gradient Analysis

So far, I have focused on the optimal solutions of different training objectives and on how they measure prediction error. Even when different losses yield the same optimal denoising function, they can provide very different gradient signals to a neural network.

### Latent + MSE

When the network predicts the latent directly, the loss for a single training example is

$$
\mathcal L_{\mathrm{Latent-MSE}}
=\frac{1}{2}\|\hat x-x\|^2.
$$

Its gradient with respect to the network output is

$$
\nabla_{\hat x}\mathcal L_{\mathrm{Latent-MSE}}
=\hat x-x.
$$

For a given noisy input, the conditional expectation of this gradient is

$$
\mathbb E[\nabla_{\hat x}\mathcal L\mid z_t,t]
=\hat x-E^\top p.
$$

The output gradient is simply the prediction residual, and the expected negative gradient points directly toward the optimal denoising output.

### Posterior + MSE

For posterior prediction, the network outputs logits $g$. We apply softmax to get the posterior $q$ and then compute the expected embedding using

$$
q=\operatorname{softmax}(g),\qquad
\hat x=E^\top q.
$$

The corresponding loss is

$$
\mathcal L_{\mathrm{Posterior-MSE}}
=\frac{1}{2}\|E^\top q-x\|^2.
$$

The gradient with respect to the posterior is

$$
\nabla_q\mathcal L
=E(E^\top q-x).
$$

The softmax Jacobian is

$$
J_q=\operatorname{diag}(q)-qq^\top.
$$

Applying the chain rule gives the gradient with respect to the logits

$$
\nabla_g\mathcal L_{\mathrm{Posterior-MSE}}
=J_qE(E^\top q-x).
$$

For token $v$, the logit gradient is

$$
\frac{\partial\mathcal L}{\partial g_v}
=q_v(e_v-\hat x)^\top(\hat x-x).
$$

The gradient signal for each token depends on the identity of the true token and on how the token's centered embedding aligns with the current prediction residual. Its current predicted probability $q_v$ also scales the signal.

For the true token $y$, we have $x=e_y$, so

$$
\frac{\partial\mathcal L}{\partial g_y}
=-q_y\|\hat x-e_y\|^2.
$$

In a fixed, bounded embedding space, the true token's logit gradient can be very small when its predicted probability $q_y$ is low enough, even when the prediction is far from the true embedding.

For a given noisy input, the conditional expectation of the logit gradient is

$$
\mathbb E[\nabla_g\mathcal L\mid z_t,t]
=J_qEE^\top(q-p).
$$

In Posterior + MSE, both the embedding geometry and the softmax Jacobian shape how probability prediction errors propagate to the logits.

### Posterior + CE

For CE, let $s_y\in\mathbb R^V$ be the one-hot vector for the true token. The loss is

$$
\mathcal L_{\mathrm{Posterior-CE}}
=-s_y^\top\log q.
$$

Its gradient with respect to the posterior is

$$
\nabla_q\mathcal L
=-\frac{s_y}{q},
$$

Division here is elementwise. Applying the softmax Jacobian gives

$$
\nabla_g\mathcal L_{\mathrm{Posterior-CE}}
=q-s_y.
$$

For a given noisy input, the conditional expectation of the logit gradient is

$$
\mathbb E[\nabla_g\mathcal L\mid z_t,t]
=q-p.
$$

Multiplying the CE gradient by the softmax Jacobian leaves a logit gradient expressed entirely in terms of the predicted probabilities and the target.

For the true token $y$, the logit gradient is

$$
\frac{\partial\mathcal L}{\partial g_y}
=q_y-1.
$$

As $q_y\to 0$, the gradients under MSE and CE have different limits,

$$
\begin{aligned}
\frac{\partial\mathcal L_{\mathrm{MSE}}}{\partial g_y}
&\to 0,\\
\frac{\partial\mathcal L_{\mathrm{CE}}}{\partial g_y}
&\to -1.
\end{aligned}
$$

When the model assigns very low probability to the correct token, CE still provides a strong corrective signal, while the logit gradient under Posterior + MSE can already be very small. I think this is an important difference in how the two training objectives behave during optimization.

### Comparing the Learning Signals

The table gives the conditional expected gradients for all three methods.

| Method | Output Space | Expected Output Gradient |
|---|---|---|
| Latent + MSE | Latent | $\hat x-E^\top p$ |
| Posterior + MSE | Logits | $J_qEE^\top(q-p)$ |
| Posterior + CE | Logits | $q-p$ |

Latent + MSE and Posterior + CE provide relatively direct error signals in latent space and logit space, respectively. Posterior + MSE backpropagates the latent-space error to the logits through the embedding matrix and the softmax Jacobian.

We can also compare the curvature of the three objectives near the optimum. Consider the Hessian of the conditional expected loss with respect to the network output. At the optimum, assuming $q=p$ and $p_v>0$ for all tokens, we have

$$
\begin{aligned}
H_{\mathrm{Latent-MSE}}&=I_d,\\
H_{\mathrm{Posterior-MSE}}&=J_pEE^\top J_p,\\
H_{\mathrm{Posterior-CE}}&=J_p.
\end{aligned}
$$

Here $J_p=\operatorname{diag}(p)-pp^\top$. The corresponding ranks are

$$
\begin{aligned}
\operatorname{rank}(H_{\mathrm{Latent-MSE}})&=d,\\
\operatorname{rank}(H_{\mathrm{Posterior-MSE}})&\leq d,\\
\operatorname{rank}(H_{\mathrm{Posterior-CE}})&=V-1.
\end{aligned}
$$

Because $V\gg d$, Posterior + MSE has many directions in logit space with zero second-order curvature. CE constrains every nonredundant direction in the probability simplex. Some of these directions can still have small curvature under CE, so whether CE is better conditioned remains open.

These objectives define three different learning problems.

- **Latent + MSE** directly learns the posterior mean that continuous diffusion needs in a low-dimensional space.
- **Posterior + MSE** makes predictions in a high-dimensional categorical space and receives supervision through a low-dimensional embedding space.
- **Posterior + CE** directly supervises the full categorical distribution and then extracts the posterior mean that continuous diffusion needs.

Posterior + MSE stands out to me because it combines a high-dimensional categorical parameterization with low-dimensional latent supervision. This design may take advantage of the structure of the embedding codebook, and it also introduces an extra transformation of the gradient.

This analysis concerns gradients and Hessians with respect to network outputs. The practical learnability of all three methods also depends on how those outputs vary with the network parameters.

## 4 Some Thoughts

I think **we should consider denoiser parameterization and training objective together** when asking whether MSE or CE is better suited to categorical data.

Latent + MSE directly learns the statistic that continuous diffusion needs. It treats the codebook embeddings as regression targets and learns a continuous-valued function. How effectively a neural network can learn this conditional mean from discrete data remains worth studying.

Posterior + CE provides more complete supervision and preserves a strong corrective signal for the true token even when its predicted probability is very low. It asks the network to learn the full posterior, which contains more information than the generation process needs. I think it is still unclear whether this extra information helps the network learn better representations or makes the problem harder to learn.

Even with the prediction target and loss function held fixed, parameterization itself can have a substantial effect on learnability. For example, the Output Prior in Plaid [2] uses Bayes' rule to factor the posterior into an analytical likelihood and a learned contextual prior.

$$
p(y_i\mid z_t,t)
\propto
p(z_{t,i}\mid y_i,t)
p(y_i\mid z_{t,-i},t).
$$

By incorporating known analytical structure, the Output Prior changes what the network has to learn and the gradient signal it receives during training, all under the same loss and for the same optimal denoising function.

I think understanding the learnability of continuous diffusion for categorical data involves at least three questions.

- **Representation.** How should we represent discrete data?
- **Parameterization.** How should we represent the function the neural network needs to learn?
- **Training objective.** How can we supervise that function effectively?

This analysis focuses on optimal solutions with fixed token embeddings, a given diffusion time, and sufficient model capacity. Deciding which design works best also requires understanding learnable embeddings, loss weighting across diffusion times, finite training compute, and learning dynamics within the network.


Ultimately, empirical performance will guide the choice of parameterization and training objective. How best to evaluate these models is itself a question worth studying.


## References

[1] Chen et al. **LangFlow: Continuous Diffusion Rivals Discrete in Language Modeling.** 2026. arXiv:2604.11748.

[2] Gulrajani and Hashimoto. **Likelihood-Based Diffusion Language Models.** NeurIPS 2023. arXiv:2305.18619.

[3] Yang et al. **Continuous Diffusion Scales Competitively with Discrete Diffusion for Language.** 2026. arXiv:2605.18530.

[4] Hu et al. **ELF: Embedded Language Flows.** 2026. arXiv:2605.10938.

[5] Dieleman et al. **Continuous Diffusion for Categorical Data.** 2022. arXiv:2211.15089.
