"""Four-symbol test of code assignment in continuous language diffusion.

Run: python code_assignment.py
Requires NumPy and SciPy. Uses CPU only. No downloads, checkpoints, or files written.

The two tokens agree in group (A or B) with probability 0.9. Within a group
the two words are equiprobable. Word pairs, training noise, model initialization
and evaluation points are paired by seed across all three assignments.
The name of each assignment is the group sequence at increasing coordinate.
Index 0 and index 1 are A, index 2 and index 3 are B.

For the early visibility diagnostic, V = E[E[group | noisy coordinate]^2],
where group is encoded as -1/+1. This is an oracle quantity, not a network score.

The model takes (own noisy value, neighbor noisy value, t) and predicts one
clean scalar. Its two 32-wide tanh layers share weights between positions.
It trains on fresh pairs with t uniform and unweighted clean-latent MSE.
The Gaussian path uses unit noise, z_t = t*x + (1-t)*noise. Evaluation uses
Euler integration from t=0 to 1, then nearest-code readout. The oracle uses
the exact conditional mean on the same path and the same finite Euler grid.

Rows are 500, 2000 and 6000 Adam updates. Columns are pair TV, first position
TV, agreement correlation E[f1*f2], and KL(generated || target) in nats.
P(same group) = (1 + agreement correlation) / 2. Deviation from 0.9 gives a
lower bound on pair TV. TV is measured on the empirical distribution from
16,384 fixed scrambled Sobol starting points. The oracle TV includes both
time discretization and quadrature error. SD refers to variation over seeds.


Reference run with Python 3.12.13, NumPy 2.4.4 and SciPy 1.15.3
Mean over seeds 11, 22, 33, 44, 55 after 6,000 steps

Order  Pair TV (sample SD)  Marginal TV  P(same group)  Oracle pair TV (40)
AABB   0.15307 (0.02094)     0.09543       0.91972          0.01879
BAAB   0.13702 (0.03440)     0.08921       0.92965          0.02709
ABAB   0.19743 (0.05919)     0.06500       0.76410          0.02599

Final pair TV by paired seed (rounded to 4 decimals)
Order        11       22       33       44       55
AABB     0.1404   0.1457   0.1794   0.1296   0.1702
BAAB     0.1128   0.1885   0.1199   0.1560   0.1079
ABAB     0.2264   0.2347   0.2533   0.1608   0.1119

All three code assignments share the same single-token inference problem
up to relabeling. This does not fix the difficulty of joint inference.
These are descriptive comparisons without a claim of statistical significance.

This is a controlled toy calculation, not an ELF-B or natural-language result.
"""

import os

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import time
import numpy as np
from scipy.stats import qmc
from scipy.special import ndtri, roots_hermitenorm, softmax

start = time.time()
u = np.array([-3., -1., 1., 3.]) / np.sqrt(5.)
f = np.array([-1., -1., 1., 1.])
p = (1 + 0.8 * np.outer(f, f)) / 16.
maps = {"AABB": [0, 1, 2, 3], "BAAB": [1, 2, 0, 3], "ABAB": [0, 2, 1, 3]}


def opt(z, t, e):
    """Gaussian posterior of one token, reweighted by the other token's evidence."""
    a = -0.5 * ((z[..., None] - t * e) / (1 - t))**2
    a = np.exp(a - a.max(-1, keepdims=True))
    a = a / a.sum(-1, keepdims=True)
    b = a * (1 + 0.8 * (a @ f)[:, ::-1, None] * f)
    return (b @ e) / b.sum(-1)


def predict(z, t, params, cache=False):
    x = np.stack([z, z[:, ::-1], np.broadcast_to(t, z.shape)], axis=-1).reshape(-1, 3)
    w, b, v, c, h, d = params
    a = np.tanh(x @ w + b)
    r = np.tanh(a @ v + c)
    y = (r @ h + d).reshape(-1, 2)
    return (y, x, a, r) if cache else y


def score(zt, e, steps=40, params=None):
    z = zt.copy()
    for k in range(steps):
        t = k / steps
        mu = opt(z, t, e) if params is None else predict(z, t, params)
        z += (mu - z) / (steps - k)
    i = np.argmin(abs(z[..., None] - e), axis=-1)
    g = np.bincount(i[:, 0] * 4 + i[:, 1], minlength=16).reshape(4, 4) / len(z)
    return np.array([
        .5 * abs(p - g).sum(),
        .5 * abs(.25 - g.sum(1)).sum(),
        (g * np.outer(f, f)).sum(),
        np.sum((g > 0) * np.where(g > 0, g * np.log(np.maximum(1e-15, g) / p), 0)),
    ])


def train(e, seed, zt, width=32, batch=256, check=(500, 2000, 6000)):
    rng = np.random.default_rng(seed)
    params = [
        rng.normal(size=(3, width)) / np.sqrt(3), np.zeros(width),
        rng.normal(size=(width, width)) / np.sqrt(width), np.zeros(width),
        rng.normal(size=(width, 1)) / np.sqrt(width), np.zeros(1),
    ]
    m = [np.zeros_like(v) for v in params]
    s = [np.zeros_like(v) for v in params]
    rows = []
    for k in range(1, max(check) + 1):
        # Draw the symbols before using their assigned coordinates.
        words = np.searchsorted(p.ravel().cumsum(), rng.random(batch))
        tgt = np.stack([e[words // 4], e[words % 4]], axis=-1)
        t = rng.random((batch, 1))
        z = t * tgt + (1 - t) * rng.normal(size=tgt.shape)
        y, x, a, r = predict(z, t, params, True)

        # Manual backward pass for the mean square over all 2 * batch scalars.
        dy = (y - tgt).reshape(-1, 1) / batch
        dr = dy @ params[4].T * (1 - r * r)
        da = dr @ params[2].T * (1 - a * a)
        grads = [x.T @ da, da.sum(0), a.T @ dr, dr.sum(0), r.T @ dy, dy.sum(0)]
        lr = .003 * np.sqrt(1 - .999**k) / (1 - .9**k)
        for j, g in enumerate(grads):
            m[j] = .9 * m[j] + .1 * g
            s[j] = .999 * s[j] + .001 * g * g
            params[j] -= lr * m[j] / (np.sqrt(s[j]) + 1e-8)
        if k in check:
            rows.append(score(zt, e, 40, params))
    return np.array(rows)


def visibility(e, gamma):
    """Gauss-Hermite quadrature on Y = sqrt(gamma) * X + N(0,1)."""
    nodes, weights = roots_hermitenorm(120)
    y = (np.sqrt(gamma) * e[:, None] + nodes[None, :]).ravel()
    w = np.tile(weights / np.sqrt(2 * np.pi), 4) / 4
    post = softmax(np.sqrt(gamma) * y[:, None] * e - gamma * e**2 / 2, axis=1)
    return w @ (post @ f)**2


def main():
    assert np.allclose(p.sum(1), .25)
    assert np.isclose(p[f[:, None] == f[None, :]].sum(), .9)
    for name, perm in maps.items():
        e = u[perm]
        assert "".join("A" if bit < 0 else "B" for bit in f[e.argsort()]) == name
        print(name, "visibility at SNR 0.1 / 1 / 5", [visibility(e, g) for g in (.1, 1., 5.)])
    zt = ndtri(qmc.Sobol(d=2, scramble=True, seed=8049).random_base2(14))
    print("oracle (40, 160 steps): TV pair, TV marginal, E[f f], KL(g||p)")
    for name, perm in maps.items():
        print(name, score(zt, u[perm], 40), score(zt, u[perm], 160))
    out = {key: [] for key in maps}
    for seed in [11, 22, 33, 44, 55]:
        for name, perm in maps.items():
            r = train(u[perm], seed, zt)
            out[name].append(r)
            print(seed, name, np.round(r, 4).tolist(), round(time.time() - start, 1))
    for name, x in out.items():
        print(name, "mean", np.round(np.mean(x, 0), 5), "std", np.round(np.std(x, 0, ddof=1), 5))
        print("Final P(same group):", (1 + np.mean(x, 0)[-1, 2]) / 2)


if __name__ == "__main__":
    main()
