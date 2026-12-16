"""Reconstruction-only coding and the difficulty of contextual denoising.

Run python denoising_geometry.py with NumPy and SciPy. No downloads or files
are needed. The optional flag --skip-mlp omits the ten small MLP trainings.
The token-pair distribution and optimization match the four-symbol experiment.
Reference platform: Python 3.12.13, NumPy 2.4.4, SciPy 1.15.3.

All tokens have marginal mass 1/4. A is group -1 and B is +1. Their joint
density relative to the product is 1 + 0.8 g_i g_j. Z=tX+(1-t)N(0,1).
The string indicates group order at increasing coordinates. Only the map
from token identity to coordinate changes in the first three studies.

1. Population projection (Gauss-Hermite integration).
Given self observation z, a degree-d neighbor model can use arbitrary
coefficient functions of (z,t). Orthogonal projection in the conditional
neighbor measure quantifies the fraction of oracle contextual correction
energy it can represent. The times are uniform in t for the summary.
2. Sample with this projected denoiser. Orthogonalize neighbor monomials
under the marginal. For fixed self observation the conditional Gram matrix
is I + rho h_self C, with C = E[h_neighbor phi phi^T] under the marginal.
Diagonalizing C once per time point implements the normal equations for all
observations. Same 16,384 scrambled Sobol noises, 40 Euler steps and nearest
code readout. Output columns are pair TV, marginal TV and group agreement,
except for the full oracle, which reports pair TV, marginal TV, group
correlation and KL. All generation metrics are numerical estimates.
3. Refit the tanh MLP with uniform time, fresh pairs and latent MSE. For
each self observation subtract the conditional mean of the network over
neighbors. Context fit = 1 - integrated squared error of this centered
predictor against the oracle correction / integrated correction energy.
It can be negative. Also report alignment, absolute errors and power.
The population integrals for this study use 32 midpoint times and a 20-node
Gauss-Hermite rule per mixture component. No trajectory states are used.
4. An invertible block autoencoder with two scalar latent coordinates.
Fit over identity plus twelve bitwise XOR operations on 4,096 samples by
minimizing the sum of marginal entropies. No explicit group labels are used
in fitting. Compare fitted independent one-dimensional posterior means
before and after the coding change, reconstructing both words in parallel.
This last comparison changes the scope of the encoder and decoder and does
not claim that a neural AE or a generally applicable language codec was fit.

Reference results
                    BAAB       ABAB
Degree 1 pair TV    0.39933    0.29459
Degree 2 pair TV    0.11008    0.26957
Degree 5 pair TV    0.04949    0.11857
Oracle pair TV      0.02709    0.02599
MLP context fit (%), mean (sample SD) across seeds
  2,000 updates     42.37 (5.51)    23.84 (2.53)
  6,000 updates     63.40 (3.94)    44.84 (3.75)
At 6,000 steps absolute context errors were 0.002681 and 0.002779.
Independent scalar denoisers: raw 0.40000 vs block AE 0.01031 pair TV.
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


def train(e, seed, times, width=32, batch=256, check=(500, 2000, 6000)):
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
            rows.append(diagnostic(params, e, times, order=20))
    return np.array(rows)



def grid(e, t, order=28):
    """Quadrature for a noisy marginal and the joint conditional weights."""
    nodes, weights = roots_hermitenorm(order)
    z = (t * e[:, None] + (1 - t) * nodes[None, :]).ravel()
    w = np.tile(weights / np.sqrt(2 * np.pi), 4) / 4
    post = softmax(-.5 * ((z[:, None] - t * e) / (1 - t))**2, axis=1)
    h, m = post @ f, post @ e
    cov = post @ (e * f) - h * m
    ratio = 1 + .8 * np.outer(h, h)
    r = .8 * np.outer(cov, h) / ratio
    cond = w[None, :] * ratio
    # Correct small quadrature errors in the conditional normalizers.
    cond /= cond.sum(1, keepdims=True)
    r -= (cond*r).sum(1,keepdims=True)
    return z, m, w, cond, r


def diagnostic(params, e, times, order=14):
    out = []
    for t in times:
        z, m, w, cond, r = grid(e, t, order)
        mass = w[:, None] * cond
        a = np.stack(np.broadcast_arrays(z[:,None],z[None,:]),axis=-1).reshape(-1,2)
        pred = predict(a,t,params)[:,0].reshape(r.shape)
        mean = (cond*pred).sum(1)
        ctx = pred - mean[:,None]
        local_error = w @ (mean-m)**2
        ctx_error = (mass * (ctx-r)**2).sum()
        power = (mass*r**2).sum()
        cross = (mass*r*ctx).sum()
        out.append([power, ctx_error, cross, local_error])
    return np.array(out)


def projection(e,t,order=64):
    z, m, w, cond, r = grid(e,t,order)
    power = (w[:,None]*cond*r**2).sum()
    # Weighted Gram-Schmidt in neighbor coordinate at fixed own observation.
    basis = [np.ones_like(r)]
    captured = []
    for d in [1,2,3]:
        a = np.broadcast_to(z**d,r.shape).copy()
        for b in basis:
            a -= b * (cond*a*b).sum(1,keepdims=True)
        a /= np.sqrt((cond*a*a).sum(1,keepdims=True))
        basis.append(a)
        captured.append(w @ ((cond*r*a).sum(1)**2))
    return np.r_[power, np.cumsum(captured)]


def proj_study():
    for nm in ['BAAB','ABAB']:
        e=u[maps[nm]]
        print(nm,"SNR, G, d=1/2/3")
        for snr in [.1,1.,2.,5.,10.,20.,40.]:
            a = projection(e,np.sqrt(snr)/(1+np.sqrt(snr)),144)
            print(snr,a[0],a[1:]/a[0])
        for order in (14,40,100):
            arr=np.array([projection(e,t,order) for t in (np.arange(80)+.5)/80])
            avg=arr.mean(0)
            print("order",order,avg[0],avg[1:]/avg[0])


def sampler(e, noise, degree, steps=40, order=80):
    """Population least squares on neighbor polynomials, then Euler sampling."""
    z = noise.copy()
    nodes, weights = roots_hermitenorm(order)
    w = np.tile(weights / np.sqrt(2*np.pi), 4) / 4
    for k in range(steps):
        t = k/steps
        grid1 = (t*e[:,None] +(1-t)*nodes[None,:]).ravel()
        def posterior(y):
            return softmax(-.5*((y[...,None]-t*e)/(1-t))**2, axis=-1)
        post = posterior(z)
        m = post @ e
        cov = post @ (e*f) - m*(post @ f)
        h = posterior(grid1) @ f
        V = np.polynomial.polynomial.polyvander(grid1, degree)
        # phi^T diag(w) phi = I
        Rinv = np.linalg.inv(np.linalg.qr(np.sqrt(w)[:,None]*V, mode='r'))
        phi = V @ Rinv
        lam, U = np.linalg.eigh(phi.T @ ((w*h)[:,None]*phi))
        b = U.T @ (phi.T @ (w*h))
        poly = np.polynomial.polynomial.polyvander(z[:,::-1], degree) @ (Rinv @ U)
        mu = m + .8 * cov * (poly*b / (1 + .8*(post @ f)[...,None]*lam)).sum(-1)
        z += (mu-z)/(steps-k)
        assert np.isfinite(z).all()
    words = abs(z[:,:,None]-e).argmin(-1)
    q = np.bincount(words[:,0]*4+words[:,1],minlength=16).reshape(4,4)/len(z)
    return [.5*abs(p-q).sum(), .5*abs(.25-q.sum(1)).sum(), (q*(np.outer(f,f)==1)).sum()]


def test_samplers():
    noise = ndtri(qmc.Sobol(d=2,scramble=True,seed=8049).random_base2(14))
    for name in ['BAAB','ABAB']:
        e = u[maps[name]]
        for degree in [0,1,2,3,5,7]:
            print('Restricted',name, degree, np.round(sampler(e,noise,degree),6))
        print('Oracle',name,score(noise,e))


def ratios(v):
    power, err, cross, local = v.T
    return np.array([1 - err/power, cross/power, err, local, power]).T


def study():
    times = (np.arange(32) + .5) / 32
    print('time integrated recovery, projection coefficient, context error, local error, context power')
    out = {"BAAB": [], "ABAB": []}
    for seed in [11,22,33,44,55]:
        for nm in out:
            r = train(u[maps[nm]],seed,times)
            out[nm].append(r)
            print(seed,nm,ratios(r.mean(1)).round(6).tolist(),round(time.time()-start,1))
    for name, ss in out.items():
        a = np.array(ss)
        print(name, "average and seed SD")
        vals = np.stack([ratios(b.mean(1)) for b in a])
        print(vals.mean(0),vals.std(0,ddof=1))
        print('bin (1/8 steps), 6k')
        print(ratios(a.mean(0)[-1].reshape(8,4,4).mean(1)))
    return out


def block_ae():
    """Fit an invertible two-word AE by minimizing empirical marginal bits.
    Candidates: identity and every single XOR of one bit into another bit.
    No group identifiers are supplied to the optimizer. Symbol IDs 0..3
    give the two input bits. Each candidate is its own inverse.
    """
    rng = np.random.default_rng(87)
    data = rng.choice(16, size=4096, p=p.ravel())
    def encode(ids, source, target):
        return ids ^ (((ids >> source) & 1) << target)
    def fit(data):
        best = None
        ids = np.arange(16)
        ops = [('identity', ids)]
        for i in range(4):
            for j in range(4):
                if i == j:
                    continue
                op = encode(ids,i,j)
                assert np.array_equal(op[op],ids)
                ops.append((f"bit {j} ^= bit {i}",op))
        for name,perm in ops:
            latent = perm[data]
            marg = np.stack([np.bincount(a,minlength=4)/len(data)
                             for a in (latent//4,latent%4)])
            cost = -(marg*np.log2(marg)).sum()
            if best is None or cost < best[0]:
                best = (cost, name, perm, marg)
        return best
    cost, name, perm, marg = fit(data)
    print('AE selected',name,'cost bits',cost,'estimated marginals',marg)
    def forward(perm,marg,steps):
        q = p.ravel()[perm].reshape(4,4)
        truth = np.stack([q.sum(1), q.sum(0)])
        product = np.outer(*truth)
        mi = (q*np.log2(q/product)).sum()
        print('latent MI bits',mi,'ideal product TV',.5*abs(q-product).sum())
        print('fitted product TV',.5*abs(np.outer(*marg)-q).sum())
        # Two scalar codes at the original coordinates. The denoiser uses
        # only its own observation and its fitted single-position prior.
        z = ndtri(qmc.Sobol(d=2, scramble=True,seed=8049).random_base2(14))
        for k in range(steps):
            t=k/steps
            post=softmax(np.log(marg)[None,:,:]-.5*((z[:,:,None]-t*u)/(1-t))**2,axis=-1)
            z += (post@u-z)/(steps-k)
        sym = abs(z[:,:,None]-u).argmin(-1)
        pair_ids = perm[4*sym[:,0]+sym[:,1]]
        g = np.bincount(pair_ids,minlength=16)/len(z)
        print('40-step decoded pair TV',.5*abs(g-p.ravel()).sum())
    baseline = np.stack([np.bincount(a,minlength=4)/len(data)
                         for a in (data//4,data%4)])
    forward(np.arange(16),baseline,40)
    forward(perm,marg,40)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--skip-mlp', action='store_true', help='Skip retraining ten neural networks.')
    args = parser.parse_args()
    proj_study()
    test_samplers()
    if not args.skip_mlp:
        study()
    block_ae()
