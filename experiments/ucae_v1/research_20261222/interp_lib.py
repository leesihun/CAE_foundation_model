"""Training-free interpolation at withheld nodes: raw values or asinh(y / s) values, weighted least-squares polynomials with
singular weights (same operator as interp_head/head.py), and a blend chosen by leave-one-out errors at the encoded nodes."""
import numpy as np
from scipy.spatial import cKDTree

def basis(t, deg):
    x, y, z = t[..., 0], t[..., 1], t[..., 2]
    c = [np.ones_like(x), x, y, z]
    if deg >= 2: c += [x*x, y*y, z*z, x*y, y*z, z*x]
    return np.stack(c, -1)

def weights(dist, idx, q, p, k, deg):
    """dist, idx (Q, >=k) neighbours of q in p, sorted -> idx (Q, k), weights (Q, k) of the neighbour values."""
    dist, idx = dist[:, :k], idx[:, :k]
    r = dist[:, -1:] + 1e-300
    t = (p[idx] - q[:, None]) / r[..., None]; a = dist / r
    w = np.exp(-(2*a)**2) / (a**2 + 1e-6); w = w / w.max(1, keepdims=True)
    P = basis(t, deg)
    G = np.einsum("qki,qk,qkj->qij", P, w, P); m = G.shape[-1]
    g = np.einsum("qii->qi", G)
    sc = 1 / np.sqrt(g + 1e-13 * g.sum(-1, keepdims=True) + 1e-300)
    G = G * sc[:, :, None] * sc[:, None]; G[:, np.arange(m), np.arange(m)] += 1e-10
    e = np.zeros((len(q), m, 1)); e[:, 0, 0] = sc[:, 0]
    c = np.linalg.solve(G, e)[..., 0] * sc
    W = np.einsum("qki,qi->qk", P, c) * w
    return idx, W + (1 - W.sum(1, keepdims=True)) * w / w.sum(1, keepdims=True)

def back(v, nb, s):
    """asinh value -> physical value; v may leave the range of the neighbours by at most half that range"""
    lo, hi = nb.min(1), nb.max(1); m = 0.5 * (hi - lo)
    return s * np.sinh(np.clip(v, lo - m, hi + m))

FITS = {"1_k8": (8, 1), "1_k16": (16, 1), "2_k24": (24, 2)}

def predict(x, y, xq, factors=(1.0, 3.0), fits=FITS, loo=True):
    """x (N, 3), y (N, C) finite, xq (Q, 3) -> dict of predictions (Q, C)."""
    N, C = y.shape; s = np.abs(y).mean(0); s = np.where(s > 0, s, 1.0)
    fits = {n: f for n, f in fits.items() if f[0] < N}
    K = max([f[0] for f in fits.values()] + [1]); T = cKDTree(x)
    dist, idx = T.query(xq, K); dist, idx = dist.reshape(len(xq), -1), idx.reshape(len(xq), -1)
    out = {"nearest": y[idx[:, 0]]}
    if loo and fits:
        J = np.unique(idx[:, :12]); pos = np.full(N, -1); pos[J] = np.arange(len(J))    # only the nodes that some query looks at
        d2, i2 = T.query(x[J], K + 1); self_ = i2 == J[:, None]
        self_[~self_.any(1), -1] = True                                            # coincident nodes: drop the last one
        d2, i2 = d2[~self_].reshape(len(J), K), i2[~self_].reshape(len(J), K)
        d2 = np.maximum(d2, 1e-12 * (d2[:, -1:] + 1e-300))
    E = {}
    for n, (k, deg) in fits.items():
        ii, W = weights(dist, idx, xq, x, k, deg)
        out["raw" + n] = np.einsum("qkc,qk->qc", y[ii], W)
        for f in factors:
            v = np.arcsinh(y / (f * s)); nb = v[ii]
            out[f"as{f:g}_" + n] = back(np.einsum("qkc,qk->qc", nb, W), nb, f * s)
        if loo:
            jj, U = weights(d2, i2, x[J], x, k, deg)
            E["raw" + n] = np.abs(np.einsum("qkc,qk->qc", y[jj], U) - y[J])
            for f in factors:
                v = np.arcsinh(y / (f * s)); nb = v[jj]
                E[f"as{f:g}_" + n] = np.abs(back(np.einsum("qkc,qk->qc", nb, U), nb, f * s) - y[J])
    if loo and fits:
        out |= blend(out, E, dist, np.where(np.arange(K) < 12, pos[idx], 0))
    return out

def blend(out, E, dist, idx, m=12):
    """Leave-one-out errors at the m nearest encoded nodes decide which prediction is used at the query. No truth at the query."""
    r = {}; m = min(m, idx.shape[1]); w = 1 / (dist[:, :m] + 0.3 * dist[:, m-1:m] + 1e-300)
    w = w / w.sum(1, keepdims=True)
    for name, ms in {"pair": ["raw1_k16", "as1_1_k16"], "raw": [q for q in E if q[:3] == "raw"], "as3": [q for q in E if q[:3] == "as3"], "all": list(E)}.items():
        ms = [q for q in ms if q in E]
        if not ms: continue
        e = np.stack([np.einsum("qkc,qk->qc", E[q][idx[:, :m]], w) for q in ms])    # (M, Q, C)
        P = np.stack([out[q] for q in ms])
        top = e.max(0); g = 1 / (e / np.where(top > 0, top, 1.0) + 1e-3) ** 2; g = g / g.sum(0)
        r["loo_" + name] = (g * P).sum(0)
        r["loosel_" + name] = np.take_along_axis(P, e.argmin(0)[None], 0)[0]
    return r
