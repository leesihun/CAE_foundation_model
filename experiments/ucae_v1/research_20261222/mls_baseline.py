"""Held-out nodes without a model: local rules that use only the k nearest encoded nodes and reproduce polynomials
exactly (moving least squares; polyharmonic RBF + polynomial). Same metric as olbc_eval.py --offnode.
The mesh is fixed, so the weights of one random split are computed once and applied to all items.
python mls_baseline.py <code dir> <olbc dir> <n splits> <keep fraction> <out.json>"""
import sys, json, time
import numpy as np
from scipy.spatial import cKDTree, Delaunay
sys.path.insert(0, sys.argv[1])
import olbc


def poly(d, deg):
    x, y = d[..., 0], d[..., 1]
    c = [np.ones_like(x)]
    if deg >= 1: c += [x, y]
    if deg >= 2: c += [x * x, x * y, y * y]
    if deg >= 3: c += [x**3, x * x * y, x * y * y, y**3]
    return np.stack(c, -1)


def mls(q, p, k, deg):
    dist, idx = cKDTree(p).query(q, k)
    r = dist[:, -1:]
    d = (p[idx] - q[:, None]) / r[..., None]
    w = np.exp(-(2.0 * dist / r) ** 2)                               # Gaussian weight in units of r_k
    P = poly(d, deg)                                                 # (Q, k, m)
    s = np.sqrt(w)[..., None]
    pin = np.linalg.pinv(P * s, rcond=1e-6)                          # (Q, m, k)
    return idx, pin[:, 0] * s[..., 0]                                # value at the query = constant term


def rbf(q, p, k, deg):
    dist, idx = cKDTree(p).query(q, k)
    r = dist[:, -1:]
    d = (p[idx] - q[:, None]) / r[..., None]
    P = poly(d, deg); m = P.shape[-1]
    R = np.linalg.norm(d[:, :, None] - d[:, None], axis=-1) ** 3
    A = np.zeros((len(q), k + m, k + m)); A[:, :k, :k] = R; A[:, :k, k:] = P; A[:, k:, :k] = P.transpose(0, 2, 1)
    b = np.zeros((len(q), k + m, 1)); b[:, :k, 0] = (dist / r) ** 3; b[:, k, 0] = 1
    A[:, np.arange(k + m), np.arange(k + m)] += 1e-10
    return idx, np.linalg.solve(A, b)[:, :k, 0]


def delaunay(q, p):
    t = Delaunay(p); s = t.find_simplex(q)
    T = t.transform[s]; b = np.einsum("qij,qj->qi", T[:, :2], q - T[:, 2])
    W = np.concatenate([b, 1 - b.sum(1, keepdims=True)], 1); idx = t.simplices[s].copy()
    out = s < 0
    if out.any():
        n = cKDTree(p).query(q[out])[1]
        idx[out] = n[:, None]; W[out] = [1, 0, 0]
    return idx, W


METHODS = {"nearest": lambda q, p: (cKDTree(p).query(q)[1][:, None], np.ones((len(q), 1))),
           "delaunay": delaunay,
           "mls1_k8": lambda q, p: mls(q, p, 8, 1), "mls2_k8": lambda q, p: mls(q, p, 8, 2),
           "mls2_k12": lambda q, p: mls(q, p, 12, 2), "mls2_k16": lambda q, p: mls(q, p, 16, 2),
           "rbf1_k8": lambda q, p: rbf(q, p, 8, 1), "rbf1_k16": lambda q, p: rbf(q, p, 16, 1),
           "rbf2_k16": lambda q, p: rbf(q, p, 16, 2), "rbf2_k24": lambda q, p: rbf(q, p, 24, 2)}

data = olbc.OLBCData(sys.argv[2], "test")
n_split, keep = int(sys.argv[3]), float(sys.argv[4])
V = {}
for name, it in data.ds.items():
    V[name] = np.stack([it[j]["vals"] for j in range(len(it))]).astype(np.float64)      # (n, N, 5)
    xy = it[0]["coords"][:, :2].astype(np.float64)
rng = np.random.default_rng(1)
acc = {n: {m: np.zeros((2, 5)) for m in METHODS} for n in V}
for s in range(n_split):
    perm = rng.permutation(len(xy)); c = int(round(keep * len(xy)))
    nin, qn = np.sort(perm[:c]), np.sort(perm[c:])
    for m, f in METHODS.items():
        idx, W = f(xy[qn], xy[nin])
        for n, v in V.items():
            for k in range(5):
                y = v[:, :, k]; ok = np.isfinite(y).all(1); y = y[ok]
                yq = y[:, qn]; p = (y[:, nin][:, idx] * W).sum(-1)
                acc[n][m][0, k] += np.abs(p - yq).sum(); acc[n][m][1, k] += np.abs(yq).sum()
    print("split", s, flush=True)
res = {}
for n in V:
    for m in METHODS:
        e = 100 * acc[n][m][0] / acc[n][m][1]
        res[f"{n}/{m}"] = [*map(float, e), float(e.mean())]
        print(f"{n} {m:10s}", np.array2string(e, precision=3, suppress_small=True), f"mean {e.mean():.3f}", flush=True)
json.dump(res, open(sys.argv[5], "w"), indent=1)
