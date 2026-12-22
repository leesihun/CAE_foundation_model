"""Rate-distortion of node-wise predictive coding without any network: nodes in levels (coarse -> fine), every new node is
predicted from its nearest already decoded nodes (MLS), the residual is quantized (closed loop) and its cost is the
empirical entropy given a causal context (magnitude of the decoded residuals of the neighbours).
python rd_node.py <code dir> <olbc dir> <olbc_lin|olbc_rub> <n items> <domain: lin|asinh> <out.json>"""
import sys, json
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, sys.argv[1])
import olbc

def weights(q, p, k, deg):
    k = min(k, len(p)); dist, idx = cKDTree(p).query(q, k); r = dist[:, -1:]
    d = (p[idx] - q[:, None]) / r[..., None]; x, y = d[..., 0], d[..., 1]
    P = np.stack([np.ones_like(x), x, y] + ([x * x, x * y, y * y] if deg == 2 else []), -1)
    s = np.exp(-2 * (dist / r) ** 2)
    return idx, (np.linalg.pinv(P * s[..., None], rcond=1e-6)[:, 0] * s).astype(np.float32)

def fps_order(x, m):
    d = np.full(len(x), np.inf); o = np.zeros(m, int); i = 0
    for t in range(m):
        o[t] = i; d = np.minimum(d, ((x - x[i]) ** 2).sum(1)); i = int(d.argmax())
    return o

def cond_entropy(sym, ctx):
    """bits in total: sum over contexts of n_c * H(sym | c); one table per context, shared by all items."""
    b = 0.0
    for c in np.unique(ctx):
        _, n = np.unique(sym[ctx == c], return_counts=True); b += float(-(n * np.log2(n / n.sum())).sum())
    return b

data = olbc.OLBCData(sys.argv[2], "test", datasets=(sys.argv[3],)); it = data.ds[sys.argv[3]]
n = min(int(sys.argv[4]), len(it)); pick = np.linspace(0, len(it) - 1, n).astype(int)
Y = np.stack([it[int(j)]["vals"] for j in pick]).astype(np.float32); xy = it[0]["coords"][:, :2].astype(np.float64)
N = len(xy); order = fps_order(xy, N); cnt = [N]
while cnt[-1] > 100: cnt.append(cnt[-1] // 2)
cnt = cnt[::-1]
lev = []
for a, b in zip(cnt[:-1], cnt[1:]):
    lev.append((order[:a], order[a:b], *weights(xy[order[a:b]], xy[order[:a]], 12, 2)))
res = []
for f in range(5):
    y = Y[:, :, f]; y = y[np.isfinite(y).all(1)]; s = np.abs(y).mean(1, keepdims=True)
    v = y / s if sys.argv[5] == "lin" else np.arcsinh(y / s)
    for step in (0.0025, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32):
        rec = np.zeros_like(v); mag = np.zeros_like(v); bits = 0.0
        c = order[:cnt[0]]; st = step / 4                                 # coarse nodes finer: their error is inherited
        q = np.rint(v[:, c] / st); rec[:, c] = q * st; bits += cond_entropy(q.ravel(), np.zeros(q.size, int)); mag[:, c] = step
        for l, (pa, new, idx, W) in enumerate(lev):
            st = step * max(0.25, 2.0 ** (-0.5 * (len(lev) - 1 - l)))
            pred = (rec[:, pa][:, idx] * W).sum(-1); m = mag[:, pa][:, idx[:, :6]].mean(-1)
            q = np.rint((v[:, new] - pred) / st)
            q = np.where(np.abs(v[:, new] - pred) < 0.6 * st, 0, q)      # dead zone
            ctx = np.clip(np.floor(2 * np.log2(m / st + 1e-3)), -8, 14).astype(int)
            bits += cond_entropy(q.ravel(), ctx.ravel()); rec[:, new] = pred + q * st
            mag[:, new] = 0.5 * np.abs(q * st) + 0.5 * m
        yh = rec * s if sys.argv[5] == "lin" else np.sinh(np.clip(rec, -30, 30)) * s
        res.append((f, step, bits / v.size, 100 * float(np.abs(yh - y).sum() / np.abs(y).sum())))
R = np.array(res); out = {}
# best split of the bits between the fields: per target mean bits, greedy over the measured (bits, error) points
C = {f: R[R[:, 0] == f][:, 2:4] for f in range(5)}
grid = np.arange(0.0, 20.0, 0.05)
curve = {f: np.interp(grid, C[f][np.argsort(C[f][:, 0]), 0], C[f][np.argsort(C[f][:, 0]), 1], left=np.nan) for f in C}
for f in C: print(olbc.FIELDS[f], " ".join(f"{b:.2f}b:{e:.2f}%" for b, e in C[f][::-1]), flush=True)
best = {0: 0.0}; dp = np.full(int(5 * 6 / 0.05) + 1, np.inf); dp[0] = 0.0
for f in C:
    nd = np.full_like(dp, np.inf)
    for i, e in enumerate(curve[f]):
        if np.isfinite(e) and i < len(dp): nd[i:] = np.minimum(nd[i:], dp[:len(dp) - i] + e)
    dp = nd
for t in (0.5, 1.0, 1.75, 2.5, 4.0):
    out[t] = float(dp[:int(round(5 * t / 0.05)) + 1].min() / 5); print(f"{sys.argv[3]} {sys.argv[5]} {t} bit/value -> mean rel-L1 {out[t]:.3f} %", flush=True)
json.dump(dict(points=res, best=out), open(sys.argv[6], "w"), indent=1)
