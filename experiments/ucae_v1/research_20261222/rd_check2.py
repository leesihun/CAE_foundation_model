"""Check of rd_node.py with honest bits: code tables come from the validation split only, rare symbols pay an escape code,
coarse nodes pay 24 bits, the scale pays 32 bits; the error is measured on the output of a separate decoder that sees
only (symbols, coarse values, scale, step, coordinates).
python rd_check.py <code dir> <olbc dir> <olbc_lin|olbc_rub> <n test items>"""
import sys
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, sys.argv[1])
import olbc
A = 48                                                               # |q| <= A has its own symbol, else escape

def fps_order(x):
    d = np.full(len(x), np.inf); o = np.zeros(len(x), int); i = 0
    for t in range(len(x)):
        o[t] = i; d = np.minimum(d, ((x - x[i]) ** 2).sum(1)); i = int(d.argmax())
    return o

def levels(xy):                                                      # from coordinates only
    o = fps_order(xy); cnt = [len(xy)]
    while cnt[-1] > 100: cnt.append(cnt[-1] // 2)
    cnt = cnt[::-1]; L = []
    for a, b in zip(cnt[:-1], cnt[1:]):
        p, q = xy[o[:a]], xy[o[a:b]]; k = min(12, a)
        dist, idx = cKDTree(p).query(q, k); r = dist[:, -1:]; d = (p[idx] - q[:, None]) / r[..., None]
        x, y = d[..., 0], d[..., 1]; P = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
        s = np.exp(-2 * (dist / r) ** 2)
        L.append((o[:a], o[a:b], idx, np.linalg.pinv(P * s[..., None], rcond=1e-6)[:, 0] * s))
    return o[:cnt[0]], L

def steps(step, n): return [step * max(0.25, 2.0 ** (-0.5 * (n - 1 - l))) for l in range(n)]
def context(m, st): return np.clip(np.floor(2 * np.log2(m / st + 1e-3)), -8, 14).astype(int) + 8

def encode(v, step, c0, L):
    rec = np.zeros_like(v); mag = np.zeros_like(v)
    coarse = np.float32(v[:, c0]); rec[:, c0] = coarse; mag[:, c0] = step; S, C = [], []
    for st, (pa, new, idx, W) in zip(steps(step, len(L)), L):
        pred = (rec[:, pa][:, idx] * W).sum(-1); m = mag[:, pa][:, idx[:, :6]].mean(-1); e = v[:, new] - pred
        q = np.where(np.abs(e) < 0.6 * st, 0, np.rint(e / st)).astype(np.int64)
        S.append(q); C.append(context(m, st)); rec[:, new] = pred + q * st; mag[:, new] = 0.5 * np.abs(q * st) + 0.5 * m
    return coarse, S, C

def decode(coarse, S, step, xy):                                     # no access to v, contexts or the encoder state
    c0, L = DEC; out = np.zeros((len(coarse), len(xy))); out[:, c0] = coarse
    for q, st, (pa, new, idx, W) in zip(S, steps(step, len(L)), L):
        out[:, new] = np.einsum("nqk,qk->nq", out[:, pa][:, idx], W) + q * st
    return out

def table(S, C):
    T = np.full((23, 2 * A + 2), 0.05)
    for q, c in zip(S, C):
        s = np.where(np.abs(q) <= A, q + A, 2 * A + 1); np.add.at(T, (c.ravel(), s.ravel()), 1)
    return -np.log2(T / T.sum(1, keepdims=True))

def cost(S, C, T):
    b = 0.0
    for q, c in zip(S, C):
        esc = np.abs(q) > A; s = np.where(esc, 2 * A + 1, q + A); b += T[c, s].sum()
        b += (2 * np.floor(np.log2(np.abs(q[esc]) - A)) + 2).sum()     # Elias gamma + sign
    return float(b)

def load(split, n):
    it = olbc.OLBCData(sys.argv[2], split, datasets=(sys.argv[3],)).ds[sys.argv[3]]
    pick = np.linspace(0, len(it) - 1, min(n, len(it))).astype(int)
    return np.stack([it[int(j)]["vals"] for j in pick]).astype(np.float64), it[0]["coords"][:, :2].astype(np.float64)

Yt, xy = load("test", int(sys.argv[4])); Yv, _ = load("val", 32); c0, L = levels(xy); DEC = levels(xy.copy()); N = len(xy)   # the decoder builds its own levels from the coordinates
for su, ss in [tuple(map(float, a.split(','))) for a in sys.argv[5:]]:
    B, E = [], []
    for f in range(5):
        st = su if f < 2 else ss; g = lambda Y: Y[np.isfinite(Y[:, :, f]).all(1), :, f]
        yv, y = g(Yv), g(Yt); s = np.float32(np.abs(y).mean(1, keepdims=True))
        T = table(*encode(yv / np.abs(yv).mean(1, keepdims=True), st, c0, L)[1:])
        coarse, S, C = encode(y / s, st, c0, L)
        yh = decode(coarse, S, st, xy) * s
        B.append((cost(S, C, T) + len(y) * (24 * len(c0) + 32)) / y.size); E.append(100 * np.abs(yh - y).sum() / np.abs(y).sum())
    print(f"{sys.argv[3]} steps u {su} s {ss}: {np.mean(B):.3f} bit/value  rel-L1 {np.mean(E):.3f} %  per field bits", np.round(B, 2), "err", np.round(E, 3), flush=True)
