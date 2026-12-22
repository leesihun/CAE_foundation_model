"""Held-out nodes of the seven structural data sets without a model, on the same items and splits as
train.evaluate_recon(offnode=0.5, n_max=200, seed=1, q_nodes=20000).
python mls_h5.py <code dir> <data sets to score, comma list> <max items> <max query nodes> <out.json>"""
import sys, json, time, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, sys.argv[1])
import data as D, h5data
from h5data import VOCAB, STATE_TXT
D.UNK = len(VOCAB)
todo, nmax, nqm = sys.argv[2].split(","), int(sys.argv[3]), int(sys.argv[4])

def poly(d, deg):
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    c = [np.ones_like(x), x, y, z]
    if deg >= 2: c += [x*x, y*y, z*z, x*y, y*z, z*x]
    return np.stack(c, -1)

def weights(dist, idx, q, p, k, deg):
    dist, idx = dist[:, :k], idx[:, :k]
    r = dist[:, -1:] + 1e-12
    d = (p[idx] - q[:, None]) / r[..., None]
    s = np.exp(-0.5 * (2.0 * dist / r) ** 2)
    P = poly(d, deg) * s[..., None]
    G = np.einsum("qki,qkj->qij", P, P); m = G.shape[-1]
    G[:, np.arange(m), np.arange(m)] += 1e-8 * np.trace(G, axis1=1, axis2=2)[:, None]     # flat neighborhoods (sheets)
    e = np.zeros((len(q), m, 1)); e[:, 0] = 1
    c = np.linalg.solve(G, e)[..., 0]
    w = np.einsum("qki,qi->qk", P, c) * s
    return idx, w / w.sum(1, keepdims=True)

METH = dict(nearest=None, mls1_k8=(8, 1), mls1_k12=(12, 1), mls2_k24=(24, 2))
order = h5data.ALL if set(todo) & set(h5data.ALL) else []
load = order[:max(order.index(t) for t in todo) + 1]
data = h5data.H5Data(load, "infer")
rng = np.random.default_rng(1); res = {}; t0 = time.time()
for name, S in data.ds.items():
    sel = rng.choice(len(S), min(len(S), 200), replace=False); acc = {}
    for c, j in enumerate(sel):
        s = S[j]; N = len(s["coords"]); perm = rng.permutation(N); h = int(round(0.5 * N))
        held, kept = np.sort(perm[:h]), np.sort(perm[h:])
        it = data.item(rng, s, recon=True, nodes_in=kept, nq=0, p_name=0.0)               # uses up the same random numbers
        qsub = np.sort(rng.choice(len(held), 20000, replace=False)) if len(held) > 20000 else np.arange(len(held))
        if name not in todo or c >= nmax: continue
        if len(qsub) > nqm: qsub = np.sort(np.random.default_rng(int(j)).choice(qsub, nqm, replace=False))
        x = D.normalise(s["coords"])[0].astype(np.float64)
        if x.shape[1] == 2: x = np.c_[x, 0 * x[:, 0]]
        v = s["vals"].astype(np.float64)
        for k in np.where(it["enc_tag"])[0]:
            nk = kept[np.isfinite(v[kept, k])]; q = held[qsub]; q = q[np.isfinite(v[q, k])]
            if len(q) == 0 or len(nk) < 1: continue
            y = v[q, k]
            if not np.any(y): continue
            K = min(24, len(nk)); dist, idx = cKDTree(x[nk]).query(x[q], K)
            dist, idx = dist.reshape(len(q), -1), idx.reshape(len(q), -1)
            key = VOCAB[s["names"][k]] + STATE_TXT[int(s["states"][k])]; a = acc.setdefault(key, {})
            for m, par in METH.items():
                if par is None or K < par[0]: p = v[nk, k][idx[:, 0]]; pc = None
                else:
                    ii, w = weights(dist, idx, x[q], x[nk], *par); nb = v[nk, k][ii]
                    p = (nb * w).sum(1); pc = np.clip(p, nb.min(1), nb.max(1))
                a.setdefault(m, []).append(np.linalg.norm(p - y) / np.linalg.norm(y))
                if par is not None: a.setdefault(m + "_clip", []).append(np.linalg.norm((p if pc is None else pc) - y) / np.linalg.norm(y))
    if name in todo:
        res[name] = {k: {m: float(np.mean(e)) for m, e in a.items()} | {"n": len(a["nearest"])} for k, a in acc.items()}
        print(name, f"{time.time()-t0:.0f}s", flush=True); json.dump(res, open(sys.argv[5], "w"), indent=1)
