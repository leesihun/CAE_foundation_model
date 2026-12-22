"""Withheld nodes of the seven structural data sets without a model: raw against asinh interpolation, same items and splits as
train.evaluate_recon(offnode=0.5, n_max=200, seed=1, q_nodes=20000) (see mls_h5.py).
python asinh_h5.py <code dir> <data set> <max items> <max query nodes> <out.json>"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np
sys.path.insert(0, sys.argv[1])
import data as D, h5data, interp_lib as L
from asinh_olbc import low_priority
from h5data import VOCAB, STATE_TXT
low_priority(); D.UNK = len(VOCAB); todo, nmax, nqm = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
data = h5data.H5Data(h5data.ALL[:h5data.ALL.index(todo) + 1], "infer")
rng = np.random.default_rng(1); t0 = time.time(); acc = {}
for name, S in data.ds.items():
    sel = rng.choice(len(S), min(len(S), 200), replace=False)
    for c, j in enumerate(sel):
        s = S[j]; N = len(s["coords"]); perm = rng.permutation(N); h = int(round(0.5 * N))
        held, kept = np.sort(perm[:h]), np.sort(perm[h:])
        it = data.item(rng, s, recon=True, nodes_in=kept, nq=0, p_name=0.0)                # uses up the same random numbers
        qsub = np.sort(rng.choice(len(held), 20000, replace=False)) if len(held) > 20000 else np.arange(len(held))
        if name != todo or c >= nmax: continue
        if len(qsub) > nqm: qsub = np.sort(np.random.default_rng(int(j)).choice(qsub, nqm, replace=False))
        x = D.normalise(s["coords"])[0].astype(np.float64)
        if x.shape[1] == 2: x = np.c_[x, 0 * x[:, 0]]
        v = s["vals"].astype(np.float64); fin = np.isfinite(v); groups = {}
        for k in np.where(it["enc_tag"])[0]: groups.setdefault((fin[kept, k].tobytes(), fin[held[qsub], k].tobytes()), []).append(k)
        for ks in groups.values():                                                         # channels defined on the same nodes share neighbours
            nk = kept[fin[kept, ks[0]]]; q = held[qsub]; q = q[fin[q, ks[0]]]
            if len(q) == 0 or len(nk) < 1: continue
            P = L.predict(x[nk], v[nk][:, ks], x[q])
            for c2, k in enumerate(ks):
                y = v[q, k]; ty = np.linalg.norm(y)
                if ty == 0: continue
                a = acc.setdefault(VOCAB[s["names"][k]] + STATE_TXT[int(s["states"][k])], {})
                for m, p in P.items():
                    e = p[:, c2] - y; a.setdefault(m, []).append((np.linalg.norm(e) / ty, np.abs(e).sum() / np.abs(y).sum()))
res = {k: {m: np.mean(e, 0).tolist() for m, e in a.items()} | {"n": len(a["nearest"])} for k, a in acc.items()}
json.dump(res, open(sys.argv[5], "w"), indent=1); print(todo, len(res), "channels", f"{time.time()-t0:.0f}s", flush=True)
