"""Baseline for the held-out-node evaluation: linear (Delaunay) and nearest-neighbour interpolation from the half of the
nodes that is kept, same metric as olbc_eval.py (pooled rel-L1 per field, mean over fields)."""
import sys, json
import numpy as np
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
sys.path.insert(0, sys.argv[1])
import olbc
data = olbc.OLBCData(sys.argv[2], "test")
n_max = int(sys.argv[3])
rng = np.random.default_rng(1)
res = {}
for name, items in data.ds.items():
    acc = {m: {f: [0.0, 0.0] for f in olbc.FIELDS} for m in ("linear", "nearest")}
    for j in range(min(n_max, len(items))):
        s = items[j]
        xy = s["coords"][:, :2].astype(np.float64)
        N = len(xy)
        perm = rng.permutation(N)
        qn, nin = np.sort(perm[:N // 2]), np.sort(perm[N // 2:])
        for k, f in enumerate(olbc.FIELDS):
            y = s["vals"][:, k].astype(np.float64)
            if not np.isfinite(y).all():
                continue
            near = NearestNDInterpolator(xy[nin], y[nin])(xy[qn])
            lin = LinearNDInterpolator(xy[nin], y[nin])(xy[qn])
            lin = np.where(np.isfinite(lin), lin, near)
            for m, p in (("linear", lin), ("nearest", near)):
                acc[m][f][0] += np.abs(p - y[qn]).sum(); acc[m][f][1] += np.abs(y[qn]).sum()
    res[name] = {m: {f: 100 * a / b for f, (a, b) in d.items()} for m, d in acc.items()}
    for m in res[name]:
        res[name][m]["mean"] = float(np.mean([res[name][m][f] for f in olbc.FIELDS]))
        print(name, m, {k: round(v, 3) for k, v in res[name][m].items()}, flush=True)
json.dump(res, open(sys.argv[4], "w"), indent=1)