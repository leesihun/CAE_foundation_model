"""Withheld nodes of OLBC (half of them) without a model: raw against asinh interpolation.
python asinh_olbc.py <code dir> <olbc folder> <split> <mask seed> <processes> <out.json> [every]
Mask of item j: default_rng([seed, j]).permutation(N), first half withheld (= interp_head/train_head.py)."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "1"
import sys, json, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, sys.argv[1])

def low_priority():
    if os.name == "nt":
        import ctypes; k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)        # below normal: do not slow a running training

def init(a):
    low_priority()
    global data, L; import olbc, interp_lib as L
    data = olbc.OLBCData(a[2], a[3])

def one(t):
    from scipy.interpolate import LinearNDInterpolator
    n, j, seed = t; s = data.ds[n][j]; x = s["coords"].astype(np.float64); N = len(x)
    if x.shape[1] == 2: x = np.c_[x, 0*x[:, 0]]
    x[:, 2] = 0
    p = np.random.default_rng([seed, j]).permutation(N); q, i = np.sort(p[:N//2]), np.sort(p[N//2:])
    y = s["vals"].astype(np.float64); ok = np.isfinite(y).all(0); y = np.where(ok, y, 0.0)
    P = L.predict(x[i], y[i], x[q], factors=(1.0, 3.0, 10.0))
    sc = np.abs(y[i]).mean(0); sc[sc == 0] = 1
    r = LinearNDInterpolator(x[i][:, :2], np.c_[y[i], np.arcsinh(y[i]/sc)])(x[q][:, :2])
    P["raw_tri"] = np.where(np.isfinite(r[:, :5]), r[:, :5], P["nearest"])
    P["as1_tri"] = np.where(np.isfinite(r[:, 5:]), np.sinh(r[:, 5:])*sc, P["nearest"])
    P["mean_tri"] = 0.5*(P["raw_tri"] + P["as1_tri"])
    a = np.abs(y[q]); top = a >= np.quantile(a, 0.99, axis=0)
    f = lambda z: np.stack([np.abs(z).sum(0), (z*z).sum(0), (np.abs(z)*top).sum(0)])
    return n, j, ok, f(y[q]), {m: f(v - y[q]) for m, v in P.items()}

if __name__ == "__main__":
    a = sys.argv; seed, np_, ev = int(a[4]), int(a[5]), int(a[7]) if len(a) > 7 else 1; t0 = time.time()
    init(a); todo = [(n, j, seed) for n, it in data.ds.items() for j in range(0, len(it), ev)]
    with Pool(np_, init, (a,)) as pool: R = pool.map(one, todo, chunksize=4)
    res = {}
    for n in data.ds:
        S = [r for r in R if r[0] == n]; T = sum(r[3] for r in S); res[n] = {"items": len(S)}
        for m in S[0][4]:
            e = sum(r[4][m] for r in S)/T; res[n][m] = dict(l1=(100*e[0]).tolist(), l2=(100*np.sqrt(e[1])).tolist(), top1=(100*e[2]).tolist())
    json.dump(res, open(a[6], "w"), indent=1); ns = list(res)
    print(f"{a[3]} seed {seed}: items", [res[n]["items"] for n in ns], f"{time.time()-t0:.0f}s\nmethod            rel-L1 " + " ".join(f"{n:>9s}" for n in ns) + "   rel-L2 ...   top-1% ...")
    for m in list(res[ns[0]])[1:]:
        print(f"{m:16s} " + "   |".join(" ".join(f"{np.mean(res[n][m][k]):9.3f}" for n in ns) for k in ("l1", "l2", "top1")))
