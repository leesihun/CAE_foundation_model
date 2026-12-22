"""Point clouds of one validation sample per dataset, dataset sizes, and a pair of increments -> data3.js. CPU only, read-only."""
import json, os, sys
import numpy as np, h5py
P = "C:/Users/Lee/Desktop/Huni/Foundation_model/experiments/ucae_v1"
sys.dont_write_bytecode = True
sys.path[:0] = [P]
import h5data
V = h5data.VOCAB
def col(s, name, state=1):
    for k, (n, c) in enumerate(zip(s["names"], s["states"])):
        if V[n] == name and c == state: return s["vals"][:, k]
    raise KeyError(name)
U3 = ["u_x", "u_y", "u_z"]
rng = np.random.default_rng(0); out = {}; cnt = {}
for ds, f in h5data.FILES.items():
    with h5py.File(h5data.SRC + f + ".h5", "r") as h: cnt[ds] = len(h["data"])
print(cnt)
pick = dict(ex1=0, ex2=49, ex5=7 * 399 + 250, ex6=3 * 399 + 220, ex8=17, ex9=5 * 19 + 15, ex10=127)
d = h5data.H5Data(h5data.ALL, "infer")
for ds, items in d.ds.items():
    s = items[min(pick[ds], len(items) - 1)]; x = s["coords"].astype(float); N, K = s["vals"].shape
    if ds in ("ex2", "ex5"): x = x + np.stack([col(s, c) for c in U3], 1)
    if ds == "ex6":
        u = np.stack([col(s, c) for c in U3], 1); x = x + u; c = np.linalg.norm(u - np.stack([col(s, c, 0) for c in U3], 1), axis=1)
    elif ds == "ex9": c = np.hypot(col(s, "u_x"), col(s, "u_y"))
    else: c = col(s, "von_mises")
    sel = np.arange(N)
    if ds == "ex2":
        x0 = s["coords"]; w = np.ptp(x0[:, 2]); cut = np.abs(x0[:, 2]) < .012 * w
        a = np.flatnonzero(cut); b = np.flatnonzero((x0[:, 2] < 0) & ~cut)
        sel = np.r_[rng.choice(a, min(len(a), 3000), replace=False), rng.choice(b, 3500, replace=False)]
    elif N > 4500 and ds != "ex10": sel = rng.choice(N, 4500, replace=False)
    lo, hi = x.min(0), x.max(0); xn = (x[sel] - (lo + hi) / 2) / ((hi - lo).max() / 2); cn = np.clip(c[sel] / np.percentile(c, 99.5), 0, 1)
    out[ds] = dict(N=N, K=K, n=cnt[ds], names=[V[n] for n in s["names"]], states=[int(q) for q in s["states"]], P=[[round(float(q), 3) for q in (*p, e)] for p, e in zip(xn, cn)])
    print(ds, N, K, len(sel), np.round(np.ptp(xn, 0), 2))
# two increments of the contact analysis, mid-plane section
s = d.ds["ex2"][30]; x = s["coords"]; cut = np.flatnonzero(np.abs(x[:, 2]) < .012 * np.ptp(x[:, 2])); cut = rng.choice(cut, min(4000, len(cut)), replace=False)
ua, ub = [np.stack([col(s, c, q) for c in U3], 1) for q in (0, 1)]
lo, hi = x[cut].min(0), x[cut].max(0); L = (hi - lo).max() / 2; mid = (lo + hi) / 2; va, vb = col(s, "von_mises", 0)[cut], col(s, "von_mises", 1)[cut]; vm = np.percentile(vb, 99.5)
fd = s["vals"][cut][:, 0] == 1; j = int(np.flatnonzero(fd)[np.argmin(ub[cut][fd][:, 1])])
r = lambda u, v: [[round(float(q), 4) for q in ((x[cut][i, 0] + u[cut][i, 0] - mid[0]) / L, (x[cut][i, 1] + u[cut][i, 1] - mid[1]) / L, min(1, v[i] / vm))] for i in range(len(cut))]
out["pair"] = dict(a=r(ua, va), b=r(ub, vb), j=j, ua=float(ua[cut][j, 1] * 1e3), ub=float(ub[cut][j, 1] * 1e3))
print("pair", out["pair"]["ua"], out["pair"]["ub"], len(cut), "L", L)
open("data3.js", "w").write("window.G3=" + json.dumps(out, separators=(",", ":")) + ";"); print(os.path.getsize("data3.js"))
