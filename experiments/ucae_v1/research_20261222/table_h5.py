"""Table of asinh_h5.py results: python table_h5.py <folder with ex*.json> <v3 eval json>. Error at withheld nodes from true kept values, median and mean over channels."""
import json, os, sys
import numpy as np
d, v3 = sys.argv[1], json.load(open(sys.argv[2]))
M = ["nearest", "raw1_k16", "as3_1_k16", "raw2_k24", "as1_2_k24", "as3_2_k24", "loosel_raw", "loosel_as3", "loosel_all"]
R, L = [], []                                     # one row per channel: [v3 decoder, methods...]
for e in ("ex1", "ex2", "ex5", "ex6", "ex8", "ex9", "ex10"):
    p = os.path.join(d, e + ".json")
    if not os.path.exists(p):
        print(e, "missing"); continue
    r = json.load(open(p))
    ch = [c for c in r if not c.startswith("ubar") and isinstance(r[c], dict) and "nearest" in r[c]]
    a = np.array([[100 * v3[e].get(c, {}).get("rel_l2", np.nan)] + [100 * r[c][m][0] for m in M] for c in ch])
    l = np.array([[100 * r[c][m][1] for m in M] for c in ch])
    R.append(a); L.append(l)
    print(f"{e:5s} {len(ch):2d} ch  rel-L2 median: v3 {np.nanmedian(a[:, 0]):6.2f} " + " ".join(f"{m} {v:6.2f}" for m, v in zip(M, np.median(a[:, 1:], 0))))
R, L = np.concatenate(R), np.concatenate(L)
print("\nall", len(R), "channels")
print(f"{'method':12s} rel-L2 median  mean  | rel-L1 median  mean | better than v3 decoder")
for i, m in enumerate(["v3 decoder"] + M):
    x = R[:, i]
    print(f"{m:12s} {np.nanmedian(x):8.2f} {np.nanmean(x):8.2f}  | " + (f"{np.median(L[:, i-1]):8.2f} {L[:, i-1].mean():8.2f} | {int((x < R[:, 0]).sum())} of {len(x)}" if i else ""))
b = R[:, 1 + M.index("raw2_k24")]
for m in ("as3_2_k24", "loosel_all", "loosel_raw"):
    x = R[:, 1 + M.index(m)]; print(m, "vs raw2_k24: lower in", int((x < b * .99).sum()), "higher in", int((x > b * 1.01).sum()), "of", len(b))
