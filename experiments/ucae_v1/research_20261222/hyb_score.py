"""Score interpolation of decoded kept-node values against the direct decoder, on the npz of hyb_decode.py."""
import sys, re, json, numpy as np
src = open("mls_baseline.py").read()
ns = {}; exec(src[src.index("def poly"):src.index("data = olbc")], dict(np=np, cKDTree=__import__("scipy.spatial").spatial.cKDTree, Delaunay=__import__("scipy.spatial").spatial.Delaunay), ns) if False else None
import scipy.spatial as S
g = dict(np=np, cKDTree=S.cKDTree, Delaunay=S.Delaunay); exec(src[src.index("def poly"):src.index("data = olbc")], g); M = g["METHODS"]
for f in sys.argv[1:]:
    d = np.load(f); xy = d["coords"].astype(np.float64)
    names = ["nearest", "delaunay", "mls1_k8", "mls2_k12", "mls2_k16"]
    E = {}; den = []
    for i, j in enumerate(d["j"]):
        kept, held = d["kept"][i], d["held"][i]; y = d["y_held"][i].astype(np.float64); den.append(np.nansum(np.abs(y), 0))
        E.setdefault("decoder", []).append(np.nansum(np.abs(d["p_held"][i] - y), 0))
        for m in names:
            idx, W = M[m](xy[held], xy[kept])
            for tag, src_v in (("true", d["y_kept"][i].astype(np.float64)), ("decoded", d["p_kept"][i])):
                p = (src_v[idx] * W[..., None]).sum(1); E.setdefault(m + "/" + tag, []).append(np.nansum(np.abs(p - y), 0))
    den = np.array(den); print(f, "items", list(d["j"]))
    for k, e in E.items():
        e = np.array(e); r = 100 * e.sum(0) / den.sum(0); per = (100 * e / den).mean(1)
        print(f"  {k:18s} {np.round(r,3)} mean {r.mean():.3f} | per item {np.round(per,2)}")
