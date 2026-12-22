"""Reconstructions on Ariadne's elasticity benchmark: truth, Ariadne (pretrained), and our runs if present.
Rows = methods; columns = (field, |error|) for three cases.

python make_olbc_fig.py <lang ko|en> [<run dir>=<label> ...]   ->  figs/olbc_recon_<lang>.png
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "ariadne_ref")
LANG = sys.argv[1] if len(sys.argv) > 1 else "ko"
RUNS = [a.split("=", 1) for a in sys.argv[2:]]
CASES = [("m1_test0", "recon_olbc_sqh_linear_item0.npz", 0, r"$u_x$"),
         ("m1_test0", "recon_olbc_sqh_linear_item0.npz", 2, r"$\sigma_{xx}$"),
         ("m3_test0", "recon_olbc_sqh_rubber_item0.npz", 4, r"$\sigma_{yy}$")]
T = dict(ko=dict(truth="정답", ari="Ariadne\n(사전학습)", err="|오차|", lin="선형 (steel)", rub="rubber"),
         en=dict(truth="truth", ari="Ariadne\n(pretrained)", err="|error|", lin="linear (steel)", rub="rubber"))[LANG]
if LANG == "ko":
    plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False


def triang(xy):
    t = mtri.Triangulation(xy[:, 0], xy[:, 1])
    p = xy[t.triangles]
    e = np.max(np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2), axis=1)
    t.set_mask(e > 4 * np.median(e))                   # drop triangles across the holes
    return t


rows = [("truth", T["truth"])] + [("ari", T["ari"])] + [(lab, lab.replace(", ", "\n")) for _, lab in RUNS]
fig, axs = plt.subplots(len(rows), 2 * len(CASES), figsize=(2.05 * 2 * len(CASES), 2.0 * len(rows) + 0.3), squeeze=False)
for c, (ours, afile, f, fname) in enumerate(CASES):
    a = np.load(os.path.join(REF, afile))
    xy, y = a["coords"], a["true"][f]
    tri = triang(xy)
    preds = {"ari": a["pred"][f]}
    for run, lab in RUNS:
        fn = os.path.join(run, f"recon_{ours}.npz")
        if os.path.exists(fn):
            b = np.load(fn)
            assert np.allclose(b["coords"], xy, atol=1e-6), "node order differs"
            preds[lab] = b["pred"][f]
    lo, hi = np.percentile(y, [0.5, 99.5])
    emax = max(np.percentile(np.abs(p - y), 99.5) for p in preds.values())
    case = (T["lin"] if ours.startswith("m1") else T["rub"])
    for r, (key, rlab) in enumerate(rows):
        av, ae = axs[r, 2 * c], axs[r, 2 * c + 1]
        for x in (av, ae):
            x.set_xticks([]); x.set_yticks([]); x.set_aspect("equal")
            for sp in x.spines.values():
                sp.set_visible(False)
        if r == 0:
            av.set_title(f"{fname}, {case}", fontsize=11)
            ae.set_title(T["err"], fontsize=11)
        if c == 0:
            av.set_ylabel(rlab, fontsize=11, rotation=0, ha="right", va="center", labelpad=8)
        if key == "truth":
            av.tripcolor(tri, y, cmap="RdBu_r", vmin=lo, vmax=hi, shading="gouraud")
            ae.axis("off")
            continue
        if key not in preds:
            av.axis("off"); ae.axis("off"); continue
        p = preds[key]
        e = 100 * np.abs(p - y).sum() / np.abs(y).sum()
        av.tripcolor(tri, p, cmap="RdBu_r", vmin=lo, vmax=hi, shading="gouraud")
        ae.tripcolor(tri, np.abs(p - y), cmap="magma_r", vmin=0, vmax=emax, shading="gouraud")
        ae.text(0.5, -0.06, f"rel-L1 {e:.2f} %", transform=ae.transAxes, ha="center", va="top", fontsize=10)
fig.tight_layout(w_pad=0.4, h_pad=1.0)
out = os.path.join(HERE, f"olbc_recon_{LANG}.png")
fig.savefig(out, dpi=150)
print("wrote", out)
