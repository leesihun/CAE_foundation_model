"""One sample of Ariadne's elasticity benchmark (steel, test 0): the five fields. -> figs/olbc_sample.png"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

HERE = os.path.dirname(os.path.abspath(__file__))
a = np.load(os.path.join(HERE, "..", "ariadne_ref", "recon_olbc_sqh_linear_item0.npz"))
xy, Y = a["coords"], a["true"]
t = mtri.Triangulation(xy[:, 0], xy[:, 1])
p = xy[t.triangles]
e = np.max(np.linalg.norm(p - np.roll(p, 1, axis=1), axis=2), axis=1)
t.set_mask(e > 4 * np.median(e))
names = [r"$u_x$", r"$u_y$", r"$\sigma_{xx}$", r"$\sigma_{xy}$", r"$\sigma_{yy}$"]
fig, axs = plt.subplots(1, 5, figsize=(13, 2.9))
for k, ax in enumerate(axs):
    lo, hi = np.percentile(Y[k], [0.5, 99.5])
    ax.tripcolor(t, Y[k], cmap="RdBu_r", vmin=lo, vmax=hi, shading="gouraud")
    ax.set_title(names[k], fontsize=14)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "olbc_sample.png"), dpi=150)
print("ok")
