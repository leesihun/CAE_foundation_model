"""Image assets for the overview figure (paper Fig. 1, deck): real samples, node tokens, supernodes, latent, predictions.

python figs/make_fig_assets.py      (from experiments/ucae_v1; writes figs/assets/*.png and figs/assets/info.json)
"""
import json, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import data as D
from data import Data, collate, normalise
from model import UCAE, fps
from preprocess import VOCAB

OUT = os.path.join(HERE, "assets")
os.makedirs(OUT, exist_ok=True)
CM = "turbo"
VIEW = dict(ex10=(28, -125), ex5=(22, -60))


def load_model():
    sd = torch.load(os.path.join(HERE, "..", "runs", "universal", "model.pt"))
    n = sd["w_name.weight"].shape[0] - 1
    D.UNK = n
    m = UCAE(n).cuda().eval()
    m.load_state_dict(sd)
    return m


@torch.no_grad()
def run(model, s, seed=0):
    """Forward task on all nodes. Returns node tokens, supernode ids, latent, predictions for every output channel."""
    rng = np.random.default_rng(seed)
    N = len(s["coords"])
    it = Data.item(None, rng, s, forward=True, nodes_in=np.arange(N), nodes_q=np.arange(0), p_name=0.0)
    b = collate([it])
    h = model.encode(b)
    z = model.process(h, b)
    si = fps(b["x"].float(), b["node_valid"], model.n_super)[0].cpu().numpy()
    xh = normalise(s["coords"])[0]
    pred, rel = {}, {}
    for k in np.where(s["role"] == 1)[0]:
        b["qx"] = torch.from_numpy(xh.astype(np.float32))[None].cuda()
        b["qk"] = torch.full((1, N), int(k), device="cuda")
        v, ls = model.decode(z, b)
        yh = 10.0 ** float(ls[0, k]) * np.sinh(v[0].cpu().numpy().astype(np.float64))
        y = s["vals"][:, k]
        pred[int(k)] = yh
        rel[int(k)] = float(np.linalg.norm(yh - y) / np.linalg.norm(y))
    return dict(h=h[0].float().cpu().numpy(), si=si, z=z[0].float().cpu().numpy(), pred=pred, rel=rel, it=it)


def axes3d(coords, view, size=(3.2, 3.2)):
    fig = plt.figure(figsize=size, dpi=300)
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    ax.computed_zorder = False                 # draw in call order: points are depth-sorted by hand, overlays on top
    ax.set_axis_off()
    c = coords
    for i, f in enumerate([ax.set_xlim, ax.set_ylim, ax.set_zlim]):
        f(c[:, i].min(), c[:, i].max())
    ax.set_box_aspect(np.ptp(c, 0), zoom=1.35)
    ax.view_init(*view)
    return fig, ax


def depth_order(coords, view):
    el, az = np.radians(view[0]), np.radians(view[1])
    d = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    return np.argsort(coords @ d)


def scatter(name, coords, col, view, s=4.5, cmap=CM, vmin=None, vmax=None, extra=None, two_d=False):
    if two_d:
        fig = plt.figure(figsize=(3.2, 3.2 * np.ptp(coords[:, 1]) / np.ptp(coords[:, 0])), dpi=300)
        ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_aspect("equal")
        if np.ndim(col) == 1:
            import matplotlib.tri as mtri
            ax.tripcolor(mtri.Triangulation(coords[:, 0], coords[:, 1]), col, shading="gouraud", cmap=cmap, vmin=vmin, vmax=vmax)
        else:
            ax.scatter(coords[:, 0], coords[:, 1], c=col, s=s, linewidths=0)
        ax.set_xlim(coords[:, 0].min(), coords[:, 0].max()); ax.set_ylim(coords[:, 1].min(), coords[:, 1].max())
    else:
        fig, ax = axes3d(coords, view)
        o = depth_order(coords, view)
        cc = col[o] if np.ndim(col) and len(np.shape(col)) >= 1 and len(col) == len(coords) else col
        ax.scatter(coords[o, 0], coords[o, 1], coords[o, 2], c=cc, s=s, cmap=cmap if np.ndim(col) == 1 else None,
                   vmin=vmin, vmax=vmax, linewidths=0, depthshade=False)
    if extra:
        extra(ax)
    fn = os.path.join(OUT, name + ".png")
    fig.savefig(fn, transparent=True)
    plt.close(fig)
    trim(fn)


def trim(fn, pad=8):
    from PIL import Image
    im = Image.open(fn).convert("RGBA")
    bb = im.split()[3].point(lambda a: 255 if a > 10 else 0).getbbox()
    im = im.crop((max(bb[0] - pad, 0), max(bb[1] - pad, 0), min(bb[2] + pad, im.width), min(bb[3] + pad, im.height)))
    im.save(fn)


def pca_rgb(h):
    a = h - h.mean(0)
    u, sv, vt = np.linalg.svd(a, full_matrices=False)
    p = a @ vt[:3].T
    lo, hi = np.percentile(p, 2, 0), np.percentile(p, 98, 0)
    return np.clip((p - lo) / (hi - lo), 0, 1) * 0.85 + 0.1


def main():
    model = load_model()
    data = Data(["ex10", "ex5", "ex1"], "test")
    info = {}

    # ---------------- running example: ex10 (bracket, fixed + F_z -> u, von_mises)
    smp = data.ds["ex10"]
    vm_k = [k for k in range(len(smp[0]["names"])) if VOCAB[smp[0]["names"][k]] == "von_mises"][0]
    scores = []
    for j in range(len(smp)):
        r = run(model, smp[j])
        scores.append(r["rel"][vm_k])
    j = int(np.argsort(scores)[len(scores) // 3])          # a typical, slightly better-than-median sample
    s = smp[j]
    r = run(model, s)
    c, view = s["coords"], VIEW["ex10"]
    names = [VOCAB[n] for n in s["names"]]
    K = {n: k for k, n in enumerate(names)}
    fixed = s["vals"][:, K["fixed"]] > 0.5
    fz = np.nan_to_num(s["vals"][:, K["F_z"]])
    load = np.abs(fz) > 0

    col = np.tile(np.array([[0.80, 0.82, 0.85]]), (len(c), 1))
    col[fixed] = [0.14, 0.34, 0.56]
    col[load] = [0.75, 0.34, 0.06]
    scatter("ex10_input", c, col, view, s=5.5)
    vm = s["vals"][:, vm_k]
    vmax = np.percentile(vm, 99.5)
    scatter("ex10_vm_true", c, vm, view, vmin=0, vmax=vmax)
    scatter("ex10_vm_pred", c, r["pred"][vm_k], view, vmin=0, vmax=vmax)
    uz_k = K["u_z"]
    uz = s["vals"][:, uz_k]
    lim = np.abs(uz).max()
    scatter("ex10_uz_true", c, uz, view, vmin=-lim, vmax=lim)
    scatter("ex10_uz_pred", c, r["pred"][uz_k], view, vmin=-lim, vmax=lim)
    scatter("ex10_tokens", c, pca_rgb(r["h"]), view, s=5.5)
    sup = np.zeros(len(c), bool); sup[r["si"]] = True

    def big(ax):
        p = c[r["si"]]
        ax.scatter(p[:, 0], p[:, 1], p[:, 2], s=24, color=(0.75, 0.34, 0.06), linewidths=0.3, edgecolors="white", depthshade=False)
    scatter("ex10_super", c, np.tile(np.array([[0.86, 0.88, 0.9]]), (len(c), 1)), view, s=3.5, extra=big)

    # latent Z (128 x 128) as a heatmap
    zz = r["z"]
    fig = plt.figure(figsize=(2.0, 2.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    lim = np.percentile(np.abs(zz), 98)
    ax.imshow(zz[:48, :48], cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    fig.savefig(os.path.join(OUT, "latent.png")); plt.close(fig)

    # five rows of the channel table for the figure: a fixed node, a loaded node, two free nodes
    rows = [int(np.where(fixed)[0][0]), int(np.where(load)[0][0])]
    free = np.where(~fixed & ~load)[0]
    rows += [int(free[np.argmax(vm[free])]), int(free[len(free) // 2])]
    tab = []
    for i in rows:
        tab.append(dict(node=i + 1, vals=[None if not np.isfinite(s["vals"][i, k]) else float(s["vals"][i, k]) for k in range(len(names))]))
    info["ex10"] = dict(sample=j, N=len(c), names=names, states=[int(t) for t in s["states"]], role=[int(t) for t in s["role"]],
                        rows=tab, rel={names[k]: v for k, v in r["rel"].items()}, vm_max=float(vmax), uz_lim=float(lim),
                        n_fixed=int(fixed.sum()), n_load=int(load.sum()), present=np.isfinite(s["vals"]).mean(0).tolist())

    # ---------------- other datasets for panel (b)
    for name, two_d in [("ex5", False), ("ex1", True)]:
        smp = data.ds[name]
        nrm = []
        for t in smp:
            kk = [k for k in range(len(t["names"])) if VOCAB[t["names"][k]] == "von_mises" and t["role"][k] == 1][0]
            nrm.append(np.linalg.norm(np.nan_to_num(t["vals"][:, kk])))
        s = smp[int(np.argsort(nrm)[int(len(nrm) * 0.75)])]
        r = run(model, s)
        names = [VOCAB[n] for n in s["names"]]
        k = [k for k in range(len(names)) if names[k] == "von_mises" and s["role"][k] == 1][0]
        y = s["vals"][:, k]
        vmax = np.percentile(y[np.isfinite(y)], 99.5)
        cc = s["coords"]
        view = VIEW.get(name, (30, -60))
        scatter(f"{name}_vm_true", cc, y, view, vmin=0, vmax=vmax, two_d=two_d, s=1.5 if two_d else 6)
        scatter(f"{name}_vm_pred", cc, r["pred"][k], view, vmin=0, vmax=vmax, two_d=two_d, s=1.5 if two_d else 6)
        geo = np.tile(np.array([[0.80, 0.82, 0.85]]), (len(cc), 1))
        if "fixed" in names:
            geo[np.nan_to_num(s["vals"][:, names.index("fixed")]) > 0.5] = [0.14, 0.34, 0.56]
        if name == "ex5":
            ub = np.isfinite(s["vals"][:, names.index("ubar_x")])
            geo[ub] = [0.75, 0.34, 0.06]
        if name == "ex1":
            from matplotlib.colors import ListedColormap
            pid = s["vals"][:, names.index("part_id")]
            scatter(f"{name}_input", cc, (pid > pid.min()).astype(float), view, two_d=True, vmin=0, vmax=1,
                    cmap=ListedColormap([(0.0, 0.46, 0.42), (0.80, 0.82, 0.85)]))
        else:
            scatter(f"{name}_input", cc, geo, view, two_d=two_d, s=1.5 if two_d else 6)
        info[name] = dict(N=len(cc), names=names, states=[int(t) for t in s["states"]], role=[int(t) for t in s["role"]],
                          rel={names[kk] + ("(next)" if s["states"][kk] == 1 else ""): v for kk, v in r["rel"].items()},
                          present=np.isfinite(s["vals"]).mean(0).tolist())
    with open(os.path.join(OUT, "info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(json.dumps(info, indent=1)[:3000])


if __name__ == "__main__":
    main()
