"""Extra image assets for the deck and the paper (language-neutral):
  gal_<ds>.png       one sample of each structural dataset (h5 _infer files)
  tf_asinh.png       y/s vs asinh(y/s), and the distribution of one channel before / after
  tf_periodic.png    trained periodic features phi(v)
  tf_gamma_<j>.png   Fourier position features gamma(x) on the ex10 bracket
  att_channels.png   channel self-attention weights of node 3 (4 heads)
  deck_info.json     dataset table, parameter counts per module

python figs/make_deck_assets.py [model.pt]
"""
import json, os, sys
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import data as D
from data import Data, collate
from model import UCAE, gamma3
from preprocess import VOCAB
from make_fig_assets import scatter, trim, OUT, VIEW
import h5data

CK = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else os.path.join(HERE, "..", "runs", "recon_h5_v2", "model.pt")
INK, MUTED, LINE = "#1E2A36", "#56656F", "#C9D3DC"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})


def scatter2d(name, xy, col, cmap="turbo", vmin=None, vmax=None, s=2.0, w=3.2):
    fig = plt.figure(figsize=(w, w * np.ptp(xy[:, 1]) / np.ptp(xy[:, 0])), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_aspect("equal")
    ax.scatter(xy[:, 0], xy[:, 1], c=col, s=s, cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0)
    fn = os.path.join(OUT, name + ".png")
    fig.savefig(fn, transparent=True); plt.close(fig); trim(fn)


def col_of(s, name, state=1):
    names = [h5data.VOCAB[n] for n in s["names"]]
    for k, (n, c) in enumerate(zip(names, s["states"])):
        if n == name and c == state:
            return s["vals"][:, k]
    raise KeyError(name)


def gallery():
    d = h5data.H5Data(h5data.ALL, "infer")
    info = {}
    pick = dict(ex1=0, ex2=48 + 1, ex5=7 * 399 + 250, ex6=3 * 399 + 220, ex8=17, ex9=5 * 19 + 15, ex10=127)
    for ds, items in d.ds.items():
        j = min(pick[ds], len(items) - 1)
        s = items[j]
        x = s["coords"].astype(np.float64)
        names = [h5data.VOCAB[n] + h5data.STATE_TXT[int(c)] for n, c in zip(s["names"], s["states"])]
        if ds in ("ex6",):                                      # cloth: draw the deformed shape
            u = np.stack([col_of(s, c) for c in ["u_x", "u_y", "u_z"]], 1)
            x = x + u
            col = np.linalg.norm(u - np.stack([col_of(s, c, 0) for c in ["u_x", "u_y", "u_z"]], 1), axis=1)
            lab = "|u(next) - u(cur)|"
        elif ds == "ex9":
            col = np.hypot(col_of(s, "u_x"), col_of(s, "u_y")); lab = "|u|"
        else:
            col = col_of(s, "von_mises"); lab = "von Mises"
        vmax = np.percentile(col, 99.5)
        if ds == "ex2":                                         # 3D block: deformed mid-plane section z ~ 0
            sl = np.abs(x[:, 2]) < 0.012 * np.ptp(x[:, 2])
            x = x + np.stack([col_of(s, c) for c in ["u_x", "u_y", "u_z"]], 1)
            scatter2d("gal_" + ds, x[sl][:, :2], col[sl], vmin=0, vmax=np.percentile(col[sl], 99.5), s=1.6)
        elif np.ptp(x[:, 2]) < 1e-9 * np.ptp(x):
            scatter2d("gal_" + ds, x[:, :2], col, vmin=0, vmax=vmax, s=0.6 if len(x) > 20000 else 3.0)
        else:
            sel = np.random.default_rng(0).choice(len(x), min(len(x), 60000), replace=False)
            view = dict(ex10=VIEW["ex10"], ex5=VIEW["ex5"], ex2=(18, -55), ex6=(25, -70)).get(ds, (25, -60))
            scatter("gal_" + ds, x[sel], col[sel], view, vmin=0, vmax=vmax, s=0.8 if ds == "ex2" else 4.5)
        info[ds] = dict(N=int(len(x)), K=int(len(names)), channels=names, shown=lab,
                        n_main=None, n_infer=len(items))
    return info


@torch.no_grad()
def model_assets():
    sd = torch.load(CK)
    n = sd["w_name.weight"].shape[0] - 1
    ns = sd["w_state.weight"].shape[0]
    D.UNK = n
    m = UCAE(n, use_proc="latents" in sd, n_states=ns).cuda().eval()
    m.load_state_dict(sd)
    out = {}
    # ---- parameters per module
    groups = [("value tokenizer: phi", ["phi."]), ("value tokenizer: MLP_v", ["mlp_v."]),
              ("identity: W_name, W_state, W_t", ["w_name.", "w_state.", "w_tag."]),
              ("channel self-attention (1 block)", ["sab.", "e_empty"]), ("pooling (2 queries) + W_o", ["pool_q", "pool.", "pool_n.", "w_o."]),
              ("position: MLP_p, e_static", ["mlp_p.", "e_static"]), ("decoder: MLP_q", ["mlp_q."]),
              ("decoder: cross-attention (2 blocks)", ["dec."]), ("decoder: MLP_o", ["mlp_o."]), ("decoder: scale head MLP_s", ["mlp_s."])]
    pc = {}
    for g, pre in groups:
        pc[g] = int(sum(p.numel() for k, p in m.named_parameters() if any(k.startswith(x) for x in pre)))
    out["params"] = pc
    out["params_total"] = int(sum(p.numel() for p in m.parameters()))
    assert sum(pc.values()) == out["params_total"], (sum(pc.values()), out["params_total"])

    # ---- trained periodic frequencies
    c = m.phi.c.detach().cpu().numpy()
    out["phi_c"] = c.tolist()
    v = np.linspace(-3, 3, 600)
    fig, ax = plt.subplots(figsize=(3.6, 2.3), dpi=300)
    order = np.argsort(c)
    for r, jj in enumerate(order[[0, 3, 5, 7]]):
        ax.plot(v, np.sin(2 * np.pi * c[jj] * v) * 0.42 + r, lw=1.0, color=plt.cm.viridis(0.15 + 0.22 * r))
        ax.text(3.08, r, f"c={c[jj]:.2f}", va="center", fontsize=7, color=MUTED)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlabel("v = asinh(y/s)")
    fig.tight_layout(); fn = os.path.join(OUT, "tf_periodic.png"); fig.savefig(fn, transparent=True); plt.close(fig)

    # ---- ex10 sample (same as the encoder figure)
    j = json.load(open(os.path.join(OUT, "info.json")))["ex10"]["sample"]
    if ns == 4:                                              # model trained on the h5 files
        voc = h5data.VOCAB
        data = h5data.H5Data(["ex10"], "infer")
    else:
        voc = VOCAB
        data = Data(["ex10"], "test")
    s = data.ds["ex10"][j]
    N, K = s["vals"].shape
    rng = np.random.default_rng(0)
    it = data.item(rng, s, recon=True, nodes_in=np.arange(N), nq=0, p_name=0.0)
    b = collate([it])

    # asinh: curve + distribution of von Mises before / after
    vk = [voc[t] for t in s["names"]].index("von_mises")
    y = s["vals"][:, vk]; sk = 10.0 ** it["log_s"][vk]
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.2), dpi=300, gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    t = np.linspace(-12, 12, 400)
    axs[0].plot(t, t, color=LINE, lw=1.2, label="y/s")
    axs[0].plot(t, np.arcsinh(t), color="#C0560F", lw=1.6, label="asinh(y/s)")
    axs[0].set_ylim(-5, 5); axs[0].set_xlabel("y / s"); axs[0].legend(frameon=False, fontsize=7, loc="upper left")
    axs[0].axhline(0, color=LINE, lw=0.5); axs[0].axvline(0, color=LINE, lw=0.5)
    axs[1].hist(y / sk, bins=60, color="#24578F"); axs[1].set_xlabel("y / s  (von Mises, ex10)"); axs[1].set_yticks([])
    axs[2].hist(np.arcsinh(y / sk), bins=60, color="#00756B"); axs[2].set_xlabel("v = asinh(y / s)"); axs[2].set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "tf_asinh.png"), transparent=True); plt.close(fig)
    out["asinh_example"] = dict(max_over_s=float(np.max(y / sk)), max_v=float(np.arcsinh(np.max(y / sk))))

    # Fourier position features on the bracket
    xh = it["x"]
    for jf in [0, 2, 3]:
        scatter(f"tf_gamma_{jf}", s["coords"], np.sin(2 ** jf * np.pi * xh[:, 0]), VIEW["ex10"], vmin=-1, vmax=1, s=3.5, cmap="RdBu_r")

    # channel self-attention weights of node 3
    i = json.load(open(os.path.join(OUT, "ed_info.json")))["node"] - 1          # the node traced in the encoder figure
    y_, bm, logs, zeta = b["vals"], b["bmask"], b["log_s"], b["zeta"]
    v_ = torch.asinh(torch.where(bm, y_, torch.zeros_like(y_)) / 10.0 ** logs[:, None, :])
    feat = torch.cat([m.phi(v_), (logs / 10)[:, None, :, None].expand(1, N, K, 1), zeta[:, None, :, None].expand(1, N, K, 1)], -1)
    e = m.identity(b["names"], b["states"], b["tags"], b["enc_tag"])
    tok = torch.cat([m.e_empty.expand(1, N, 1, m.d), m.mlp_v(feat) + e[:, None]], 2)[0, i:i + 1]   # (1, K+1, d)
    msk = torch.cat([torch.ones(1, 1, dtype=torch.bool, device="cuda"), bm[0, i:i + 1]], 1)
    xn = m.sab.n1(tok)
    Hh, dh = m.sab.att.h, m.d // m.sab.att.h
    q = m.sab.att.q(xn).view(1, K + 1, Hh, dh).transpose(1, 2)
    k = m.sab.att.kv(xn).view(1, K + 1, 2, Hh, dh)[:, :, 0].transpose(1, 2)
    sc = (q @ k.transpose(-1, -2)) / np.sqrt(dh)
    sc = sc.masked_fill(~msk[:, None, None, :], -1e9)
    w = sc.softmax(-1)[0].cpu().numpy()                                            # (heads, K+1, K+1)
    labs = ["empty", "fixed", "$F_z$", "$u_x$", "$u_y$", "$u_z$", r"$\sigma_{vm}$"]
    fig, axs = plt.subplots(1, Hh, figsize=(7.6, 2.2), dpi=300)
    for h in range(Hh):
        axs[h].imshow(w[h], cmap="Oranges", vmin=0, vmax=1)
        axs[h].set_title(f"head {h + 1}", fontsize=8, color=INK)
        axs[h].set_xticks(range(K + 1)); axs[h].set_xticklabels(labs, rotation=90, fontsize=6)
        axs[h].set_yticks(range(K + 1)); axs[h].set_yticklabels(labs if h == 0 else [], fontsize=6)
        for sp in axs[h].spines.values(): sp.set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "att_channels.png"), transparent=True); plt.close(fig)
    out["att_channels"] = w.round(3).tolist()
    out["att_node"] = i + 1
    return out


if __name__ == "__main__":
    info = dict(model=model_assets())
    if "--no_gallery" in sys.argv:                           # keep the dataset pictures and table of the last run
        info["datasets"] = json.load(open(os.path.join(OUT, "deck_info.json")))["datasets"]
    else:
        info["datasets"] = gallery()
    json.dump(info, open(os.path.join(OUT, "deck_info.json"), "w"), indent=1)
    print(json.dumps(info["model"]["params"], indent=1), info["model"]["params_total"])
    print({k: (v["N"], v["K"]) for k, v in info["datasets"].items()})
