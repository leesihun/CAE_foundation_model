"""Assets for the encoder / decoder structure figures: one ex10 sample through the reconstruction model, step by step.

python figs/make_encdec_assets.py [runs/recon_h5_v2/model.pt]
A checkpoint with four states (prev, cur, next, none) is read with the h5 vocabulary and the ex10 validation file.
Writes figs/assets/ed_*.png and figs/assets/ed_info.json.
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
from model import UCAE, gamma3, fourier
from preprocess import VOCAB
from make_fig_assets import scatter, pca_rgb, trim, OUT, VIEW

CK = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "runs", "recon_h5_v2", "model.pt")


def heat(name, a, cmap="RdBu_r", lim=None, row_h=0.16, w=4.0):
    lim = lim or np.percentile(np.abs(a), 98)
    fig = plt.figure(figsize=(w, row_h * a.shape[0]), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.imshow(a, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto", interpolation="nearest")
    fig.savefig(os.path.join(OUT, name + ".png")); plt.close(fig)


@torch.no_grad()
def main():
    sd = torch.load(CK)
    n = sd["w_name.weight"].shape[0] - 1
    ns = sd["w_state.weight"].shape[0]
    D.UNK = n
    m = UCAE(n, use_proc="latents" in sd, n_states=ns).cuda().eval()
    m.load_state_dict(sd)
    j = json.load(open(os.path.join(OUT, "info.json")))["ex10"]["sample"]
    if ns == 4:                                              # model trained on the h5 files (h5data vocabulary)
        import h5data
        voc = h5data.VOCAB
        data = h5data.H5Data(["ex10"], "infer")
    else:
        voc = VOCAB
        data = Data(["ex10"], "test")
    s = data.ds["ex10"][j]
    N, K = s["vals"].shape
    names = [voc[t] for t in s["names"]]
    rng = np.random.default_rng(0)
    it = data.item(rng, s, recon=True, nodes_in=np.arange(N), nq=0, p_name=0.0)
    b = collate([it])
    # traced node: the first loaded node (all six channels present); table rows: a free node, the traced node,
    # a fixed node and another free node
    fz_k, fx_k = names.index("F_z"), names.index("fixed")
    load = np.isfinite(s["vals"][:, fz_k])
    fixed = s["vals"][:, fx_k] > 0.5
    i = int(np.where(load)[0][0])
    free = np.where(~load & ~fixed)[0]
    r0 = int(free[free < i][-1]) if (free < i).any() else int(free[0])
    rows = [r0, i, int(np.where(fixed)[0][0]), int(free[len(free) // 2])]
    col = np.tile(np.array([[0.80, 0.82, 0.85]]), (N, 1))
    col[fixed] = [0.14, 0.34, 0.56]
    col[load] = [0.75, 0.34, 0.06]
    scatter("ed_input", s["coords"], col, VIEW["ex10"], s=5.5)
    # ---------------- encoder, step by step (same code path as UCAE.encode)
    y, bm, logs, zeta = b["vals"], b["bmask"], b["log_s"], b["zeta"]
    sK = 10.0 ** logs[:, None, :]
    v = torch.asinh(torch.where(bm, y, torch.zeros_like(y)) / sK)
    feat = torch.cat([m.phi(v), (logs / 10)[:, None, :, None].expand(1, N, K, 1), zeta[:, None, :, None].expand(1, N, K, 1)], -1)
    t1 = m.mlp_v(feat)                                        # (1, N, K, d)
    e = m.identity(b["names"], b["states"], b["tags"], b["enc_tag"])
    t2 = t1 + e[:, None]
    tok = torch.cat([m.e_empty.expand(1, N, 1, m.d), t2], 2)[0]          # (N, K+1, d)
    msk = torch.cat([torch.ones(1, N, 1, dtype=torch.bool, device="cuda"), bm], 2)[0]
    t3 = m.sab(tok, mask=msk)
    q = m.pool_q[None].expand(N, 2, m.d)
    pooled = m.pool(q, m.pool_n(t3), msk)                    # (N, 2, d)
    # pooling attention weights (mean over heads) for node i
    pn = m.pool_n(t3[i:i + 1])
    hq, kk = m.pool.q(q[i:i + 1]), m.pool.kv(pn)[..., :m.d]
    H_ = m.pool.h
    sc = (hq.view(1, 2, H_, -1).transpose(1, 2) @ kk.view(1, K + 1, H_, -1).permute(0, 2, 3, 1)) / np.sqrt(m.d // H_)
    sc = sc.masked_fill(~msk[i][None, None, None, :], -1e9)
    w_pool = sc.softmax(-1).mean(1)[0].cpu().numpy()           # (2, K+1)
    a = m.w_o(pooled.reshape(N, 2 * m.d))
    pos = torch.cat([gamma3(b["x"]), fourier(b["logL"] / 3)[:, None, :].expand(1, N, 17)], -1)
    h = a[None] + m.mlp_p(pos) + m.e_static                  # (1, N, d)
    h_ref = m.encode(b)
    assert torch.allclose(h, h_ref, atol=1e-4), "step-by-step encoder differs from UCAE.encode"
    lim = 3.0
    heat("ed_t1", t1[0, i].cpu().numpy(), lim=lim)
    heat("ed_t2", t2[0, i].cpu().numpy(), lim=lim)
    heat("ed_t3", t3[i].cpu().numpy(), lim=lim)
    heat("ed_pool", pooled[i].cpu().numpy(), lim=lim)
    heat("ed_h", h[0, i:i + 1].cpu().numpy(), lim=lim)
    heat("ed_e", e[0].cpu().numpy(), lim=lim)
    heat("ed_H", h[0, :40].cpu().numpy(), lim=lim, row_h=0.05)
    c, view = s["coords"], VIEW["ex10"]
    scatter("ed_tokens", c, pca_rgb(h[0].cpu().numpy()), view, s=4)

    # ---------------- decoder
    mem, mmask = m.memory(h, b)
    xh = it["x"]
    rec, rel, rel_in, dls = {}, {}, {}, {}
    for k in range(K):
        r = np.where(it["bmask"][:, k])[0]
        b["qx"] = torch.from_numpy(xh[r])[None].cuda()
        b["qk"] = torch.full((1, len(r)), k, device="cuda")
        vv, ls = m.decode(mem, b, mmask)
        yh = 10.0 ** float(ls[0, k]) * np.sinh(vv[0].cpu().numpy().astype(np.float64))
        yy = s["vals"][r, k]
        full = np.full(N, np.nan); full[r] = yh
        rec[k] = full
        rel[names[k]] = float(np.linalg.norm(yh - yy) / (np.linalg.norm(yy) + 1e-30))
        yi = 10.0 ** float(it["log_s"][k]) * np.sinh(vv[0].cpu().numpy().astype(np.float64))   # with the input scale s_k
        rel_in[names[k]] = float(np.linalg.norm(yi - yy) / (np.linalg.norm(yy) + 1e-30))
        dls[names[k]] = float(abs(float(ls[0, k]) - float(it["log_s"][k])))
    vk = names.index("von_mises")
    vm = s["vals"][:, vk]
    vmax = float(np.percentile(vm, 99.5))
    scatter("ed_vm_in", c, vm, view, vmin=0, vmax=vmax, s=4)
    scatter("ed_vm_rec", c, rec[vk], view, vmin=0, vmax=vmax, s=4)
    uk = names.index("u_z")
    lim_u = float(np.abs(s["vals"][:, uk]).max())
    scatter("ed_uz_in", c, s["vals"][:, uk], view, vmin=-lim_u, vmax=lim_u, s=4)
    scatter("ed_uz_rec", c, rec[uk], view, vmin=-lim_u, vmax=lim_u, s=4)

    # attention map of one query (first decoder block, mean over heads): where does the query look?
    qi = int(np.argmax(vm))
    info = dict(sample=j, N=N, K=K, names=names, node=i + 1, rows=[r + 1 for r in rows],
                table=[[None if not np.isfinite(t) else float(t) for t in s["vals"][r]] for r in rows],
                n_fixed=int(fixed.sum()), n_load=int(load.sum()),
                y=[float(t) for t in s["vals"][i]], s=[float(t) for t in (10.0 ** it["log_s"])], zeta=[float(t) for t in it["zeta"]],
                v=[float(t) for t in v[0, i].cpu().numpy()], w_pool=w_pool.round(3).tolist(), rel=rel, rel_in=rel_in,
                dlog_s=dls, n_present=[int(t) for t in it["bmask"].sum(0)], checkpoint=os.path.basename(os.path.dirname(os.path.abspath(CK))),
                query_node=qi + 1, vm_max=vmax)
    if not m.use_proc:                                        # decoder reads the node tokens: show where one query looks
        b["qx"] = torch.from_numpy(xh[qi:qi + 1])[None].cuda()
        b["qk"] = torch.full((1, 1), vk, device="cuda")
        eq = m.identity(b["qnames"], b["states"], b["tags"], b["enc_tag"])[:, vk:vk + 1]
        qq = m.mlp_q(torch.cat([gamma3(b["qx"]), eq], -1))
        blk = m.dec[0]
        Hh = blk.att.h
        qv = blk.att.q(blk.n1(qq)).view(1, 1, Hh, -1).transpose(1, 2)
        kv = blk.att.kv(blk.n3(mem)).view(1, mem.shape[1], 2, Hh, -1)[:, :, 0].transpose(1, 2)
        att = ((qv @ kv.transpose(-1, -2)) / np.sqrt(m.d // Hh)).softmax(-1).mean(1)[0, 0].cpu().numpy()
        att_n = np.log10(att / att.max() + 1e-6)

        def mark(ax):
            o = np.argsort(att)[-300:]                         # strongest 300 nodes on top, larger, ascending weight
            ax.scatter(c[o, 0], c[o, 1], c[o, 2], c=att_n[o], cmap=cm_att, vmin=-3.5, vmax=0, s=26,
                       linewidths=0.3, edgecolors="white", depthshade=False)
            p = c[qi]
            ax.scatter([p[0]], [p[1]], [p[2]], s=420, marker="o", facecolors="none", edgecolors=(0.14, 0.34, 0.56), linewidths=2.0, depthshade=False)
        from matplotlib.colors import LinearSegmentedColormap
        cm_att = LinearSegmentedColormap.from_list("att", [(0.86, 0.88, 0.90), (0.98, 0.75, 0.45), (0.75, 0.34, 0.06), (0.45, 0.05, 0.02)])
        scatter("ed_att", c, att_n, view, vmin=-3.5, vmax=0, s=5, cmap=cm_att, extra=mark)
        top = np.argsort(att)[::-1]
        info.update(att_top10_share=float(att[top[:10]].sum()), att_top100_share=float(att[top[:100]].sum()),
                    att_dist_top10=float(np.linalg.norm(c[top[:10]] - c[qi], axis=1).mean() / np.ptp(c, 0).max()))
    json.dump(info, open(os.path.join(OUT, "ed_info.json"), "w"), indent=1)
    write_tex(info)
    print(json.dumps(info, indent=1))


def sci(x, d=2):
    """3.87e-4 -> 3.87\times10^{-4} for TeX; plain for 0.01 <= |x| < 1e4."""
    if x == 0:
        return "0"
    if 1e-2 <= abs(x) < 1e4:
        return f"{x:.{d + 1}g}"
    m_, e_ = f"{x:.{d}e}".split("e")
    return rf"{m_}{{\times}}10^{{{int(e_)}}}"


def cell(x):
    """Short number for the channel table of the figures: 0, 1, 383, 9.3e-5, 1.3e8; '-' for a missing value."""
    if x is None:
        return "-"
    if x == 0:
        return "0"
    if 1 <= abs(x) < 1e4:
        return f"{x:.3g}"
    m_, e_ = f"{x:.1e}".split("e")
    return f"{m_}e{int(e_)}"


def write_tex(info):
    """Numbers for figs/encdec.tex (\EDy<k>, \EDs<k>, \EDv<k>, \EDrel<k>, k = 1..K, plus a few scalars)."""
    L = []
    al = "ABCDEFGHIJ"
    for k in range(info["K"]):
        L.append(rf"\def\EDy{al[k]}{{{sci(info['y'][k])}}}")
        L.append(rf"\def\EDs{al[k]}{{{sci(info['s'][k])}}}")
        L.append(rf"\def\EDv{al[k]}{{{info['v'][k]:.2f}}}")
        L.append(rf"\def\EDrel{al[k]}{{{info['rel'][info['names'][k]]:.3f}}}")
        L.append(rf"\def\EDrin{al[k]}{{{info['rel_in'][info['names'][k]]:.3f}}}")
    wp = np.array(info["w_pool"])
    for qn in range(2):
        for k in range(wp.shape[1]):
            L.append(rf"\def\EDw{al[qn]}{al[k]}{{{wp[qn, k]:.2f}}}")
    L.append(r"\def\EDrows{" + ",".join("/".join([str(n)] + [cell(t) for t in row]) for n, row in zip(info["rows"], info["table"])) + "}")
    L.append(rf"\def\EDnload{{{info['n_load']}}}")
    L.append(rf"\def\EDnfixed{{{info['n_fixed']}}}")
    L.append(rf"\def\EDN{{{info['N']}}}")
    L.append(rf"\def\EDnode{{{info['node']}}}")
    L.append(rf"\def\EDqnode{{{info['query_node']}}}")
    L.append(rf"\def\EDtopten{{{100 * info.get('att_top10_share', 0):.0f}}}")
    L.append(rf"\def\EDtophund{{{100 * info.get('att_top100_share', 0):.0f}}}")
    with open(os.path.join(OUT, "ed_vals.tex"), "w") as fh:
        fh.write("\n".join(L) + "\n")

if __name__ == "__main__":
    main()
