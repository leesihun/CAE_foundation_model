"""Numbers and pictures of the interpolating decoder for the figure of the paper: the bracket sample of the other figures, half of its
nodes hidden, the von Mises stress asked at a typical highly stressed hidden node: among the hidden nodes with y >= 2 s_k the one with
the median relative error of the new decoder. The node of largest stress (forced to be hidden) is recorded as the hard case.

  python trace_fig.py --run ../runs/recon_h5_v3 --head r_local/h5_all --name mix_k24_dir --h5 <folder of the .h5 files> --out ../figs/assets
Writes ip_*.png, ip_vals.tex and ip_info.json. Uses the evaluation settings of train_head.py (seeds, scale of the encoded half)."""
import argparse, json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data as D
import h5data
from data import collate
from head import knn_ch
from train_head import load_base, parse_head, run_head

VIEW, CM = (28, -125), "turbo"


def cam(view):
    el, az = np.radians(view[0]), np.radians(view[1])
    f = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])          # towards the camera
    r = np.array([-np.sin(az), np.cos(az), 0.0]); u = np.cross(f, r)
    return r, u, f


def draw(path, c, col, s, vmin=None, vmax=None, cmap=CM, grey=None, ring=None, dot=None):
    r, u, f = cam(VIEW); fig = plt.figure(figsize=(3.2, 2.5), dpi=300); ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off(); ax.set_aspect("equal")
    if grey is not None:
        ax.scatter(grey @ r, grey @ u, s=s * 0.5, c="#C9D3DC", linewidths=0)
    o = np.argsort(c @ f)
    ax.scatter((c @ r)[o], (c @ u)[o], s=s, c=col[o], cmap=cmap, vmin=vmin, vmax=vmax, linewidths=0)
    if ring is not None:
        ax.scatter([ring @ r], [ring @ u], s=170, facecolors="none", edgecolors="#24578F", linewidths=1.8)
    fig.savefig(path, transparent=True, bbox_inches="tight", pad_inches=0.02); plt.close(fig)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--head", required=True); ap.add_argument("--name", default="mix_k24_dir")
    ap.add_argument("--h5", required=True); ap.add_argument("--out", required=True); ap.add_argument("--mem_frac", type=float, default=0.3)
    a = ap.parse_args(); dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    m, _ = load_base(a.run, dev)
    d_ = json.load(open(os.path.join(a.head, "args.json")))["d"]
    hd = parse_head(a.name, d_, m.d).to(dev).eval(); hd.load_state_dict(torch.load(os.path.join(a.head, "head.pt"), map_location=dev)[a.name])
    info = json.load(open(os.path.join(a.out, "ed_info.json"))); j, qn = info["sample"], info["query_node"] - 1
    data = h5data.H5Data(["ex10"], "infer", a.h5); data.unk = D.UNK
    s = data.ds["ex10"][j]; N = len(s["coords"]); names = [h5data.VOCAB[t] for t in s["names"]]; k = names.index("von_mises")
    perm = np.random.default_rng([1, j]).permutation(N); c = N // 2
    held, kept = perm[:c], perm[c:]
    if qn not in held:                                            # the asked node is hidden: swap it with one hidden node
        held = np.append(held[1:], qn); kept = np.append(kept[kept != qn], perm[0])
    held, kept = np.sort(held), np.sort(kept)
    it = data.item(np.random.default_rng(1), s, recon=True, nodes_in=kept, nq=0, p_name=0.0); b = collate([it], dev)
    x = torch.from_numpy(D.normalise(s["coords"])[0].astype(np.float32)).to(dev); h = m.encode(b); xk = b["x"]; sk = 10.0 ** float(it["log_s"][k])
    dec = lambda qx: torch.sinh(m.decode(h, dict(b, qx=qx[None], qk=torch.full((1, len(qx)), k, device=dev)), None)[0].float()[0].clamp(-20, 20))
    tab = dec(xk[0]); y = s["vals"][:, k] / sk
    idx, dist = knn_ch(x[held][None], torch.full((1, len(held)), k, device=dev), xk, b["bmask"], hd.k); idx, dist = idx[0], dist[0]
    yd = dec(x[held]); e = m.identity(b["qnames"], b["states"], b["tags"], b["enc_tag"])[0][k].expand(len(held), -1)
    inp = (xk[0][idx] - x[held][:, None], dist, tab[idx], h[0][idx].float(), e, yd)
    P = run_head(hd, inp, False, base=True)
    cap = {}                                                      # outputs of the last layers
    hs = [hd.out_a.register_forward_hook(lambda m_, i, o: cap.__setitem__("a", o)), hd.out_q.register_forward_hook(lambda m_, i, o: cap.__setitem__("q", o))]
    y1 = run_head(hd, inp, False)
    for q in hs:
        q.remove()
    ok, t, w, _, r1, r2, ra, va, a0 = hd.candidates(inp[0], inp[1], inp[2])
    sw = w.sum(-1); rho = ((w * r1 ** 2).sum(-1) / sw).sqrt(); u = (r1 / (rho + 1e-7)[:, None]).clamp(-10, 10)
    pi = torch.softmax(cap["q"][:, :hd.M], -1); C = torch.cat([P, yd[:, None]], -1)
    mixv = (pi * C).sum(-1); lam = 1 / sw; corr = rho * (1 - lam) * ((cap["a"][..., 0] * u).sum(-1) + cap["q"][:, -1])
    assert torch.allclose(mixv + corr, y1, atol=2e-4 * float(y1.abs().max())), "trace differs from the head"
    yt = y[held]; l1 = lambda p: 100 * np.abs(p.double().cpu().numpy() - yt).sum() / np.abs(yt).sum()
    v = lambda q: q.double().cpu().numpy()
    hi = np.where(yt >= 2)[0]; re = np.abs(v(y1)[hi] - yt[hi]) / yt[hi]
    i = int(hi[np.argsort(re)[len(re) // 2]]); im = int(np.where(held == qn)[0][0]); qn = int(held[i])
    hard = dict(node=int(held[im]) + 1, true=float(yt[im]), direct=float(yd[im]), y=float(y1[im]), cand=v(P[im]).tolist(), nb_max=float(tab[idx[im]].max()))
    print("hidden nodes with y >= 2 s_k:", len(hi), "median relative error", np.median(re), "old decoder", np.median(np.abs(v(yd)[hi] - yt[hi]) / yt[hi]))
    out = dict(sample=j, hard=hard, N=N, n_kept=len(kept), n_held=len(held), k=hd.k, node=qn + 1, s_k=sk, true=float(yt[i]), direct=float(yd[i]),
               cand=v(P[i]).tolist(), pi=v(pi[i]).tolist(), mix=float(mixv[i]), corr=float(corr[i]), y=float(y1[i]), rho=float(rho[i]), lam=float(lam[i]),
               nb=dict(node=(kept[v(idx[i]).astype(int)] + 1).tolist(), dist=v(dist[i]).tolist(), y=v(tab[idx[i]]).tolist(),
                       true=y[kept[v(idx[i]).astype(int)]].tolist(), w=v(w[i] / sw[i]).tolist(), a=v(cap["a"][i, 1:, 0] if cap["a"].shape[1] > hd.k else cap["a"][i, :, 0]).tolist(), u=v(u[i]).tolist()),
               rel_l1=dict(direct=l1(yd), deg2=l1(P[:, 2]), nearest=l1(tab[idx[:, 0]]), head=l1(y1), true_deg2=l1(run_head(hd, inp[:2] + (torch.from_numpy(y[kept].astype(np.float32)).to(dev)[idx],) + inp[3:], False, base=True)[:, 2])),
               node_l1=float(100 * np.abs(v(tab) - y[kept]).sum() / np.abs(y[kept]).sum()), pi_mean=v(pi.mean(0)).tolist(), L=float(10.0 ** float(it["logL"])) if "logL" in it else None)
    json.dump(out, open(os.path.join(a.out, "ip_info.json"), "w"), indent=1)
    print(json.dumps(out, indent=None))
    co = s["coords"]; vm = float(np.percentile(y, 99.5)); p = lambda n: os.path.join(a.out, n + ".png")
    draw(p("ip_kept"), co[kept], v(tab), 6, 0, vm, grey=co[held], ring=co[qn])
    draw(p("ip_true"), co[held], yt, 6, 0, vm)
    for n, z in (("direct", yd), ("deg2", P[:, 2]), ("head", y1)):
        draw(p("ip_" + n), co[held], v(z), 6, 0, vm)
        draw(p("ip_err_" + n), co[held], np.abs(v(z) - yt), 6, 0, 0.25 * vm, cmap="magma_r")
    # neighbourhood in the plane of the picture; values of the nodes with the largest weights
    r, uu, f = cam(VIEW); ii = v(idx[i]).astype(int); nb = kept[ii]; q = (co[nb] - co[qn]); X, Y = q @ r, q @ uu; ws = v(w[i] / sw[i]); yn = v(tab[idx[i]])
    fig, ax = plt.subplots(figsize=(3.2, 3.2), dpi=300); ax.set_axis_off(); ax.set_aspect("equal")
    for A, B in zip(X, Y):
        ax.plot([0, A], [0, B], color="#C9D3DC", lw=0.7, zorder=1)
    ax.scatter(X, Y, s=60 + 900 * ws, c=yn, cmap=CM, vmin=0, vmax=1.05 * yn.max(), edgecolors="#1E2A36", linewidths=0.6, zorder=2)
    ax.scatter([0], [0], s=130, marker="X", c="#24578F", edgecolors="white", linewidths=1.0, zorder=4)
    fig.savefig(p("ip_zoom"), transparent=True, bbox_inches="tight", pad_inches=0.02); plt.close(fig)
    g = lambda n, t: f"\\newcommand{{\\IP{n}}}{{{t}}}\n"; L = "ABCDEFGHIJKLMNOPQRSTUVWX"
    mm = 1e3 * np.linalg.norm(q, axis=1)                          # coordinates are in metres
    with open(os.path.join(a.out, "ip_vals.tex"), "w") as fo:
        fo.write("% written by interp_head/trace_fig.py\n" + g("node", f"{qn + 1}") + g("kept", f"{len(kept):,}".replace(",", "{,}")) + g("held", f"{len(held):,}".replace(",", "{,}")) + g("sMPa", f"{sk / 1e6:.1f}")
                 + g("true", f"{yt[i]:.3f}") + g("mix", f"{float(mixv[i]):.3f}") + g("corr", f"{float(corr[i]):+.3f}") + g("y", f"{float(y1[i]):.3f}") + g("lam", f"{float(lam[i]):.2f}") + g("rho", f"{float(rho[i]):.2f}")
                 + g("trueMPa", f"{yt[i] * sk / 1e6:.0f}") + g("yMPa", f"{float(y1[i]) * sk / 1e6:.0f}") + g("dirMPa", f"{float(yd[i]) * sk / 1e6:.0f}")
                 + g("errnew", f"{100 * abs(float(y1[i]) - yt[i]) / yt[i]:.0f}") + g("errold", f"{100 * abs(float(yd[i]) - yt[i]) / yt[i]:.0f}")
                 + "".join(g("P" + L[n], f"{float(C[i, n]):.3f}") + g("pi" + L[n], f"{float(pi[i, n]):.3f}") for n in range(hd.M))
                 + "".join(g("ny" + L[n], f"{yn[n]:.2f}") + g("nw" + L[n], f"{ws[n]:.3f}") + g("nn" + L[n], f"{nb[n] + 1}") + g("nd" + L[n], f"{mm[n]:.1f}") for n in range(hd.k))
                 + "".join(g("rel" + n, f"{out['rel_l1'][o]:.1f}") for n, o in (("old", "direct"), ("near", "nearest"), ("poly", "deg2"), ("new", "head"), ("truepoly", "true_deg2"))) + g("relnode", f"{out['node_l1']:.2f}")
                 + g("hardnode", f"{hard['node']}") + g("hardtrue", f"{hard['true']:.2f}") + g("hardnew", f"{hard['y']:.2f}") + g("hardold", f"{hard['direct']:.2f}") + g("hardnb", f"{hard['nb_max']:.2f}"))


if __name__ == "__main__":
    main()
