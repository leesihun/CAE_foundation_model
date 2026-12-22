"""Values of the interpolating decoder for the film -> data6.js. CPU only; reads the project code and data, writes nothing there.
Follows experiments/ucae_v1/interp_head/trace_fig.py (same sample, same half of the nodes, same asked node) and checks its own numbers
against figs/assets/ip_info.json, which that script wrote on the GPU."""
import json, os, sys
import numpy as np, torch
torch.set_num_threads(3)
P = "C:/Users/Lee/Desktop/Huni/Foundation_model/experiments/ucae_v1"
sys.dont_write_bytecode = True
sys.path[:0] = [P + "/interp_head"]
os.chdir(P + "/interp_head")
import data as D, h5data
from data import collate
from head import knn_ch
from train_head import load_base, parse_head, run_head
OUT = sys.argv[1]
dev = "cpu"; RUN, HEAD, NAME = "../runs/recon_h5_v3", "r_local/h5_all", "mix_k24_dir"
ref = json.load(open(P + "/figs/assets/ip_info.json")); info = json.load(open(P + "/figs/assets/ed_info.json"))
ar = json.load(open(HEAD + "/args.json"))
with torch.no_grad():
    m, _ = load_base(RUN, dev)
    hd = parse_head(NAME, ar["d"], m.d).to(dev).eval(); hd.load_state_dict(torch.load(HEAD + "/head.pt", map_location=dev)[NAME])
    j, qn = info["sample"], info["query_node"] - 1
    data = h5data.H5Data(["ex10"], "infer", ar["h5"]); data.unk = D.UNK
    s = data.ds["ex10"][j]; N = len(s["coords"]); names = [h5data.VOCAB[t] for t in s["names"]]; k = names.index("von_mises")
    perm = np.random.default_rng([1, j]).permutation(N); c = N // 2
    held, kept = perm[:c], perm[c:]
    if qn not in held:
        held = np.append(held[1:], qn); kept = np.append(kept[kept != qn], perm[0])
    held, kept = np.sort(held), np.sort(kept)
    it = data.item(np.random.default_rng(1), s, recon=True, nodes_in=kept, nq=0, p_name=0.0); b = collate([it], dev)
    x = torch.from_numpy(D.normalise(s["coords"])[0].astype(np.float32)); h = m.encode(b); xk = b["x"]; sk = 10.0 ** float(it["log_s"][k])
    dec = lambda qx: torch.sinh(m.decode(h, dict(b, qx=qx[None], qk=torch.full((1, len(qx)), k)), None)[0].float()[0].clamp(-20, 20))
    tab = dec(xk[0]); y = s["vals"][:, k] / sk
    idx, dist = knn_ch(x[held][None], torch.full((1, len(held)), k), xk, b["bmask"], hd.k); idx, dist = idx[0], dist[0]
    yd = dec(x[held]); e = m.identity(b["qnames"], b["states"], b["tags"], b["enc_tag"])[0][k].expand(len(held), -1)
    inp = (xk[0][idx] - x[held][:, None], dist, tab[idx], h[0][idx].float(), e, yd)
    Pc = run_head(hd, inp, False, base=True)
    cap = {}
    hs = [hd.out_a.register_forward_hook(lambda m_, i, o: cap.__setitem__("a", o)), hd.out_q.register_forward_hook(lambda m_, i, o: cap.__setitem__("q", o))]
    y1 = run_head(hd, inp, False)
    for q in hs: q.remove()
    ok, t, w, _, r1, r2, ra, va, a0 = hd.candidates(inp[0], inp[1], inp[2])
    sw = w.sum(-1); rho = ((w * r1 ** 2).sum(-1) / sw).sqrt()
    pi = torch.softmax(cap["q"][:, :hd.M], -1); C = torch.cat([Pc, yd[:, None]], -1)
    mixv = (pi * C).sum(-1); lam = 1 / sw
    v = lambda q: q.double().cpu().numpy()
    yt = y[held]; l1 = lambda p: float(100 * np.abs(v(p) - yt).sum() / np.abs(yt).sum())
    i = int(np.where(held == ref["node"] - 1)[0][0]); ih = int(np.where(held == ref["hard"]["node"] - 1)[0][0])
    # the same numbers as the figure of the paper (GPU, mixed precision there), within a small tolerance
    chk = {"true": (float(yt[i]), ref["true"]), "direct": (float(yd[i]), ref["direct"]), "y": (float(y1[i]), ref["y"]), "mix": (float(mixv[i]), ref["mix"]),
           "p3": (float(Pc[i, 2]), ref["cand"][2]), "pi3": (float(pi[i, 2]), ref["pi"][2]), "w0": (float(w[i, 0] / sw[i]), ref["nb"]["w"][0]),
           "l1_direct": (l1(yd), ref["rel_l1"]["direct"]), "l1_head": (l1(y1), ref["rel_l1"]["head"]), "l1_deg2": (l1(Pc[:, 2]), ref["rel_l1"]["deg2"])}
    for n_, (a_, b_) in chk.items(): print(f"{n_:10s} here {a_:.4f}  figure {b_:.4f}")
    nbi = kept[v(idx[i]).astype(int)]; assert (nbi + 1).tolist() == ref["nb"]["node"], "other neighbours than in the figure"
    full = lambda z: [round(float(q), 3) for q in z]
    A = np.full(N, 0.0); T = A.copy(); Dd = A.copy(); P2 = A.copy(); Y1 = A.copy()
    T[:] = y; Dd[kept] = v(tab); P2[kept] = v(tab); Y1[kept] = v(tab); Dd[held] = v(yd); P2[held] = v(Pc[:, 2]); Y1[held] = v(y1)
    km = np.zeros(N, int); km[kept] = 1
    co = s["coords"]
    out = dict(node=int(held[i]), hard=int(held[ih]), N=N, nk=len(kept), nh=len(held), sk=sk, L=float(np.abs(co - co.mean(0)).max()),
               kept="".join(map(str, km)), tr=full(T), di=full(Dd), p2=full(P2), nw=full(Y1),
               q=dict(true=float(yt[i]), direct=float(yd[i]), cand=full(C[i]), pi=[round(float(q), 4) for q in pi[i]], mix=float(mixv[i]), y=float(y1[i]), lam=float(lam[i]),
                      nb=nbi.tolist(), w=[round(float(q), 4) for q in w[i] / sw[i]], g=full(tab[idx[i]]), gt=full(y[nbi]),
                      mm=[round(float(q), 2) for q in 1e3 * np.linalg.norm(co[nbi] - co[held[i]], axis=1)]),
               hq=dict(true=float(yt[ih]), direct=float(yd[ih]), y=float(y1[ih]), nbmax=float(tab[idx[ih]].max())),
               l1=dict(direct=l1(yd), deg2=l1(Pc[:, 2]), near=l1(tab[idx[:, 0]]), new=l1(y1), node=float(100 * np.abs(v(tab) - y[kept]).sum() / np.abs(y[kept]).sum())),
               xyz=[[round(float(q), 5) for q in co[n_]] for n_ in [int(held[i])] + nbi.tolist()])
    open(os.path.join(OUT, "data6.js"), "w", encoding="utf8").write("window.IP=" + json.dumps(out, separators=(",", ":")) + ";")
    print("written", len(json.dumps(out)), "bytes; node", out["node"] + 1, "kept", out["nk"], "held", out["nh"], "l1", out["l1"])
