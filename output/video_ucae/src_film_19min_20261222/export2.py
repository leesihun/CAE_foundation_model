"""Every intermediate of node 10 (bracket sample) for film2.html -> data2.js. CPU only, read-only use of the project code."""
import json, os, sys
import numpy as np, torch
torch.set_num_threads(6)
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
P = "C:/Users/Lee/Desktop/Huni/Foundation_model/experiments/ucae_v1"
sys.dont_write_bytecode = True
sys.path[:0] = [P, P + "/figs"]
import data as D, h5data
from data import collate
from model import UCAE, gamma3, fourier
ref = json.load(open(P + "/figs/ed_info.json")) if os.path.exists(P + "/figs/ed_info.json") else None
if ref is None:
    from make_fig_assets import OUT
    ref = json.load(open(os.path.join(OUT, "ed_info.json")))
sd = torch.load(P + "/runs/recon_h5_v3/model.pt", map_location="cpu")
n = sd["w_name.weight"].shape[0] - 1
D.UNK = n
m = UCAE(n, use_proc=False, n_states=4).eval(); m.load_state_dict(sd)
VOC = h5data.VOCAB


def weights(mha, q, kv, mask=None):
    B, Q, d = q.shape; L = kv.shape[1]; H = mha.h
    qq = mha.q(q).view(B, Q, H, -1).transpose(1, 2); kk = mha.kv(kv)[..., :d].reshape(B, L, H, -1).transpose(1, 2)
    sc = qq @ kk.transpose(-1, -2) / np.sqrt(d // H)
    if mask is not None: sc = sc.masked_fill(~mask[:, None, None, :], -1e9)
    return sc.softmax(-1).mean(1)


def load(ds, pick):
    data = h5data.H5Data([ds], "infer")
    s = data.ds[ds][pick]; N = s["vals"].shape[0]
    it = data.item(np.random.default_rng(0), s, recon=True, nodes_in=np.arange(N), nq=0, p_name=0.0)
    return s, it, collate([it], device="cpu")


def tokens(b, i, drop=()):
    """value tokens, identities, attention of one node"""
    K = b["vals"].shape[2]
    y, bm, logs, ze = b["vals"][:, i:i + 1], b["bmask"][:, i:i + 1].clone(), b["log_s"], b["zeta"]
    for k in drop: bm[..., k] = False
    v = torch.asinh(torch.where(bm, y, torch.zeros_like(y)) / 10.0 ** logs[:, None])
    feat = torch.cat([m.phi(v), (logs / 10)[:, None, :, None], ze[:, None, :, None]], -1)[0, 0]
    z = m.mlp_v(feat); e = m.identity(b["names"], b["states"], b["tags"], b["enc_tag"])[0]
    tok = torch.cat([m.e_empty[None], z + e], 0)[None]; msk = torch.cat([torch.ones(1, 1, dtype=torch.bool), bm[0]], 1)
    sa = weights(m.sab.att, m.sab.n1(tok), m.sab.n1(tok), msk)[0]
    t2 = m.sab(tok, mask=msk); q = m.pool_q[None]
    pw = weights(m.pool, q, m.pool_n(t2), msk)[0]
    p = m.pool(q, m.pool_n(t2), msk)[0]
    a = m.w_o(p.reshape(1, -1))[0]
    return dict(v=v[0, 0], feat=feat, z=z, e=e, tok=tok[0], t2=t2[0], sa=sa, pw=pw, p=p, a=a, msk=msk[0])


R = lambda t, d=3: np.round(np.asarray(t.detach().numpy() if torch.is_tensor(t) else t, float), d).tolist()
with torch.no_grad():
    s, it, b = load("ex10", ref["sample"])
    N, K = s["vals"].shape; I = ref["node"] - 1; names = [VOC[t] for t in s["names"]]; ks = names.index("von_mises")
    T = tokens(b, I); out = dict(names=names, node=I + 1, y=R(s["vals"][I].astype(float), 9), s=[float(x) for x in 10.0 ** it["log_s"].astype(float)],
                                 logs=R(it["log_s"], 4), zeta=R(it["zeta"], 0), c=R(m.phi.c, 5), v=R(T["v"], 4))
    f = T["feat"][ks]; l1, _, l2 = m.mlp_v
    u = l1(f); g = torch.nn.functional.gelu(u)
    out.update(feat=R(T["feat"], 4), W1=R(l1.weight[:16]), b1=R(l1.bias[:16]), u=R(u), g=R(g), W2=R(l2.weight[:16, :16]), z=R(T["z"]), e=R(T["e"]), tok=R(T["tok"]),
               sa=R(T["sa"], 4), pw=R(T["pw"], 4), p=R(T["p"]), a=R(T["a"]), t2=R(T["t2"]))
    # identity parts
    out.update(wname=R(m.w_name(b["names"])[0]), wstate=R(m.w_state(b["states"])[0]), wtag=R(m.w_tag(b["tags"])[0] * b["enc_tag"][0, :, None].float()), enc_tag=R(b["enc_tag"][0].float(), 0))
    # token curves: every channel swept over v at its own scale; linear projection on the 3 main directions of the tokens
    vs = torch.linspace(-3, 3, 241); cur = []
    for k in range(K):
        ff = torch.cat([m.phi(vs), torch.full((241, 1), float(it["log_s"][k]) / 10), torch.zeros(241, 1)], -1)
        cur.append(m.mlp_v(ff))
    cur = torch.stack(cur); tk = cur + T["e"][:, None]
    X = tk.reshape(-1, 128); U = torch.linalg.svd(X - X.mean(0), full_matrices=False); B3 = U.Vh[:3]
    ev = (U.S ** 2 / (U.S ** 2).sum())[:3]
    c1 = cur[ks]; V1 = torch.linalg.svd(c1 - c1.mean(0), full_matrices=False); Bc = V1.Vh[:3]
    out.update(curve=R(c1 @ Bc.T), curve_mean=R(c1.mean(0) @ Bc.T), curve_var=R((V1.S ** 2 / (V1.S ** 2).sum())[:3]), zc=R(T["z"][ks] @ Bc.T),
               allcur=R(cur[:, ::4] @ B3.T), allvar=R(ev), e3=R(T["e"] @ B3.T), z3=R(T["z"] @ B3.T))
    # sample of the bracket vs. sample of the name space
    Wn = m.w_name.weight[:n]; used = sorted({int(t) for d in ["ex10"] for t in s["names"]})
    Un = torch.linalg.svd(Wn - Wn.mean(0), full_matrices=False)
    out.update(vocab=VOC[:n], name3=R((Wn - Wn.mean(0)) @ Un.Vh[:3].T), name_var=R((Un.S ** 2 / (Un.S ** 2).sum())[:3]), name_norm=R(Wn.norm(dim=1)), unk=n)
    # one missing token (no load) and shuffled order
    kf = names.index("F_z"); T2 = tokens(b, I, drop=[kf]); out.update(pw_drop=R(T2["pw"], 4), a_drop=R(T2["a"]))
    # position
    x = b["x"][0, I]; pos = torch.cat([gamma3(x), fourier(b["logL"][0] / 3)], -1); pv = m.mlp_p(pos) + m.e_static
    h = m.encode(b)[0]
    out.update(xn=R(x, 4), logL=float(b["logL"][0]), pos=R(pos), pv=R(pv), h=R(h[I]), chk=float((T["a"] + pv - h[I]).abs().max()))
    hc = h - h.mean(0); Uh = torch.linalg.svd(hc, full_matrices=False)
    out.update(h3=R(hc @ Uh.Vh[:3].T, 2), h3_var=R((Uh.S ** 2 / (Uh.S ** 2).sum())[:3]), Hrows=R(h[[I, 0, 1499, 2999, 4994]], 2))
    # decoder
    mem = h[None]; dec = []
    vmax = int(np.nanargmax(s["vals"][:, ks]))
    for qi, qk in [(I, ks), (I, names.index("u_z")), (vmax, ks), (I, names.index("u_x"))]:
        b["qx"] = b["x"][:, qi:qi + 1]; b["qk"] = torch.full((1, 1), qk)
        eq = m.identity(b["qnames"], b["states"], b["tags"], b["enc_tag"])[:, qk:qk + 1]
        q0 = m.mlp_q(torch.cat([gamma3(b["qx"]), eq], -1)); q = q0; at = []
        for blk in m.dec:
            at.append(R(weights(blk.att, blk.n1(q), blk.n3(mem))[0, 0] * 1e6, 0)); q = blk(q, mem)
        vh = m.mlp_o(q)[0, 0, 0]; v2, ls = m.decode(mem, b, None)
        dec.append(dict(node=qi + 1, k=qk, eq=R(eq[0, 0]), q0=R(q0[0, 0]), q2=R(q[0, 0]), at=[[int(t) for t in a] for a in at], vh=float(vh), chk=float(v2[0, 0]),
                        shat=float(10 ** ls[0, qk]), y=float(s["vals"][qi, qk]), yh=float(10 ** ls[0, qk] * np.sinh(float(vh)))))
    out["dec"] = dec
    # a contact node: more channels, the same two queries
    try:
        sc, itc, bc = load("ex2", 0)
        bm = bc["bmask"][0]; j = int(bm.sum(1).argmax()); Tc = tokens(bc, j)
        out["contact"] = dict(N=int(bm.shape[0]), names=[VOC[t] for t in sc["names"]], states=[int(t) for t in sc["states"]], ok=[bool(t) for t in bm[j]], node=j + 1, v=R(Tc["v"]), z=R(Tc["tok"][1:, :32], 2),
                              pw=R(Tc["pw"], 4), a=R(Tc["a"]), y=R(sc["vals"][j].astype(float), 8))
    except Exception as ex: print("contact failed", repr(ex))
    try:
        s8, i8, b8 = load("ex8", 0); T8 = tokens(b8, 5)
        out["plate"] = dict(N=int(s8["vals"].shape[0]), names=[VOC[t] for t in s8["names"]], pw=R(T8["pw"], 4), a=R(T8["a"]), v=R(T8["v"]))
    except Exception as ex: print("plate failed", repr(ex))
open("data2.js", "w").write("window.X=" + json.dumps(out) + ";")
for k in ("names", "y", "s", "v", "zeta", "enc_tag", "curve_var", "allvar", "name_var", "name_norm", "pw", "pw_drop", "chk", "h3_var", "xn", "logL", "e3", "z3"): print(k, out[k])
print("sa", np.round(np.array(out["sa"]), 2)); print("vocab", out["vocab"]); print("name3", out["name3"])
for d in dec: print({k: d[k] for k in ("node", "k", "vh", "chk", "shat", "y", "yh")}, [max(a) for a in d["at"]], [int(np.argmax(a)) for a in d["at"]])
for q in ("contact", "plate"):
    if q in out: print(q, {k: v for k, v in out[q].items() if k not in ("z", "a")})
# view for the identity scene: 1st axis = main direction of the value curve, 2nd/3rd = the plane of the three displacement identities
with torch.no_grad():
    d = [names.index(k) for k in ("u_x", "u_y", "u_z")]
    cc = cur[d]; b1 = torch.linalg.svd((cc - cc.mean(1, keepdim=True)).reshape(-1, 128), full_matrices=False).Vh[0]
    E3 = T["e"][d]; E3 = E3 - E3.mean(0); E3 = E3 - (E3 @ b1)[:, None] * b1
    b23 = torch.linalg.svd(E3, full_matrices=False).Vh[:2]; Bi = torch.cat([b1[None], b23])
    c0 = cc.mean((0, 1))
    X2 = dict(idc=R((cc[:, ::2] - c0) @ Bi.T), ide=R((T["e"][d] - T["e"][d].mean(0)) @ Bi.T), idz=R((T["z"][d] - c0) @ Bi.T), full=[float((T["e"][a] - T["e"][q]).norm()) for a, q in ((d[0], d[1]), (d[0], d[2]), (d[1], d[2]))],
              gap=[float((cc[a] - cc[q]).norm(dim=1).max()) for a, q in ((0, 1), (0, 2), (1, 2))], clen=float((cc[0, 0] - cc[0, -1]).norm()))
    out.update(X2)
    open("data2.js", "w").write("window.X=" + json.dumps(out) + ";")
    print({k: X2[k] for k in ("ide", "idz", "full", "gap", "clen")}); print("ends", X2["idc"][0][0], X2["idc"][0][60], X2["idc"][0][-1])
# tokens of some nodes spread over the part, and the value token along the sweep (first 32 numbers)
with torch.no_grad():
    from model import fps
    idx = fps(b["x"], b["node_valid"], 72)[0].tolist(); idx = [I] + [j for j in idx if j != I]
    out.update(pick=idx, hp=R(h[idx][:, :32], 2), sweep=R(c1[::4, :32], 2), e_empty=R(m.e_empty))
    open("data2.js", "w").write("window.X=" + json.dumps(out) + ";")
