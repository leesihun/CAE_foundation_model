"""Extra values for the film: name table, state table, per-head pooling scores of node 10 -> data5.js. CPU only, reads the project code and data."""
import json, os, sys
import numpy as np, torch
torch.set_num_threads(4)
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
P = "C:/Users/Lee/Desktop/Huni/Foundation_model/experiments/ucae_v1"
sys.dont_write_bytecode = True
sys.path[:0] = [P, P + "/figs"]
import data as D, h5data
from data import collate
from model import UCAE
ref = json.load(open(P + "/figs/assets/ed_info.json"))
sd = torch.load(P + "/runs/recon_h5_v3/model.pt", map_location="cpu")
n = sd["w_name.weight"].shape[0] - 1
D.UNK = n
m = UCAE(n, use_proc=False, n_states=4).eval(); m.load_state_dict(sd)
R = lambda t, d=3: np.round(np.asarray(t.detach().numpy() if torch.is_tensor(t) else t, float), d).tolist()


def heads(mha, q, kv, mask):
    B, Q, d = q.shape; L = kv.shape[1]; H = mha.h
    qq = mha.q(q).view(B, Q, H, -1).transpose(1, 2); kk = mha.kv(kv)[..., :d].reshape(B, L, H, -1).transpose(1, 2)
    sc = qq @ kk.transpose(-1, -2) / np.sqrt(d // H)
    w = sc.masked_fill(~mask[:, None, None, :], -1e9).softmax(-1)
    return sc[0], w[0]                                   # (H, Q, L)


with torch.no_grad():
    data = h5data.H5Data(["ex10"], "infer"); s = data.ds["ex10"][ref["sample"]]; N, K = s["vals"].shape; I = ref["node"] - 1
    it = data.item(np.random.default_rng(0), s, recon=True, nodes_in=np.arange(N), nq=0, p_name=0.0); b = collate([it], device="cpu")
    names = [h5data.VOCAB[t] for t in s["names"]]
    y, bm, logs, ze = b["vals"][:, I:I + 1], b["bmask"][:, I:I + 1], b["log_s"], b["zeta"]
    v = torch.asinh(torch.where(bm, y, torch.zeros_like(y)) / 10.0 ** logs[:, None])
    feat = torch.cat([m.phi(v), (logs / 10)[:, None, :, None], ze[:, None, :, None]], -1)[0, 0]
    z = m.mlp_v(feat); e = m.identity(b["names"], b["states"], b["tags"], b["enc_tag"])[0]
    tok = torch.cat([m.e_empty[None], z + e], 0)[None]; msk = torch.cat([torch.ones(1, 1, dtype=torch.bool), bm[0]], 1)
    t2 = m.sab(tok, mask=msk); q = m.pool_q[None]
    sc, w = heads(m.pool, q, m.pool_n(t2), msk)
    vals = s["vals"].astype(float); F = vals[:, names.index("F_z")]; fx = vals[:, names.index("fixed")]
    out = dict(names=names, states=[int(t) for t in s["states"]], state_order=["cur", "next", "none", "prev"], nameT=R(m.w_name.weight[:, :32]), stateT=R(m.w_state.weight[:, :32]),
               name_rms=R(m.w_name.weight.pow(2).mean(1).sqrt(), 4), state_rms=R(m.w_state.weight.pow(2).mean(1).sqrt(), 4), tag_rms=R(m.w_tag(b["tags"])[0].pow(2).mean(1).sqrt(), 4),
               psc=R(sc.transpose(0, 1)), pwh=R(w.transpose(0, 1), 4), pw=R(w.mean(0), 4), msk=[bool(t) for t in msk[0]],
               n_fixed=int(np.nansum(fx == 1)), n_load=int(np.sum(np.isfinite(F))), F_sum=float(np.nansum(F)), F_one=float(np.nanmax(F)), smax=float(np.nanmax(vals[:, names.index("von_mises")])),
               umax=[float(np.nanmax(np.abs(vals[:, names.index(k)]))) for k in ("u_x", "u_y", "u_z")])
open("data5.js", "w").write("window.X5=" + json.dumps(out) + ";")
for k in ("names", "states", "name_rms", "state_rms", "tag_rms", "pw", "n_fixed", "n_load", "F_sum", "F_one", "smax", "umax", "msk"): print(k, out[k])
print("scores q1 per head\n", np.round(np.array(out["psc"][0]), 2)); print("weights q1 per head\n", np.round(np.array(out["pwh"][0]), 3))
