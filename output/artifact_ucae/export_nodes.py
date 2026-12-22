"""Per-node data for the mobile page (ex10 validation sample; checkpoint = argv[1], default runs/recon_h5_v3/model.pt). CPU only: the GPU belongs to other runs.
python output/artifact_ucae/export_nodes.py  ->  site/nodes.csv, site/meta.json"""
import json, os, sys
import numpy as np, torch
torch.Tensor.cuda = lambda self, *a, **k: self
torch.nn.Module.cuda = lambda self, *a, **k: self
HERE = os.path.dirname(os.path.abspath(__file__))
U = os.path.join(HERE, "..", "..", "experiments", "ucae_v1")
sys.path[:0] = [U, os.path.join(U, "figs")]
import data as D, h5data
from data import collate
from model import UCAE, gamma3
from make_fig_assets import pca_rgb, OUT, VIEW
ref = json.load(open(os.path.join(OUT, "ed_info.json")))
CK = sys.argv[1] if len(sys.argv) > 1 else os.path.join(U, "runs", "recon_h5_v3", "model.pt")
RUN = os.path.basename(os.path.dirname(os.path.abspath(CK)))
SAME = ref.get("checkpoint") == RUN          # the figure assets were made from the same weights: compare with them
sd = torch.load(CK, map_location="cpu")
n = sd["w_name.weight"].shape[0] - 1
D.UNK = n
m = UCAE(n, use_proc=False, n_states=4).eval(); m.load_state_dict(sd)
data = h5data.H5Data(["ex10"], "infer")
s = data.ds["ex10"][ref["sample"]]
N, K = s["vals"].shape
names = [h5data.VOCAB[t] for t in s["names"]]
it = data.item(np.random.default_rng(0), s, recon=True, nodes_in=np.arange(N), nq=0, p_name=0.0)
b = collate([it], device="cpu")
def weights(mha, q, kv, mask=None):
    B, Q, d = q.shape; L = kv.shape[1]; H = mha.h
    qq = mha.q(q).view(B, Q, H, -1).transpose(1, 2); kk = mha.kv(kv)[..., :d].reshape(B, L, H, -1).transpose(1, 2)
    sc = qq @ kk.transpose(-1, -2) / np.sqrt(d // H)
    if mask is not None: sc = sc.masked_fill(~mask[:, None, None, :], -1e9)
    return sc.softmax(-1).mean(1)
with torch.no_grad():
    y, bm, logs, ze = b["vals"], b["bmask"], b["log_s"], b["zeta"]
    v = torch.asinh(torch.where(bm, y, torch.zeros_like(y)) / 10.0 ** logs[:, None, :])
    feat = torch.cat([m.phi(v), (logs / 10)[:, None, :, None].expand(1, N, K, 1), ze[:, None, :, None].expand(1, N, K, 1)], -1)
    tok = m.mlp_v(feat) + m.identity(b["names"], b["states"], b["tags"], b["enc_tag"])[:, None]
    tok = torch.cat([m.e_empty.expand(1, N, 1, m.d), tok], 2)[0]
    msk = torch.cat([torch.ones(1, N, 1, dtype=torch.bool), bm], 2)[0]
    wp = weights(m.pool, m.pool_q[None].expand(N, 2, m.d), m.pool_n(m.sab(tok, mask=msk)), msk).numpy()
    h = m.encode(b); mem, mm = m.memory(h, b)
    vh = np.full((N, K), np.nan)
    for k in range(K):
        r = np.where(it["bmask"][:, k])[0]
        for c in np.array_split(r, max(1, len(r) // 1000)):
            b["qx"] = torch.from_numpy(it["x"][c])[None]; b["qk"] = torch.full((1, len(c)), k)
            a, ls = m.decode(mem, b, mm); vh[c, k] = a[0].numpy()
    vk = names.index("von_mises"); qi = int(np.argmax(s["vals"][:, vk]))
    b["qx"] = torch.from_numpy(it["x"][qi:qi + 1])[None]
    eq = m.identity(b["qnames"], b["states"], b["tags"], b["enc_tag"])[:, vk:vk + 1]
    q0 = m.mlp_q(torch.cat([gamma3(b["qx"]), eq], -1)); blk = m.dec[0]
    att = weights(blk.att, blk.n1(q0), blk.n3(mem))[0, 0].numpy()
S, SH = 10.0 ** it["log_s"].astype(float), 10.0 ** ls[0].numpy().astype(float)
rel, rin = {}, {}
for k in range(K):
    r = it["bmask"][:, k]; t = s["vals"][r, k].astype(float)
    rel[names[k]] = float(np.linalg.norm(SH[k] * np.sinh(vh[r, k]) - t) / np.linalg.norm(t))
    rin[names[k]] = float(np.linalg.norm(S[k] * np.sinh(vh[r, k]) - t) / np.linalg.norm(t))
    print(names[k], round(rel[names[k]], 5), round(ref["rel"][names[k]], 5), round(rin[names[k]], 5), round(ref["rel_in"][names[k]], 5))
    assert not SAME or (abs(rin[names[k]] - ref["rel_in"][names[k]]) < 5e-4 and abs(rel[names[k]] - ref["rel"][names[k]]) < 5e-4)
i = ref["node"] - 1
assert not SAME or np.abs(wp[i] - np.array(ref["w_pool"])).max() < 2e-3
assert qi + 1 == ref["query_node"]
print("checkpoint", RUN, "| compared with the figure assets:", SAME)
rgb = (np.clip(pca_rgb(h[0].numpy()), 0, 1) * 255).astype(int)
typ = np.where(s["vals"][:, names.index("fixed")] > .5, 1, np.where(it["bmask"][:, names.index("F_z")], 2, 0))
V = v[0].numpy(); B = it["bmask"]
f = lambda a, ok: str(int(round(float(a) * 1000))) if ok else ""
os.makedirs(os.path.join(HERE, "site"), exist_ok=True)
with open(os.path.join(HERE, "site", "nodes.csv"), "w", newline="\n") as o:
    o.write("x,y,z,type," + ",".join(f"v{k}" for k in range(K)) + "," + ",".join(f"d{k}" for k in range(K)) + ",att,r,g,b," + ",".join(f"q{a}w{k}" for a in (1, 2) for k in range(K + 1)) + "\n")
    for j in range(N):
        o.write(",".join([*(str(int(round(float(t) * 1000))) for t in it["x"][j]), str(typ[j]), *(f(V[j, k], B[j, k]) for k in range(K)), *(f(vh[j, k], B[j, k]) for k in range(K)),
            str(int(round(1e6 * att[j]))), *map(str, rgb[j]), *(str(int(round(1000 * t))) for t in wp[j].ravel())]) + "\n")
o_ = np.sort(att)[::-1]
meta = dict(checkpoint=RUN, names=names, s=S.tolist(), shat=SH.tolist(), rel=rel, rel_in=rin, query_node=qi + 1, node=ref["node"], top10=float(o_[:10].sum()), top100=float(o_[:100].sum()), view=VIEW["ex10"],
            c=(m.phi.c.detach().tolist() if hasattr(m.phi, "c") else None))
json.dump(meta, open(os.path.join(HERE, "site", "meta.json"), "w"), indent=1); print(json.dumps(meta))
