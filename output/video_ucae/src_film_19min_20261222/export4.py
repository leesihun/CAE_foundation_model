"""Real data for the decoder-variant scene: one rubber plate (sigma_yy) and the 8-neighbour read of a held-out node -> data4.js. CPU, read-only."""
import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
P = "C:/Users/Lee/Desktop/Huni/Foundation_model/experiments/ucae_v1"; sys.path[:0] = [P]
import numpy as np, h5py, torch
torch.set_num_threads(4)
with h5py.File("D:/CAE_datasets_raw/ariadne_olbc/compact_v2/olbc_m3.h5", "r") as f:
    x = f["coords"][()].astype(float); T = f["test"][()].astype(float)
ex = {34, 77, 138, 223, 231}
R = []
for i in range(len(T)):
    if i in ex: continue
    for c in range(5):
        y = T[i, c]
        if not np.isfinite(y).all(): continue
        rms = np.sqrt((y ** 2).mean()); l1 = np.abs(y).mean()
        R.append((rms / l1, i, c, rms, l1, np.abs(y).max(), np.median(np.abs(np.arcsinh(y / rms))), np.median(np.abs(np.arcsinh(y / l1)))))
R.sort(reverse=True)
print("rms/mean, item, channel, rms, mean, max, median|v| rms, median|v| mean")
for r in R[:14]: print(np.round(r, 4))
q = np.array([r[0] for r in R if r[2] >= 2]); print("stress fields", len(q), "ratio quantiles 50/90/95/99/max", np.round(np.quantile(q, [.5, .9, .95, .99, 1]), 2), "ratio>10:", (q > 10).sum(), ">3:", (q > 3).sum())
print(x.shape, x.min(0), x.max(0))

import olbc, h5data, data as D
olbc.set_scale("l1"); D.UNK = len(h5data.VOCAB)
import torch.nn.functional as F
from model import UCAE, knn, gamma3
m = UCAE(len(h5data.VOCAB), use_proc=False, n_states=h5data.N_STATES, knn_k=8, sfeat=True, dec_layers=2)
m.load_state_dict(torch.load(P + "/runs/olbc_k8/model.pt", map_location="cpu")); m.eval()
with h5py.File("D:/CAE_datasets_raw/ariadne_olbc/compact_v2/olbc_m1.h5", "r") as f: T1 = f["test"][()][:4]
N = len(x); X3 = np.concatenate([x, np.zeros((N, 1))], 1).astype(np.float32)
it_ = olbc.Items("olbc_lin", x.astype(np.float32), {1: T1}, [(1, j) for j in range(4)])
s = it_[0]; rng = np.random.default_rng(1); perm = rng.permutation(N); qn = np.sort(perm[:N // 2]); nin = np.sort(perm[N // 2:])
dd = D.Data.__new__(D.Data); it = dd.item(rng, s, recon=True, nodes_in=nin, nq=0, p_name=0.0); b = D.collate([it], device="cpu")
xh = D.normalise(s["coords"])[0].astype(np.float32)
W = []
def fwd(self, a, y, mask=None):
    B, Lq, d = a.shape; h = self.h; q = self.q(a).view(B, Lq, h, d // h).transpose(1, 2); k, v = self.kv(y).view(B, y.shape[1], 2, h, d // h).permute(2, 0, 3, 1, 4)
    A = (q @ k.transpose(-1, -2) / (d // h) ** .5).softmax(-1); W.append(A.mean(1)[:, 0]); return self.o((A @ v).transpose(1, 2).reshape(B, Lq, d))
with torch.no_grad():
    h = m.encode(b); z, mask = m.memory(h, b); print("encoded", z.shape, len(nin), len(qn))
    import types
    for blk in m.dec: blk.att.forward = types.MethodType(fwd, blk.att)
    P5, W5 = [], []
    for k in range(5):
        b["qx"] = torch.from_numpy(xh[qn])[None]; b["qk"] = torch.full((1, len(qn)), k); W.clear()
        v, ls = m.decode(z, b, None); P5.append(10.0 ** float(it["log_s"][k]) * np.sinh(v[0].double().numpy())); W5.append([w.numpy() for w in W])
idx, dist = knn(b["qx"], b["x"], None, 8); idx, dist = idx[0].numpy(), dist[0].numpy()
xb = b["x"][0].numpy(); mapn = np.array([int(np.argmin(((xh - q) ** 2).sum(1))) for q in xb[:0]])
for k in range(5):
    y = s["vals"][qn, k].astype(float); nb = s["vals"][nin[idx[:, 0]], k].astype(float) if np.allclose(xb[idx[:5, 0]], xh[nin[idx[:5, 0]]]) else None
    print(olbc.FIELDS[k], "variant err %.2f" % (100 * np.abs(P5[k] - y).sum() / np.abs(y).sum()), "nearest", None if nb is None else round(100 * np.abs(nb - y).sum() / np.abs(y).sum(), 2))
k = 2; y = s["vals"][qn, k].astype(float); e = np.abs(P5[k] - y) / np.abs(y); print("sxx rel err quantiles", np.round(np.quantile(e, [.1, .25, .5, .75, .9]), 4), "|y| q", np.round(np.quantile(np.abs(y), [.1, .5, .9, .99]), 3))
np.savez("olbc_tmp.npz", x=x, qn=qn, nin=nin, idx=idx, dist=dist, y=y, p=P5[k], w0=W5[k][0], w1=W5[k][1], all=s["vals"][:, k], T=T[40, 4])
