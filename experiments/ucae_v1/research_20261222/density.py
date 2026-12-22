"""Same 1,024 query nodes per item, different share of encoded nodes: does the node decoder of run 3 suffer from the density shift?
python density.py <run> <olbc folder> <set> <n items> <threads> <out.json>"""
import sys, json, time, numpy as np, torch
sys.path.insert(0, r"C:/Users/Lee/Desktop/Huni/Foundation_model/experiments/ucae_v1/interp_head"); sys.path.insert(0, r"C:/Users/Lee/Desktop/Huni/Foundation_model/experiments/ucae_v1/research_20261222")
import olbc, data as D, interp_lib as L
from data import collate
from train_head import load_base
torch.set_num_threads(int(sys.argv[5])); torch.set_grad_enabled(False)
m, ar = load_base(sys.argv[1], "cpu"); data = olbc.OLBCData(sys.argv[2], "test", (sys.argv[3],)); data.unk = D.UNK
S = data.ds[sys.argv[3]]; sel = np.unique(np.linspace(0, len(S)-1, int(sys.argv[4])).round().astype(int)); A = {}; t0 = time.time()
for j in sel:
    s = S[int(j)]; N = len(s["coords"]); p = np.random.default_rng([11, int(j)]).permutation(N); q, rest = np.sort(p[:256]), p[256:]
    x = D.normalise(s["coords"])[0].astype(np.float32); X = np.c_[s["coords"][:, :2].astype(float), np.zeros(N)]; v = s["vals"].astype(np.float64)
    for hid in (0.017, 0.10, 0.25, 0.50, 0.75):
        kept = np.sort(rest[:N - max(256, int(round(hid * N)))]); it = data.item(np.random.default_rng([5, int(j)]), s, recon=True, nodes_in=kept, nq=0, p_name=0.0)
        ks = np.where(it["enc_tag"])[0]; b = collate([it], "cpu"); h = m.encode(b)
        b2 = dict(b, qx=torch.from_numpy(np.tile(x[q], (len(ks), 1)))[None], qk=torch.from_numpy(np.repeat(ks, len(q)))[None])
        o = torch.sinh(m.decode(h, b2, None)[0].float()[0].clamp(-20, 20)).numpy().reshape(len(ks), -1).astype(np.float64)
        P = L.predict(X[kept], v[kept][:, ks], X[q], factors=(1.0,), loo=False)
        for c, k in enumerate(ks):
            t = v[q, k]; sc = 10.0 ** float(it["log_s"][k])
            for n, z in {"decoder": o[c] * sc, "nearest": P["nearest"][:, c], "raw1_k16": P["raw1_k16"][:, c], "as1_1_k16": P["as1_1_k16"][:, c]}.items():
                a = A.setdefault(f"{hid}", {}).setdefault(n, np.zeros((5, 2))); a[k] += (np.abs(z - t).sum(), np.abs(t).sum())
res = {h: {n: (100 * a[:, 0] / a[:, 1]).tolist() for n, a in r.items()} for h, r in A.items()}
json.dump(res, open(sys.argv[6], "w"), indent=1); print(sys.argv[3], len(sel), "items", f"{time.time()-t0:.0f}s")
for h, r in res.items(): print(f"hidden {h:6s}", {n: round(float(np.mean(e)), 3) for n, e in r.items()}, "decoder per channel", np.round(r["decoder"], 2))
