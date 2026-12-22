"""Decode a trained run at the kept and at the withheld nodes (CPU), shared split: default_rng([1, j]).permutation(N),
first half withheld. python hyb_decode.py <code dir> <run dir> <olbc dir> <split> <olbc_lin|olbc_rub> <n items> <out.npz>"""
import sys, os, json, time
import numpy as np, torch
sys.path.insert(0, sys.argv[1])
import data as D, h5data, olbc
from data import collate
from model import UCAE
run, folder, split, name, n, out = sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6]), sys.argv[7]
torch.set_num_threads(4)
a = json.load(open(os.path.join(run, "args.json")))
olbc.set_scale(a.get("scale", "rms")); D.UNK = len(h5data.VOCAB)
m = UCAE(len(h5data.VOCAB), use_proc=False, n_states=h5data.N_STATES, knn_k=a["knn"], sfeat=a["sfeat"], spath=a.get("spath", False))
m.load_state_dict(torch.load(os.path.join(run, "model.pt"), map_location="cpu")); m.eval()
data = olbc.OLBCData(folder, split); items = data.ds[name]
J = np.unique(np.linspace(0, len(items) - 1, n).round().astype(int))[::2]
rng = np.random.default_rng(0)
R = dict(j=J, kept=[], held=[], y_kept=[], y_held=[], p_kept=[], p_held=[], s=[])
t0 = time.time()
with torch.no_grad():
    for j in J:
        s = items[int(j)]; N = len(s["coords"])
        perm = np.random.default_rng([1, int(j)]).permutation(N); held, kept = np.sort(perm[:N // 2]), np.sort(perm[N // 2:])
        xh = D.normalise(s["coords"])[0].astype(np.float32)
        it = data.item(rng, s, recon=True, nodes_in=kept, nq=0, p_name=0.0)
        b = collate([it], device="cpu")
        h = m.encode(b); z, mask = m.memory(h, b)
        res = []
        for nodes in (kept, held):
            P = np.full((len(nodes), 5), np.nan)
            for k in np.where(it["enc_tag"])[0]:
                vh = []
                for c in range(0, len(nodes), 4096):
                    b["qx"] = torch.from_numpy(xh[nodes[c:c + 4096]])[None]
                    b["qk"] = torch.full((1, b["qx"].shape[1]), int(k))
                    vh.append(m.decode(z, b, None)[0][0].numpy())
                P[:, k] = 10.0 ** float(it["log_s"][k]) * np.sinh(np.concatenate(vh).astype(np.float64))
            res.append(P)
        R["kept"].append(kept); R["held"].append(held); R["s"].append(10.0 ** it["log_s"])
        R["y_kept"].append(s["vals"][kept]); R["y_held"].append(s["vals"][held]); R["p_kept"].append(res[0]); R["p_held"].append(res[1])
        if j == J[0]: print("first item", round(time.time() - t0, 1), "s", flush=True)
np.savez_compressed(out, coords=s["coords"][:, :2], **{k: np.asarray(v) for k, v in R.items()})
for w in ("kept", "held"):
    y, p = np.asarray(R["y_" + w], np.float64), np.asarray(R["p_" + w])
    e = 100 * np.nansum(np.abs(p - y), (0, 1)) / np.nansum(np.abs(np.where(np.isfinite(p), y, np.nan)), (0, 1))
    print(name, split, w, np.round(e, 3), "mean", round(e.mean(), 3), "items", len(J), f"{time.time()-t0:.0f}s", flush=True)
