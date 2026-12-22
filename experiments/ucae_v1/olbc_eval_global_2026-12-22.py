"""Test-set reconstruction error on Ariadne's OLBC benchmark, with Ariadne's metric (ariadne/joint/metrics.py):
per field, rel-L1 % = 100 sum|x_hat - x| / sum|x| pooled over the items and nodes of the set, physical units;
mean = average over the 5 fields. Invalid (item, field) pairs (non-finite stress, rubber) are left out.

Two decoded scales: 'input' = the channel's own RMS s_k (5 numbers per sample, stored with the latent) and
'decoded' = the scale head's estimate (nothing stored besides the latent).

  python olbc_eval.py --run runs/olbc_full --olbc <folder of olbc_m*.h5>
"""
import argparse, json, os, time
import numpy as np
import torch

import data as D
import h5data, olbc
from data import collate
from model import UCAE

SAVE = {"olbc_lin": {0: "m1_test0", 256: "m2_test0"}, "olbc_rub": {0: "m3_test0"}}


def sums():
    return dict(l1e=0.0, l1t=0.0, l2e=0.0, l2t=0.0)


def add(d, p, t):
    e = p - t
    d["l1e"] += float(np.abs(e).sum()); d["l1t"] += float(np.abs(t).sum())
    d["l2e"] += float((e * e).sum()); d["l2t"] += float((t * t).sum())


@torch.no_grad()
def run(model, data, out_dir, chunk=16384, seed=1):
    model.eval()
    rng = np.random.default_rng(seed)
    res = {}
    for name, items in data.ds.items():
        acc = {sc: {f: sums() for f in olbc.FIELDS} for sc in ("input", "decoded")}
        per_item = []
        t0 = time.time()
        for j in range(len(items)):
            s = items[j]
            N = len(s["coords"])
            it = data.item(rng, s, recon=True, nodes_in=np.arange(N), nq=0, p_name=0.0)
            b = collate([it])
            with torch.autocast("cuda", dtype=torch.float16):
                h = model.encode(b)
                z, mask = model.memory(h, b)
            if mask is not None and bool(mask.all()):
                mask = None
            pred = np.full((5, N), np.nan)
            e_item = []
            for k in np.where(it["enc_tag"])[0]:
                vh = []
                for c0 in range(0, N, chunk):
                    b["qx"] = torch.from_numpy(it["x"][c0:c0 + chunk])[None].cuda()
                    b["qk"] = torch.full((1, b["qx"].shape[1]), int(k), device="cuda")
                    with torch.autocast("cuda", dtype=torch.float16):
                        v, ls = model.decode(z, b, mask)
                    vh.append(v.float()[0].cpu().numpy())
                vh = np.concatenate(vh).astype(np.float64)
                y = s["vals"][:, k].astype(np.float64)
                f = olbc.FIELDS[k]
                p_in = 10.0 ** float(it["log_s"][k]) * np.sinh(vh)
                p_dec = 10.0 ** float(ls.float()[0, k]) * np.sinh(vh)
                add(acc["input"][f], p_in, y)
                add(acc["decoded"][f], p_dec, y)
                pred[k] = p_in
                e_item.append(100 * np.abs(p_in - y).sum() / max(np.abs(y).sum(), 1e-300))
            per_item.append(float(np.mean(e_item)))
            if j in SAVE.get(name, {}):
                np.savez_compressed(os.path.join(out_dir, f"recon_{SAVE[name][j]}.npz"), coords=s["coords"][:, :2],
                                    true=s["vals"].T, pred=pred, fields=np.array(olbc.FIELDS))
        out = {}
        for sc, a in acc.items():
            r1 = {f: 100 * d["l1e"] / d["l1t"] for f, d in a.items() if d["l1t"] > 0}
            r2 = {f: 100 * float(np.sqrt(d["l2e"] / d["l2t"])) for f, d in a.items() if d["l2t"] > 0}
            out[sc] = dict(per_field_relL1=r1, per_field_relL2=r2, mean_relL1=float(np.mean(list(r1.values()))),
                           mean_relL2=float(np.mean(list(r2.values()))),
                           pooled_relL1=100 * sum(d["l1e"] for d in a.values()) / sum(d["l1t"] for d in a.values()))
        out["n_items"] = len(items)
        out["per_item_mean_relL1_median"] = float(np.median(per_item))
        out["seconds"] = time.time() - t0
        res[name] = out
        print(f"{name}: mean rel-L1 {out['input']['mean_relL1']:.3f} % (input scale), "
              f"{out['decoded']['mean_relL1']:.3f} % (decoded scale), n={len(items)}, {out['seconds']:.0f}s", flush=True)
        print("   per field (input scale):", {f: round(v, 3) for f, v in out["input"]["per_field_relL1"].items()}, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--olbc", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="model.pt")
    a = ap.parse_args()
    args = json.load(open(os.path.join(a.run, "args.json")))
    D.UNK = len(h5data.VOCAB)
    model = UCAE(len(h5data.VOCAB), use_proc=not args.get("no_proc", False), n_states=h5data.N_STATES,
                 bottleneck=args.get("bottleneck", 0)).cuda()
    model.load_state_dict(torch.load(os.path.join(a.run, a.ckpt), map_location="cuda"))
    data = olbc.OLBCData(a.olbc, a.split)
    N = len(next(iter(data.ds.values()))[0]["coords"])
    r = args.get("bottleneck", 0)
    res = run(model, data, a.run)
    res["latent"] = dict(per_node=r if r else model.d, floats_per_sample=(r if r else model.d) * N + 5, nodes=N,
                         params=sum(p.numel() for p in model.parameters()))
    json.dump(res, open(os.path.join(a.run, f"olbc_{a.split}.json"), "w"), indent=1)
    print(json.dumps(res["latent"]))


if __name__ == "__main__":
    main()
