"""Test-set reconstruction error on Ariadne's OLBC benchmark, with Ariadne's metric (ariadne/joint/metrics.py):
per field, rel-L1 % = 100 sum|x_hat - x| / sum|x| pooled over the items and nodes of the set, physical units;
mean = average over the 5 fields. Invalid (item, field) pairs (non-finite stress, rubber) are left out.

Two decoded scales: 'input' = the channel's own RMS s_k (5 numbers per sample, stored with the latent) and
'decoded' = the scale head's estimate (nothing stored besides the latent).

Also reported: rel-L2 per field, and the rel-L1 error over the 1 % of the nodes with the largest |value| of each
(item, field) ('top1': the peaks, which a pooled L1 error hardly sees).

  python olbc_eval.py --run runs/olbc_full --olbc <folder of olbc_m*.h5>
  python olbc_eval.py --run ... --olbc ... --offnode 0.5     # half of the nodes are left out of the input and queried
                                                              # (interpolation); writes olbc_<split>_off50.json
"""
import argparse, json, os, time
import numpy as np
import torch

import data as D
import h5data, olbc
from data import collate
from model import UCAE

FP32 = False                                                   # --fp32: inference without float16
SAVE = {"olbc_lin": {0: "m1_test0", 256: "m2_test0"}, "olbc_rub": {0: "m3_test0"}}


def sums():
    return dict(l1e=0.0, l1t=0.0, l2e=0.0, l2t=0.0)


def add(d, p, t):
    e = p - t
    d["l1e"] += float(np.abs(e).sum()); d["l1t"] += float(np.abs(t).sum())
    d["l2e"] += float((e * e).sum()); d["l2t"] += float((t * t).sum())


@torch.no_grad()
def run(model, data, out_dir, chunk=16384, seed=1, offnode=0.0, n_max=None):
    model.eval()
    rng = np.random.default_rng(seed)
    res = {}
    for name, items in data.ds.items():
        acc = {sc: {f: sums() for f in olbc.FIELDS} for sc in ("input", "decoded", "top1")}
        per_item = []
        t0 = time.time()
        n_items = len(items) if n_max is None else min(n_max, len(items))
        for j in range(n_items):
            s = items[j]
            N = len(s["coords"])
            if offnode > 0:                                    # the queried nodes are not in the input
                perm = rng.permutation(N)
                qn = np.sort(perm[:int(round(offnode * N))])
                nodes_in = np.sort(perm[int(round(offnode * N)):])
            else:
                qn = nodes_in = np.arange(N)
            xh = D.normalise(s["coords"])[0].astype(np.float32)
            it = data.item(rng, s, recon=True, nodes_in=nodes_in, nq=0, p_name=0.0)
            b = collate([it])
            with torch.autocast("cuda", dtype=torch.float16, enabled=not FP32):
                h = model.encode(b)
                z, mask = model.memory(h, b)
            if mask is not None and bool(mask.all()):
                mask = None
            pred = np.full((5, N), np.nan)
            e_item = []
            for k in np.where(it["enc_tag"])[0]:
                vh = []
                for c0 in range(0, len(qn), chunk):
                    b["qx"] = torch.from_numpy(xh[qn[c0:c0 + chunk]])[None].cuda()
                    b["qk"] = torch.full((1, b["qx"].shape[1]), int(k), device="cuda")
                    with torch.autocast("cuda", dtype=torch.float16, enabled=not FP32):
                        v, ls = model.decode(z, b, mask)
                    vh.append(v.float()[0].cpu().numpy())
                vh = np.concatenate(vh).astype(np.float64)
                y = s["vals"][qn, k].astype(np.float64)
                f = olbc.FIELDS[k]
                p_in = 10.0 ** float(it["log_s"][k]) * np.sinh(vh)
                p_dec = 10.0 ** float(ls.float()[0, k]) * np.sinh(vh)
                add(acc["input"][f], p_in, y)
                add(acc["decoded"][f], p_dec, y)
                top = np.abs(y) >= np.quantile(np.abs(y), 0.99)
                add(acc["top1"][f], p_in[top], y[top])
                pred[k, qn] = p_in
                e_item.append(100 * np.abs(p_in - y).sum() / max(np.abs(y).sum(), 1e-300))
            per_item.append(float(np.mean(e_item)))
            if j in SAVE.get(name, {}) and offnode == 0:
                np.savez_compressed(os.path.join(out_dir, f"recon_{SAVE[name][j]}.npz"), coords=s["coords"][:, :2],
                                    true=s["vals"].T, pred=pred, fields=np.array(olbc.FIELDS))
        out = {}
        for sc, a in acc.items():
            r1 = {f: 100 * d["l1e"] / d["l1t"] for f, d in a.items() if d["l1t"] > 0}
            r2 = {f: 100 * float(np.sqrt(d["l2e"] / d["l2t"])) for f, d in a.items() if d["l2t"] > 0}
            out[sc] = dict(per_field_relL1=r1, per_field_relL2=r2, mean_relL1=float(np.mean(list(r1.values()))),
                           mean_relL2=float(np.mean(list(r2.values()))),
                           pooled_relL1=100 * sum(d["l1e"] for d in a.values()) / sum(d["l1t"] for d in a.values()))
        out["n_items"] = n_items
        out["per_item_mean_relL1_median"] = float(np.median(per_item))
        out["seconds"] = time.time() - t0
        res[name] = out
        print(f"{name}: mean rel-L1 {out['input']['mean_relL1']:.3f} % (input scale), "
              f"{out['decoded']['mean_relL1']:.3f} % (decoded scale), rel-L2 {out['input']['mean_relL2']:.3f} %, "
              f"top-1% rel-L1 {out['top1']['mean_relL1']:.3f} %, n={n_items}, {out['seconds']:.0f}s", flush=True)
        print("   per field (input scale):", {f: round(v, 3) for f, v in out["input"]["per_field_relL1"].items()}, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--olbc", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--ckpt", default="model.pt")
    ap.add_argument("--offnode", type=float, default=0.0, help="share of the nodes left out of the input and queried")
    ap.add_argument("--n_max", type=int, default=None, help="first n items of each set only (quick check)")
    ap.add_argument("--tag", default="", help="suffix of the output json")
    ap.add_argument("--fp32", action="store_true", help="inference in float32 (checks the float16 noise)")
    a = ap.parse_args()
    global FP32
    FP32 = a.fp32
    args = json.load(open(os.path.join(a.run, "args.json")))
    olbc.set_scale(args.get("scale", "rms"))
    D.UNK = len(h5data.VOCAB)
    model = UCAE(len(h5data.VOCAB), use_proc=not args.get("no_proc", False), n_states=h5data.N_STATES,
                 bottleneck=args.get("bottleneck", 0), knn_k=args.get("knn", 0), sfeat=args.get("sfeat", False), bind=args.get("bind", False), spath=args.get("spath", False),
                 dec_layers=args.get("dec_layers", 2)).cuda()
    model.load_state_dict(torch.load(os.path.join(a.run, a.ckpt), map_location="cuda"))
    data = olbc.OLBCData(a.olbc, a.split)
    N = len(next(iter(data.ds.values()))[0]["coords"])
    r = args.get("bottleneck", 0)
    res = run(model, data, a.run, offnode=a.offnode, n_max=a.n_max)
    res["offnode"] = a.offnode
    res["latent"] = dict(per_node=r if r else model.d, floats_per_sample=(r if r else model.d) * N + 5, nodes=N,
                         params=sum(p.numel() for p in model.parameters()))
    suffix = (f"_off{int(round(100 * a.offnode))}" if a.offnode > 0 else "") + a.tag
    json.dump(res, open(os.path.join(a.run, f"olbc_{a.split}{suffix}.json"), "w"), indent=1)
    print(json.dumps(res["latent"]))


if __name__ == "__main__":
    main()
