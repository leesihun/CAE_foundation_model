"""CPU diagnostics only. Replay olbc_eval.run's randomness including item_recon.
No checkpoint reads, training, GPU work, or writes to the experiment folders.
Run from anywhere using python -B matched_masks.py
"""
from pathlib import Path
import os, sys, json, hashlib
for v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[v] = "1"
sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
SRC = OUT.parents[1] / "experiments" / "ucae_v1"
sys.path.insert(0, str(SRC))
import numpy as np
import scipy
from scipy.spatial import cKDTree
from scipy.interpolate import LinearNDInterpolator
import olbc

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def pct(x):
    return {**dict(zip(olbc.FIELDS, x.tolist())), "mean": float(np.mean(x))}

def local_linear(x, q, ids, dist, vals):
    # Weighted affine least squares in centered, radius-normalized coordinates.
    # Use inverse-square weights, with a convex fallback if ill-conditioned.
    z = (x[ids] - q[:, None]) / dist[:, -1:, None]
    A = np.concatenate([np.ones_like(z[:, :, :1]), z], axis=-1)
    w = (dist[:, :1] / dist)**2
    w /= w.sum(axis=1, keepdims=True)
    ATW = (A*w[:, :, None]).transpose(0, 2, 1)
    G = ATW @ A
    ok = np.linalg.det(G) > 1.e-10
    coeff = w.copy()
    coeff[ok] = np.linalg.solve(G[ok], ATW[ok])[:, 0, :]
    large = np.abs(coeff).sum(axis=1) > 3
    coeff[large] = w[large]
    y = np.einsum("qk,qkf->qf", coeff, vals[ids])
    return y, int((~ok | large).sum())

def main():
    path = SRC / "runs" / "olbc_k8"
    args = read(path / "args.json")
    old = read(path / "olbc_test_off50.json")
    olbc.set_scale(args['scale'])
    ds = olbc.OLBCData(args["olbc"], "test")
    rng = np.random.default_rng(1)
    previous = np.random.default_rng(1)
    out = dict(seed=1, numpy=np.__version__, scipy=scipy.__version__, offnode=.5,
               methods=["nearest","linear","linear_asinh","affine8"], split="test",
               sources={f:hashlib.sha256((SRC / f).read_bytes()).hexdigest()
                        for f in ["data.py","olbc.py","olbc_eval.py","olbc_interp_baseline.py"]})
    for name, items in ds.ds.items():
        assert len(items) == old[name]["n_items"]
        err = {m: np.zeros((3, 5)) for m in out["methods"]}
        mass = np.zeros((3, 5))
        entries, same, fallbacks, overlaps, h = [], 0, 0, [], hashlib.sha256()
        valid = np.zeros(5, int)
        for j in range(len(items)):
            s = items[j]
            n = len(s["coords"])
            perm = rng.permutation(n)
            q, i = np.sort(perm[:n//2]), np.sort(perm[n//2:])
            # Same RNG object and call sequence as olbc_eval.py:41-58.
            it = ds.item(rng, s, recon=True, nodes_in=i, nq=0, p_name=0.0)
            assert np.array_equal(i, it["idx_in"]) and not np.intersect1d(i,q).size
            alt = np.sort(previous.permutation(n)[:n//2])
            same += int(np.array_equal(q, alt))
            overlaps.append(np.intersect1d(q, alt).size / len(q))
            h.update(q.astype("<i4").tobytes())
            pts = s["coords"][:, :2].astype(float)
            x, xq = pts[i], pts[q]
            v = s["vals"].astype(float)
            good = np.isfinite(v).all(0)
            assert np.array_equal(good, it["enc_tag"])
            valid += good
            v[:, ~good] = 0
            y, t = v[i], v[q]
            sc = np.mean(np.abs(y), axis=0)
            sc[sc == 0] = 1.
            dt, ix = cKDTree(x).query(xq, k=8)
            near = y[ix[:, 0]]
            # Share one triangulation across all channels and both transforms.
            pred = LinearNDInterpolator(x, np.column_stack([y, np.arcsinh(y/sc)]))(xq)
            lin = np.where(np.isfinite(pred[:, :5]), pred[:, :5], near)
            tr = np.where(np.isfinite(pred[:, 5:]), np.sinh(pred[:, 5:])*sc, near)
            ml, nf = local_linear(x, xq, ix, dt, y)
            fallbacks += nf
            top = abs(t) >= np.quantile(abs(t), .99, axis=0)
            def sums(z):
                return np.stack([abs(z).sum(0), (z*z).sum(0), (abs(z)*top).sum(0)])
            mass += sums(t)
            for m, p in zip(err, (near, lin, tr, ml)):
                assert np.isfinite(p).all()
                err[m] += sums(p-t)
            entries.append(np.stack([abs(t).max(0)**2, (t*t).sum(0), abs(t).sum(0), abs(t).max(0)]))
            if (j+1)%128 == 0:
                print(name, j+1, flush=True)
        a = np.array(entries)
        r = dict(n=len(items), valid_fields=valid.tolist(), mask_sha256=h.hexdigest(),
                 old_mask_matches=same, old_mask_overlap_mean=float(np.mean(overlaps)),
                 affine8_fallback_fraction=fallbacks / (len(items)*len(q)),
                 top_node_pct_of_squared_truth=pct(100*a[:,0].sum(0)/mass[1]),
                 largest_item_pct_of_squared_truth=pct(100*a[:,1].max(0)/mass[1]),
                 largest_node_pct_of_squared_truth=pct(100*a[:,0].max(0)/mass[1]),
                 largest_node_pct_of_abs_truth=pct(100*a[:,3].max(0)/mass[0]))
        for m, num in err.items():
            ratios = num/mass
            r[m] = dict(l1=pct(100*ratios[0]), l2=pct(100*np.sqrt(ratios[1])), top1_l1=pct(100*ratios[2]))
        r["k8_saved"] = {k:pct(np.array([old[name][key][met][f] for f in olbc.FIELDS]))
                         for k,key,met in [("l1","input","per_field_relL1"),("l2","input","per_field_relL2"),
                                           ("top1_l1","top1","per_field_relL1")]}
        out[name] = r
        print(name, {m:round(r[m]["l1"]["mean"],5) for m in out["methods"]+["k8_saved"]}, flush=True)
    (OUT / "matched_masks.json").write_text(json.dumps(out, indent=2, allow_nan=False),encoding="utf-8")

if __name__ == "__main__":
    main()
