"""Summarize local evidence. Deterministic storage controls, no trained inference."""
from pathlib import Path
import sys, json, re
import numpy as np
sys.dont_write_bytecode = True
OUT = Path(__file__).resolve().parent
SRC = OUT.parents[1] / "experiments" / "ucae_v1"
sys.path.insert(0, str(SRC))
import olbc

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def pct(r):
    return {**dict(zip(olbc.FIELDS, r.tolist())), "mean":float(r.mean())}

def summaries():
    out = {}
    for label in ["eval_final","eval_full_enc_unk","eval_full_both_unk","eval_full_offnode0.5"]:
        d = read(SRC/"runs/recon_h5_v3"/(label+".json"))
        r = [v for channels in d.values() for v in channels.values() if v["n"]]
        out[label] = dict(n=len(r), given_scale_pct=100*float(np.median([v["rel_l2_oracle_scale"] for v in r])),
                          estimated_scale_pct=100*float(np.median([v["rel_l2"] for v in r])))
    return out

def traces():
    hist = []
    for run in ["olbc_k8","olbc_k8s"]:
        txt = (SRC/"runs"/run/"log.txt").read_text(encoding="utf-8")
        hist.append({int(i): [float(x),float(y)] for i,x,y in
                     re.findall(r"^step (\d+) loss_v (\S+) loss_logs (\S+)", txt, re.M)})
    steps = sorted(set(hist[0]) & set(hist[1]))
    return {"order":"loss_v, loss_logs. Each entry averages 200 updates.",
            "at_steps":{i:dict(k8=hist[0][i], k8s=hist[1][i]) for i in steps}}

def controls():
    a = read(SRC/"runs/olbc_k8/args.json")
    ds = olbc.OLBCData(a["olbc"],"test")
    out = {}
    for name, items in ds.ds.items():
        acc = {m:np.zeros((3,5)) for m in ["asinh_fp16", "asinh_int8"]}
        den = np.zeros((3,5))
        counts = np.zeros(5, int)
        for j in range(len(items)):
            v = items[j]["vals"].astype(np.float64)
            good = np.isfinite(v).all(0)
            counts += good
            v[:,~good] = 0
            s = np.abs(v).mean(0).astype(np.float32).astype(float)
            s[s==0] = 1.
            z = np.arcsinh(v/s)
            z16 = z.astype(np.float16).astype(float)
            delta = (abs(z).max(0)/127).astype(np.float32).astype(float)
            delta[delta==0] = 1.
            z8 = np.clip(np.rint(z/delta), -127, 127).astype(np.int8).astype(float)*delta
            top = abs(v) >= np.quantile(abs(v), .99, axis=0)
            def parts(t):
                return np.stack([abs(t).sum(0), (t*t).sum(0), (abs(t)*top).sum(0)])
            den += parts(v)
            for method, zp in [("asinh_fp16",z16), ("asinh_int8",z8)]:
                p = s*np.sinh(zp)
                acc[method] += parts(p-v)
        results = {}
        for method, b in acc.items():
            l1,l2,top1 = b / den
            results[method] = dict(l1=pct(l1*100), l2=pct(np.sqrt(l2)*100), top1_l1=pct(top1*100))
        out[name] = dict(n=len(items), valid_fields=counts.tolist(), **results)
    return out

if __name__ == "__main__":
    r = dict(h5=summaries(), on_node=controls(), training=traces())
    print(r["h5"])
    for k,v in r["on_node"].items():
        print(k, v)
    print(list(r["training"]["at_steps"].items())[-1])
    (OUT/"controls.json").write_text(json.dumps(r, indent=2, allow_nan=False), encoding="utf-8")
