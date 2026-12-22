"""Check the no-learning interpolation controls on OLBC validation (not the test set).
Three fixed seeds, never evaluate a trained model. Report absolute distances in the
coordinate units of the data for the training and the evaluation visibility patterns.
"""
from matched_masks import SRC, OUT, read, olbc, np, json, pct, cKDTree, LinearNDInterpolator, local_linear

def geometry(xy, n, rng):
    d = []
    for j in range(32):
        order = rng.permutation(len(xy))
        dist = cKDTree(xy[order[n:]]).query(xy[order[:n]], k=8)[0]
        d.append(dist[:,[0,7]])
    return dict(zip(["median","p95"],np.quantile(np.vstack(d), [.5,.95],axis=0).tolist()))

def run(ds, seed):
    rng = np.random.default_rng(seed)
    res = {}
    for name, items in ds.ds.items():
        nums = {m:np.zeros(5) for m in ["linear","linear_asinh","affine8","affine8_asinh"]}
        den, counts = np.zeros(5), np.zeros(5,int)
        for j in range(len(items)):
            s = items[j]
            n = len(s["coords"])
            idx = rng.permutation(n)
            q,i = np.sort(idx[:n//2]),np.sort(idx[n//2:])
            it = ds.item(rng,s,recon=True,nodes_in=i,nq=0,p_name=0.0)
            ok = it["enc_tag"]
            counts += ok
            pts = s["coords"][:,:2].astype(float)
            v = s["vals"].astype(float)
            v[:, ~ok] = 0
            y,t,x,xq = v[i],v[q],pts[i],pts[q]
            sc = abs(y).mean(0)
            sc[sc==0] = 1.
            vals = np.column_stack([y, np.arcsinh(y/sc)])
            dt,ix = cKDTree(x).query(xq,k=8)
            near = vals[ix[:,0]]
            tri = LinearNDInterpolator(x, vals)(xq)
            tri = np.where(np.isfinite(tri),tri,near)
            ls,_ = local_linear(x,xq,ix,dt,vals)
            den += abs(t).sum(0)
            for key, z in [("linear", tri), ("affine8", ls)]:
                nums[key] += abs(z[:,:5]-t).sum(0)
                nums[key+"_asinh"] += abs(sc*np.sinh(z[:,5:])-t).sum(0)
        res[name] = {key:pct(num/den*100) for key,num in nums.items()}
        res[name].update(n=len(items), valid_fields=counts.tolist())
        print(seed, name, {key:round(res[name][key]["mean"],5) for key in nums},flush=True)
    return res

if __name__=="__main__":
    a = read(SRC/"runs/olbc_k8/args.json")
    olbc.set_scale(a["scale"])
    ds = olbc.OLBCData(a["olbc"], "val")
    xy = ds.ds["olbc_lin"][0]["coords"][:,:2].astype(float)
    results = {"split":"val","seeds":{s:run(ds,s) for s in [1,2,3]},
               "distances_d1_d8":{n:geometry(xy,n,np.random.default_rng(4)) for n in [256,7537]}}
    (OUT/"validation.json").write_text(json.dumps(results,indent=2,allow_nan=False),encoding="utf-8")
