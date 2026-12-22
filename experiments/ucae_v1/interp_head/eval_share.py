"""How far do the read-outs at nodes that were not encoded hold when more nodes are hidden, or a whole region?
The heads were trained with 30-90 % of the nodes encoded, drawn at random.
  rand50 rand25 rand10 rand05   that share of the nodes is encoded, drawn at random; the queries are the hidden nodes
  hole10 hole25                 a connected region is hidden: the 10 % | 25 % of the nodes nearest to a random node; all others are encoded
lim_* = level rule for channels with few levels, for the others the result is kept in the range of the neighbours' values, extended by half of it.
Read-outs (names as in eval_untrained.py): direct = node decoder at the query, nearest, deg2 = polynomial, mix = interpolating decoder,
snap_* = with the level rule, true_deg2 = polynomial through the true values, node = node decoder at the encoded nodes.
With UCAE_VAR=1 (settings rand50, rand05, hole10, hole25 only) also read-outs that may help inside a hidden region, none of them trained:
clip_* = result kept in the range of the neighbours' values, extended by half of it on both sides; oct_* = neighbours from all directions,
the 3 nearest of each octant around the query: oct_deg1 = clipped polynomial of degree 1, oct_idw = inverse squared distance weights.
If the head run also holds a head "region_k24_dir" (region.py), its read-out is added as region | snap_region.
usage: python eval_share.py <base run> <head run> <set> <n_items> <all|own> <out.json>      set: ex1 ... ex10, olbc_lin, olbc_rub
Every setting sees the same items; rel-L1 % is pooled over the items per channel (as everywhere), and the median over items is kept too."""
import json, os, sys, time
import numpy as np, torch
import data as D, h5data, train_head as T
from data import collate
from head import knn_ch, fit_operator
from h5data import VOCAB, STATE_TXT

LEV, QMAX = 8, 10000
SETTINGS = [("rand50", "rand", .5), ("rand25", "rand", .25), ("rand10", "rand", .1), ("rand05", "rand", .05), ("hole10", "hole", .9), ("hole25", "hole", .75)]


VAR = os.environ.get("UCAE_VAR") == "1"


def clip(p, y, ok):
    """p limited to [lo - m, hi + m] of the neighbour values y, m = half of their range"""
    lo = torch.where(ok, y, torch.full_like(y, float("inf"))).amin(1); hi = torch.where(ok, y, torch.full_like(y, -float("inf"))).amax(1); g = 0.5 * (hi - lo)
    return torch.minimum(torch.maximum(p, lo - g), hi + g)


def octants(qx, x, has, k=3, budget=2 ** 25):
    """the k nearest nodes with the channel (has) in each octant around every query -> idx (Q, 8k), dist, inf where there are fewer"""
    I, E = [], []; step = max(1, budget // len(x)); k = min(k, len(x))
    for a in range(0, len(qx), step):
        r = x[None] - qx[a:a + step, None]; d = (r ** 2).sum(-1).masked_fill(~has[None], float("inf")); o = ((r > 0) * torch.tensor([1, 2, 4], device=x.device)).sum(-1)
        t = [d.masked_fill(o != c, float("inf")).topk(k, dim=-1, largest=False) for c in range(8)]
        d, i = torch.cat([v.values for v in t], -1).sqrt(), torch.cat([v.indices for v in t], -1); s = d.argsort(-1)
        I.append(i.gather(1, s)); E.append(d.gather(1, s))
    return torch.cat(I), torch.cat(E)


def split(x, kind, keep, seed):
    """sorted indices (encoded, hidden); x = normalised coordinates"""
    N = len(x); c = int(round(keep * N)); r = np.random.default_rng(seed)
    if kind == "rand":                                                # rand50 = the split of eval_untrained.py
        perm = r.permutation(N); return np.sort(perm[N - c:]), np.sort(perm[:N - c])
    d = np.linalg.norm(x - x[r.integers(N)], axis=1); o = np.argsort(d, kind="stable")
    return np.sort(o[N - c:]), np.sort(o[:N - c])


@torch.no_grad()
def main():
    run, hrun, S, n_max, mode, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]
    torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(float(os.environ.get("UCAE_FRAC", "0.45"))); dev = "cuda"
    m, ar = T.load_base(run, dev)
    ha = json.load(open(os.path.join(hrun, "args.json"))); hd = T.parse_head("mix_k24_dir", ha["d"], m.d).to(dev)
    sd = torch.load(os.path.join(hrun, "head.pt"), map_location=dev); hd.load_state_dict(sd["mix_k24_dir"]); hd.eval(); hr = None
    if "region_k24_dir" in sd:
        import region
        hr = region.RegionHead(d=ha["d"]).to(dev); hr.load_state_dict(sd["region_k24_dir"]); hr.eval()
    if S.startswith("olbc"):
        import olbc
        da = olbc.OLBCData(os.environ["UCAE_OLBC"], "test", (S,))
    else:
        da = h5data.H5Data([S], "infer", os.environ.get("UCAE_H5", "C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/dataset/deterministic/"))
    da.unk = D.UNK; items = da.ds[S]; R = {s[0]: {} for s in SETTINGS}; t0 = time.time()
    sel = np.arange(len(items)) if n_max >= len(items) else np.unique(np.linspace(0, len(items) - 1, n_max).round().astype(int))
    for j in sel:
        s = items[int(j)]; xn = D.normalise(s["coords"])[0].astype(np.float32); x = torch.from_numpy(xn).to(dev)
        own = mode == "own" and "body" in s; lab = torch.from_numpy(s["body"]).to(dev) if own else None
        for name, kind, keep in [q for q in SETTINGS if not VAR or q[0] in ("rand50", "rand05", "hole10", "hole25")]:
            kept, held = split(xn, kind, keep, [1, int(j)]); A = R[name]
            if len(held) > QMAX:
                held = np.sort(np.random.default_rng([1, int(j), 1]).choice(held, QMAX, replace=False))
            it = da.item(np.random.default_rng([1, int(j), 2]), s, recon=True, nodes_in=kept, nq=0, p_name=0.0); b = collate([it], dev); xk = b["x"]
            with torch.autocast("cuda", dtype=torch.float16):
                h = torch.cat([m.encode(dict(b, x=xk[:, a:a + 32768], node_valid=b["node_valid"][:, a:a + 32768], vals=b["vals"][:, a:a + 32768],
                                             bmask=b["bmask"][:, a:a + 32768])) for a in range(0, len(kept), 32768)], 1)

            def dec(qx, k):
                o = []
                for a in range(0, len(qx), 16384):
                    b2 = dict(b, qx=qx[None, a:a + 16384], qk=torch.full((1, len(qx[a:a + 16384])), int(k), device=dev))
                    with torch.autocast("cuda", dtype=torch.float16):
                        o.append(m.decode(h, b2, None)[0].float()[0])
                return torch.sinh(torch.cat(o).clamp(-20, 20))
            lbl = lambda q: {} if lab is None else dict(qb=lab[q][None], xb=lab[kept][None], least=T.MIN_NODES)
            for k in np.where(it["enc_tag"])[0]:
                yt = s["vals"][:, k].astype(np.float64) / 10.0 ** float(it["log_s"][k]); q = held[np.isfinite(yt[held])]; bk = b["bmask"][0, :, k]
                if len(q) == 0 or not np.any(yt[q]) or int(bk.sum()) < T.MIN_NODES:
                    continue
                tab = torch.zeros(len(kept), device=dev); tab[bk] = dec(xk[0][bk], k)
                ytk = torch.from_numpy(np.nan_to_num(yt[kept]).astype(np.float32)).to(dev)
                lev = torch.unique(ytk[bk]); few = len(lev) <= LEV; tabs = tab.clone()
                if few:
                    tabs[bk] = lev[(tab[bk][:, None] - lev[None]).abs().argmin(1)]
                yd = dec(x[q], k); parts = {}
                for a in range(0, len(q), 8192):
                    qi = q[a:a + 8192]; qx = x[qi]; yq = yd[a:a + 8192]
                    ix, ds = knn_ch(qx[None], torch.full((1, len(qx)), int(k), device=dev), xk, b["bmask"], 24, **lbl(qi)); ix, ds = ix[0], ds[0]
                    rel = xk[0][ix] - qx[:, None]; deg2 = lambda y, me: hd(rel, ds, y, base=True, memo=me)[:, 2]

                    def fits(y):
                        me = {}; return {"nearest": y[:, 0], "deg2": deg2(y, me), "mix": hd(rel, ds, y, None, None, yq, memo=me)}
                    P = {"direct": yq, **fits(tab[ix]), "true_deg2": deg2(ytk[ix], {})}
                    if few:
                        ys = tabs[ix]; ref = torch.where(torch.isfinite(ds), ys, torch.full_like(ys, float("inf")))
                        P.update({"snap_" + f: ref.gather(1, (p[:, None] - ref).abs().argmin(1, keepdim=True))[:, 0] for f, p in fits(ys).items()})
                    else:
                        P.update({"snap_" + f: P[f] for f in ("nearest", "deg2", "mix")})
                    okn = torch.isfinite(ds)                          # level rule for few levels, otherwise the range limit
                    P.update({"lim_" + f: P["snap_" + f] if few else clip(P[f], torch.where(okn, tab[ix], torch.zeros_like(ds)), okn) for f in ("deg2", "mix")})
                    if hr is not None:
                        i2, d2 = region.knn_both(qx[None], torch.full((1, len(qx)), int(k), device=dev), xk, b["bmask"], hr.k, **lbl(qi)); i2, d2 = i2[0], d2[0]
                        r2 = xk[0][i2] - qx[:, None]; P["region"] = P["snap_region"] = hr(r2, d2, tab[i2], y_dir=yq)
                        if few:
                            ys = tabs[i2]; ref = torch.where(torch.isfinite(d2), ys, torch.full_like(ys, float("inf"))); p = hr(r2, d2, ys, y_dir=yq)
                            P["snap_region"] = ref.gather(1, (p[:, None] - ref).abs().argmin(1, keepdim=True))[:, 0]
                    if VAR:
                        ok = torch.isfinite(ds); y = tab[ix]; c4 = hd(rel, ds, y, base=True)
                        P.update(clip_deg1=clip(c4[:, 0], y, ok), clip_deg2=clip(c4[:, 2], y, ok), clip_mix=clip(P["mix"], y, ok))
                        io, do = octants(qx, xk[0], bk); ok = torch.isfinite(do); y = torch.where(ok, tab[io], torch.zeros_like(do)); ro = xk[0][io] - qx[:, None]
                        w = fit_operator(ro, do, 1)[1]; c0 = y[:, :1]; P["oct_deg1"] = clip(((y - c0) * ok * w).sum(-1) + c0[:, 0], y, ok)
                        w = ok / (torch.where(ok, do, torch.ones_like(do)) ** 2 + 1e-12); P["oct_idw"] = (w * y).sum(-1) / w.sum(-1)
                    for f, p in P.items():
                        parts.setdefault(f, []).append(p)
                key = VOCAB[s["names"][k]] + STATE_TXT[int(s["states"][k])]; sc = 10.0 ** float(it["log_s"][k]); d = A.setdefault(key, {})
                tn = ytk[bk].double().cpu().numpy()
                for f, p, tq in [(f, torch.cat(v), yt[q]) for f, v in parts.items()] + [("node", tab[bk], tn)]:
                    er = p.double().cpu().numpy() - tq
                    d.setdefault(f, []).append((sc * float(np.abs(er).sum()), sc * float(np.abs(tq).sum())))
        print(f"item {j} of {S} N={len(xn)} {time.time() - t0:.0f}s", flush=True)
    R = {n: A for n, A in R.items() if A}
    res = {n: {key: {f: dict(l1=100 * sum(v[0] for v in vs) / sum(v[1] for v in vs), med=float(100 * np.median([v[0] / max(v[1], 1e-300) for v in vs])))
                     for f, vs in d.items()} | {"n": len(d["direct"])} for key, d in A.items()} for n, A in R.items()}
    json.dump({S: res}, open(out, "w"), indent=1)
    fs = ("direct", "nearest", "deg2", "mix", "snap_deg2", "snap_mix", "lim_deg2", "lim_mix", "true_deg2", "node") + (("clip_deg1", "clip_deg2", "clip_mix", "oct_deg1", "oct_idw") if VAR else ()) + (("region", "snap_region") if hr is not None else ())
    print(f"{S} {mode}, {len(sel)} items: mean over channels of rel-L1 %\n{'':8s}" + "".join(f"{f:>11s}" for f in fs))
    for n, r in res.items():
        print(f"{n:8s}" + "".join(f"{np.mean([v[f]['l1'] for v in r.values()]):11.3f}" for f in fs), flush=True)


if __name__ == "__main__":
    main()
