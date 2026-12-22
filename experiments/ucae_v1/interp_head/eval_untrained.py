"""Untrained read-outs at nodes that were not encoded, same items, nodes and decoded values as train_head.evaluate:
  deg1_k16, deg2_k24      polynomial fits with distance weights (control: must equal poly_* of result.json)
  nearest                 value of the nearest encoded node
  dd<deg>_t<t>_e<eps>     data-dependent moving least squares (Levin et al. 2025): weight / (eps + I_i)^t, I_i = mean absolute residual of an
                          unweighted linear fit through the 16 nearest encoded nodes of node i
  mix                     the trained interpolating decoder (head_mix_k24_dir), direct = node decoder at the query, node = at the encoded nodes
  snap_*                  level rule: where the encoded values of a channel take at most LEV values in this item (constant, label, part number;
                          a property of the values, found without the name), these levels are stored like the scale; the decoded neighbour
                          values are moved to the nearest level, and the result to the nearest level that occurs among the neighbours
  true_deg2_k24           the fit through the true values
  body = own: neighbours only from the body of the query node.
usage: python eval_untrained.py <base run> <head run> <set> <n_items> <all|own> <out.json> [fresh]
fresh: n_items validation items that the evaluation above never used, from other simulations where there are any (the two rules were chosen on
the items used above); without the data-dependent fits."""
import json, os, sys, time
import numpy as np, torch
import data as D, h5data, train_head as T
from data import collate
from head import knn_ch, poly, fit_operator
from h5data import VOCAB, STATE_TXT

run, hrun, S, n_max, mode, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]
LEV = 8
H5 = os.environ.get("UCAE_H5", "C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/dataset/deterministic/")
torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(float(os.environ.get("UCAE_FRAC", "0.45"))); dev = "cuda"
FRESH = sys.argv[7:] == ["fresh"]
DD = [(d, t, e) for d in (1, 2) for t in (2, 4) for e in (1e-3, 1e-2)] if mode == "all" and not FRESH else []     # the data-dependent fits are only compared with neighbours from all nodes


def wfit(rel, dist, y, deg, mul):
    """weighted least-squares value at the query; mul (M, k) multiplies the distance weights. Same scaling and ridge as fit_operator."""
    ok = torch.isfinite(dist); dd = torch.where(ok, dist, torch.zeros_like(dist)).double()
    r = dd.amax(-1, keepdim=True).clamp(min=1e-12)
    t = torch.where(ok[..., None], rel.double() / r[..., None], torch.zeros((), dtype=torch.float64, device=rel.device)); a = dd / r
    w = torch.exp(-(2 * a) ** 2) / (a ** 2 + 1e-6) * ok * mul.double(); w = w / w.amax(-1, keepdim=True).clamp(min=1e-300)
    n = ok.sum(-1)[:, None, None]; p = poly(t, deg)
    P = torch.cat([torch.ones_like(a)[..., None], p[..., 1:4] * (n >= 5), p[..., 4:] * (n >= 12)], -1)
    G = torch.einsum("qki,qk,qkj->qij", P, w, P); g = torch.diagonal(G, dim1=1, dim2=2)
    sc = (g + 1e-13 * g.sum(-1, keepdim=True) + 1e-300).rsqrt()
    G = G * sc[:, :, None] * sc[:, None] + 1e-10 * torch.eye(G.shape[-1], device=G.device, dtype=G.dtype)
    A = torch.cholesky_solve((P * w[..., None]).transpose(1, 2) * sc[..., None], torch.linalg.cholesky(G)) * sc[..., None]
    A0 = A[:, 0] + (1 - A[:, 0].sum(-1, keepdim=True)) * w / w.sum(-1, keepdim=True)
    c0 = y[:, :1].double(); return (((y.double() - c0) * ok * A0).sum(-1) + c0[:, 0]).float()


def indicator(rel, dist, y):
    """mean absolute residual of the unweighted linear fit through the neighbours of a node (the node itself included)"""
    ok = torch.isfinite(dist); r = torch.where(ok, dist, torch.zeros_like(dist)).amax(-1, keepdim=True).clamp(min=1e-12)
    t = torch.where(ok[..., None], rel / r[..., None], torch.zeros((), device=rel.device)).double()
    P = poly(t, 1) * ok[..., None]; G = P.transpose(1, 2) @ P; g = torch.diagonal(G, dim1=1, dim2=2)
    sc = (g + 1e-13 * g.sum(-1, keepdim=True) + 1e-300).rsqrt(); G = G * sc[:, :, None] * sc[:, None] + 1e-10 * torch.eye(4, device=G.device, dtype=G.dtype)
    c0 = y[:, :1].double(); yc = ((y.double() - c0) * ok)[..., None]
    c = torch.cholesky_solve((P.transpose(1, 2) @ yc) * sc[..., None], torch.linalg.cholesky(G)) * sc[..., None]
    return (((yc - P @ c)[..., 0]).abs() * ok).sum(-1) / ok.sum(-1).clamp(min=1)


@torch.no_grad()
def main():
    m, ar = T.load_base(run, dev); amp = True
    ha = json.load(open(os.path.join(hrun, "args.json"))); hd = T.parse_head("mix_k24_dir", ha["d"], m.d).to(dev)
    hd.load_state_dict(torch.load(os.path.join(hrun, "head.pt"), map_location=dev)["mix_k24_dir"]); hd.eval()
    da = h5data.H5Data([S], "infer", H5); da.unk = D.UNK; items = da.ds[S]
    sel = np.arange(len(items)) if n_max >= len(items) else np.unique(np.linspace(0, len(items) - 1, n_max).round().astype(int))
    if FRESH:
        sim = np.array([i[0] for i in items.pairs]) if hasattr(items, "pairs") else np.arange(len(items))          # simulation of every item
        rest = np.setdiff1d(np.arange(len(items)), sel); other = rest[~np.isin(sim[rest], sim[sel])]; r7 = np.random.default_rng(7)
        if len(np.unique(sim[other])) >= n_max:                                                                # one item per unused simulation
            sel = np.sort([r7.choice(other[sim[other] == u]) for u in r7.choice(np.unique(sim[other]), n_max, replace=False)])
        else:
            pool = other if len(other) >= n_max else rest
            sel = np.sort(r7.choice(pool, min(n_max, len(pool)), replace=False))
        print(f"fresh: {len(sel)} items of {len(np.unique(sim[sel]))} simulations, {np.isin(sim[sel], sim[other]).sum()} of them from simulations not used before", flush=True)
    rng = np.random.default_rng(1); A = {}; few = {}; t0 = time.time()
    for j in sel:
        s = items[int(j)]; N = len(s["coords"])
        perm = np.random.default_rng([1, int(j)]).permutation(N); c = int(round(0.5 * N)); held, kept = np.sort(perm[:c]), np.sort(perm[c:])
        if len(held) > 20000:
            held = np.sort(np.random.default_rng([1, int(j), 1]).choice(held, 20000, replace=False))
        it = da.item(rng, s, recon=True, nodes_in=kept, nq=0, p_name=0.0); b = collate([it], dev)
        x = torch.from_numpy(D.normalise(s["coords"])[0].astype(np.float32)).to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            h = torch.cat([m.encode(dict(b, x=b["x"][:, a:a + 32768], node_valid=b["node_valid"][:, a:a + 32768], vals=b["vals"][:, a:a + 32768],
                                         bmask=b["bmask"][:, a:a + 32768])) for a in range(0, len(kept), 32768)], 1)
        xk = b["x"]

        def dec(qx, k):
            o = []
            for a in range(0, len(qx), 16384):
                b2 = dict(b, qx=qx[None, a:a + 16384], qk=torch.full((1, len(qx[a:a + 16384])), int(k), device=dev))
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    o.append(m.decode(h, b2, None)[0].float()[0])
            return torch.sinh(torch.cat(o).clamp(-20, 20))
        own = mode == "own" and "body" in s
        lab = torch.from_numpy(s["body"]).to(dev) if own else None
        lbl = lambda q: {} if lab is None else dict(qb=lab[q][None], xb=lab[kept][None], least=T.MIN_NODES)
        for k in np.where(it["enc_tag"])[0]:
            yt = s["vals"][:, k].astype(np.float64) / 10.0 ** float(it["log_s"][k]); q = held[np.isfinite(yt[held])]; bk = b["bmask"][0, :, k]
            if len(q) == 0 or not np.any(yt[q]) or int(bk.sum()) < T.MIN_NODES:
                continue
            tab = torch.zeros(len(kept), device=dev); tab[bk] = dec(xk[0][bk], k)
            ytk = torch.from_numpy(np.nan_to_num(yt[kept]).astype(np.float32)).to(dev)
            lev = torch.unique(ytk[bk]); is_few = len(lev) <= LEV
            near = lambda v: lev[(v[:, None] - lev[None]).abs().argmin(1)]
            tabs = tab.clone()
            if is_few:
                tabs[bk] = near(tab[bk])
            I = torch.zeros(len(kept), device=dev); nb = torch.nonzero(bk)[:, 0]; yd = dec(x[q], k)
            for a in range(0, len(nb) if DD else 0, 8192):
                i = nb[a:a + 8192]; qx = xk[0][i]
                ix, ds = knn_ch(qx[None], torch.full((1, len(qx)), int(k), device=dev), xk, b["bmask"], 16, **lbl(kept[i.cpu().numpy()]))
                I[i] = indicator(xk[0][ix[0]] - qx[:, None], ds[0], tab[ix[0]]).float()
            parts = {}
            for a in range(0, len(q), 8192):
                qx = x[q[a:a + 8192]]; yq = yd[a:a + 8192]
                ix, ds = knn_ch(qx[None], torch.full((1, len(qx)), int(k), device=dev), xk, b["bmask"], 24, **lbl(q[a:a + 8192])); ix, ds = ix[0], ds[0]
                rel = xk[0][ix] - qx[:, None]; one = torch.ones_like(ds); y, ii = tab[ix], I[ix]
                fits = lambda y: {"nearest": y[:, 0], "deg1_k16": wfit(rel[:, :16], ds[:, :16], y[:, :16], 1, one[:, :16]), "deg2_k24": wfit(rel, ds, y, 2, one),
                                  "mix": hd(rel, ds, y, None, None, yq)}
                P = {"direct": yq, **fits(y), "true_deg2_k24": wfit(rel, ds, ytk[ix], 2, one)}
                for d, t, e in DD:
                    kk = 16 if d == 1 else 24; mul = 1 / (e + ii[:, :kk]) ** t
                    P[f"dd{d}_t{t}_e{e:g}"] = wfit(rel[:, :kk], ds[:, :kk], y[:, :kk], d, mul / mul.amax(-1, keepdim=True))
                if is_few:
                    ys = tabs[ix]; ref = torch.where(torch.isfinite(ds), ys, torch.full_like(ys, float("inf")))
                    P.update({"snap_" + f: ref.gather(1, (p[:, None] - ref).abs().argmin(1, keepdim=True))[:, 0] for f, p in fits(ys).items()})
                else:
                    P.update({"snap_" + f: P[f] for f in ("nearest", "deg1_k16", "deg2_k24", "mix")})
                for f, p in P.items():
                    parts.setdefault(f, []).append(p)
            key = VOCAB[s["names"][k]] + STATE_TXT[int(s["states"][k])]; sc = 10.0 ** float(it["log_s"][k]); tq = yt[q]; d = A.setdefault(key, {})
            few.setdefault(key, []).append(len(lev) if is_few else 0)
            tn = ytk[bk].double().cpu().numpy()
            for f, er, tq in [(f, torch.cat(v).double().cpu().numpy() - yt[q], tq) for f, v in parts.items()] + [(f, v[bk].double().cpu().numpy() - tn, tn) for f, v in (("node", tab), ("snap_node", tabs))]:
                d.setdefault(f, []).append((sc * np.abs(er).sum(), sc * np.abs(tq).sum(), np.linalg.norm(er) / max(np.linalg.norm(tq), 1e-30)))
        print(f"item {j} of {S} {time.time() - t0:.0f}s", flush=True)
    r = {key: {f: dict(l1=float(100 * sum(v[0] for v in vs) / sum(v[1] for v in vs)), l2=float(100 * np.mean([v[2] for v in vs]))) for f, vs in d.items()} |
         {"n": len(d["nearest"]), "levels": few[key]} for key, d in A.items()}
    json.dump({S: r}, open(out, "w"), indent=1)
    ms = [f for f in next(iter(r.values())) if f not in ("n", "levels")]
    print("levels", {k: sorted(set(v["levels"])) for k, v in r.items()})
    for f in ms:
        print(f"{S} {mode} {f:26s} rel-L1 {np.mean([v[f]['l1'] for v in r.values()]):7.3f}", flush=True)


main()
