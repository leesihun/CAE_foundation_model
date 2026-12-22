"""Train the interpolating decoder head on a frozen encoder-decoder, and evaluate it at nodes that the encoder does not see.

  python -u train_head.py --run <run dir with args.json, model.pt> --olbc <folder> --out <dir> --heads deg1_k16 deg2_k24_dir_tok
  python -u train_head.py --run <run dir> --h5 <folder of the .h5 files> --out <dir> ...
Several heads are trained in one process on the same batches (the frozen model runs once per batch). A head is named
deg<1|2>_k<neighbours>[_dir][_tok] (head.py, one polynomial) or mix_k<neighbours>[_dir][_tok] (mixhead.py: raw and asinh polynomials of
degree 1 and 2, mixed by the network); _dir = also reads the node decoder's answer at the query, _tok = also reads the neighbours'
tokens and the identity of the queried channel. --steps 0 evaluates the start point. Reads the run folder only; writes to --out.
"""
import argparse, json, os, time
import numpy as np
import torch

import data as D
import h5data
from data import collate
from model import UCAE, knn
from head import InterpHead, knn_ch
from mixhead import MixHead


def load_base(run, dev):
    ar = json.load(open(os.path.join(run, "args.json")))
    if ar.get("scale", "rms") != "rms":
        import olbc
        olbc.set_scale(ar["scale"])
    sd = torch.load(os.path.join(run, "model.pt"), map_location=dev)
    D.UNK = sd["w_name.weight"].shape[0] - 1
    m = UCAE(D.UNK, use_proc=False, n_states=sd["w_state.weight"].shape[0], bottleneck=ar.get("bottleneck", 0), knn_k=ar.get("knn", 0),
             sfeat=ar.get("sfeat", False), bind=ar.get("bind", False), spath=ar.get("spath", False), dec_layers=ar.get("dec_layers", 2)).to(dev)
    m.load_state_dict(sd)
    return m.eval().requires_grad_(False), ar


def make_item(data, rng, s, keep, ni, nq, qmax, nodes=None):
    """Item with nodes_in = kept nodes; queries = held-out nodes, (node, channel) pairs, target y / s_k."""
    N = len(s["coords"])
    if nodes is None:
        perm = rng.permutation(N)
        c = min(max(int(round(keep * N)), 4), ni)
        kept, held = np.sort(perm[:c]), perm[c:][:nq]
    else:
        kept, held = nodes
    it = data.item(rng, s, recon=True, nodes_in=kept, nq=0, p_name=0.0)
    xh = D.normalise(s["coords"])[0].astype(np.float32)
    K = s["vals"].shape[1]
    q, k = np.nonzero(np.isfinite(s["vals"][held]) & (it["bmask"].sum(0) >= MIN_NODES)[None])
    if len(q) > qmax:
        c = rng.choice(len(q), qmax, replace=False); q, k = q[c], k[c]
    it["qx"], it["qk"] = xh[held[q]], k
    if "body" in s:
        it["xb"], it["qb"] = s["body"][kept], s["body"][held[q]]
    it["qv"] = (s["vals"][held[q], k].astype(np.float64) / 10.0 ** it["log_s"][k].astype(np.float64)).astype(np.float32)
    return it


def add_bodies(b, its, dev):
    """Body labels of the encoded nodes (xb) and of the queries (qb); items without labels have one body."""
    if any("xb" in it for it in its):
        xb, qb = torch.zeros(b["x"].shape[:2], dtype=torch.long), torch.zeros(b["qk"].shape, dtype=torch.long)
        for i, it in enumerate(its):
            if "xb" in it:
                xb[i, :len(it["xb"])], qb[i, :len(it["qb"])] = torch.from_numpy(it["xb"]), torch.from_numpy(it["qb"])
        b["xb"], b["qb"] = xb.to(dev), qb.to(dev)
    return b


@torch.no_grad()
def base_values(m, b, idx, dist, use_dir, amp):
    """Values (in units of s_k) that the frozen node decoder returns at the neighbours, and at the queries themselves."""
    B, Q, k = idx.shape
    K = b["vals"].shape[-1]
    N = b["x"].shape[1]
    ok = torch.isfinite(dist) & b["qvalid"][..., None]
    code = torch.where(ok, idx * K + b["qk"][..., None], torch.full_like(idx, N * K)).flatten(1)
    off = torch.arange(B, device=idx.device)[:, None] * (N * K + 1)
    un, inv = torch.unique(code + off, return_inverse=True)          # sorted: items stay contiguous
    bi = torch.div(un, N * K + 1, rounding_mode="floor")
    cnt = torch.bincount(bi, minlength=B)
    U = int(cnt.max())
    start = torch.cumsum(cnt, 0) - cnt
    pos = torch.arange(len(un), device=un.device) - start[bi]
    node = torch.zeros(B, U, dtype=torch.long, device=un.device); ch = node.clone(); val = torch.zeros(B, U, dtype=torch.bool, device=un.device)
    c = un - bi * (N * K + 1)
    good = c < N * K
    node[bi, pos] = torch.where(good, torch.div(c, K, rounding_mode="floor"), 0); ch[bi, pos] = torch.where(good, c % K, 0)
    val[bi, pos] = good
    qx, qk = torch.gather(b["x"], 1, node[..., None].expand(-1, -1, 3)), ch
    if use_dir:
        qx, qk = torch.cat([qx, b["qx"]], 1), torch.cat([qk, b["qk"]], 1)
    b2 = dict(b, qx=qx, qk=qk)
    sel = None
    if m.knn_k:
        b2["_knn"] = knn(qx, b["x"], b["node_valid"], m.knn_k)
        sel = torch.zeros_like(b["node_valid"]).scatter_(1, b2["_knn"][0].flatten(1), True) & b["node_valid"]
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        h = m.encode(b2, sel)
        mask = b["node_valid"] if sel is None else sel
        v, _ = m.decode(h, b2, mask)
    y = torch.sinh(v.float().clamp(-20, 20))
    y_dir = y[:, U:] if use_dir else None
    yn = torch.gather(y[:, :U], 1, pos[inv].view(B, Q * k)).view(B, Q, k)
    return h, yn, y_dir


def batch_inputs(m, b, k, amp):
    """What every head needs of a batch: relative positions, distances, decoded neighbour values, tokens, identity, direct answer."""
    with torch.no_grad():
        idx, dist = knn_ch(b["qx"], b["qk"], b["x"], b["bmask"], k, qb=b.get("qb"), xb=b.get("xb"), least=MIN_NODES)
        h, yn, y_dir = base_values(m, b, idx, dist, True, amp)
        bi = torch.arange(idx.shape[0], device=idx.device)[:, None, None]
        qv = b["qvalid"]
        rel = (b["x"][bi, idx] - b["qx"][:, :, None])[qv]
        e = torch.gather(m.identity(b["qnames"], b["states"], b["tags"], b["enc_tag"]), 1, b["qk"][..., None].expand(-1, -1, m.d))[qv]
        return rel, dist[qv], yn[qv], h[bi, idx][qv].float(), e, y_dir[qv]


MEMO = [None, {}]                                                 # inputs of the last call and the polynomial fits made for them


def run_head(head, inp, amp, base=False):
    rel, dist, yn, tk, e, yd = inp
    k = head.k; kw = {}
    if isinstance(head, MixHead):
        if MEMO[0] is not inp:
            MEMO[:] = [inp, {}]
        kw["memo"] = MEMO[1]
    with torch.autocast("cuda", enabled=False):                        # the head is small: always float32
        return head(rel[:, :k], dist[:, :k], yn[:, :k], tk[:, :k] if head.use_tok else None, e if head.use_tok else None,
                    yd if head.use_dir else None, base=base, **kw)


def parse_head(name, d, d_tok):
    p = name.split("_")
    if p[0] == "mix":
        return MixHead(d=d, k=int(p[1][1:]), d_tok=d_tok, use_tok="tok" in p, use_dir="dir" in p)
    return InterpHead(d=d, deg=int(p[0][3:]), k=int(p[1][1:]), d_tok=d_tok, use_tok="tok" in p, use_dir="dir" in p)


MIN_NODES = 5                                                     # below this a channel has no neighbourhood to interpolate in: skipped for all methods


def base_names(hd):
    """names of the columns that run_head(..., base=True) returns"""
    if isinstance(hd, MixHead):
        return [f"deg1_k{hd.k1}", f"asinh_deg1_k{hd.k1}", f"deg2_k{hd.k}", f"asinh_deg2_k{hd.k}"]
    return [f"deg{hd.deg}_k{hd.k}"]


def base_columns(hd, inp, amp):
    p = run_head(hd, inp, amp, base=True)
    return p if p.dim() == 2 else p[:, None]


@torch.no_grad()
def evaluate(m, heads, data, amp, n_max, seed=1, keep=0.5, q_nodes=20000, chunk=8192, dev="cuda", body=False):
    """Half of the nodes are encoded, the others queried. Per channel: rel-L1 pooled over items (Ariadne's metric) and the
    mean over items of rel-L2, for the node decoder at the encoded nodes (node), at the query (direct), the polynomial
    through decoded values (poly), the polynomial through the true values (poly_true) and the head (head)."""
    from h5data import VOCAB, STATE_TXT
    out = {}; kmax = max(hd.k for hd in heads.values())
    pols, seen = [], set()                                            # every polynomial once
    for hd in sorted(heads.values(), key=lambda q: -len(base_names(q))):
        new = [n for n in base_names(hd) if n not in seen]
        if new:
            pols.append((hd, new)); seen |= set(new)
    for name, items in data.ds.items():
        rng = np.random.default_rng(seed)
        sel = np.arange(len(items)) if not n_max or n_max >= len(items) else np.unique(np.linspace(0, len(items) - 1, n_max).round().astype(int))
        A = {}
        for j in sel:
            s = items[int(j)]; N = len(s["coords"])
            perm = np.random.default_rng([seed, int(j)]).permutation(N); c = int(round((1 - keep) * N))
            held, kept = np.sort(perm[:c]), np.sort(perm[c:])
            if len(held) > q_nodes:
                held = np.sort(np.random.default_rng([seed, int(j), 1]).choice(held, q_nodes, replace=False))
            it = data.item(rng, s, recon=True, nodes_in=kept, nq=0, p_name=0.0)
            b = collate([it], dev)
            x = torch.from_numpy(D.normalise(s["coords"])[0].astype(np.float32)).to(dev)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                hs = [m.encode(dict(b, x=b["x"][:, a:a + 32768], node_valid=b["node_valid"][:, a:a + 32768], vals=b["vals"][:, a:a + 32768],
                                    bmask=b["bmask"][:, a:a + 32768])) for a in range(0, len(kept), 32768)]
            h = torch.cat(hs, 1); xk = b["x"]

            def dec(qx, k):
                o = []
                for a in range(0, len(qx), 16384):
                    b2 = dict(b, qx=qx[None, a:a + 16384], qk=torch.full((1, len(qx[a:a + 16384])), int(k), device=dev))
                    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                        o.append(m.decode(h, b2, None)[0].float()[0])
                return torch.sinh(torch.cat(o).clamp(-20, 20))
            lab = torch.from_numpy(s["body"]).to(dev) if body and "body" in s else None
            e_id = m.identity(b["qnames"], b["states"], b["tags"], b["enc_tag"])[0]
            for k in np.where(it["enc_tag"])[0]:
                yt = s["vals"][:, k].astype(np.float64) / 10.0 ** float(it["log_s"][k])
                q = held[np.isfinite(yt[held])]
                bk = b["bmask"][0, :, k]
                if len(q) == 0 or not np.any(yt[q]) or int(bk.sum()) < MIN_NODES:
                    continue
                tab = torch.zeros(len(kept), device=dev)
                tab[bk] = dec(xk[0][bk], k)
                ytk = torch.from_numpy(np.nan_to_num(yt[kept]).astype(np.float32)).to(dev)
                yd = dec(x[q], k); P = {"direct": yd}
                parts = {}
                for a in range(0, len(q), chunk):
                    qx = x[q[a:a + chunk]]
                    lb = {} if lab is None else dict(qb=lab[q[a:a + chunk]][None], xb=lab[kept][None], least=MIN_NODES)
                    idx, dist = knn_ch(qx[None], torch.full((1, len(qx)), int(k), device=dev), xk, b["bmask"], kmax, **lb)
                    idx, dist = idx[0], dist[0]; rel = xk[0][idx] - qx[:, None]
                    inp = (rel, dist, tab[idx], h[0][idx].float(), e_id[k].expand(len(qx), -1), yd[a:a + chunk])
                    for hd, new in pols:
                        for tag, z in (("poly_", base_columns(hd, inp, amp)), ("polytrue_", base_columns(hd, inp[:2] + (ytk[idx],) + inp[3:], amp))):
                            for c, n in enumerate(base_names(hd)):
                                if n in new:
                                    parts.setdefault(tag + n, []).append(z[:, c])
                    for n, hd in heads.items():
                        parts.setdefault("head_" + n, []).append(run_head(hd, inp, amp))
                P.update({n: torch.cat(v) for n, v in parts.items()})
                key = VOCAB[s["names"][k]] + STATE_TXT[int(s["states"][k])]
                sc = 10.0 ** float(it["log_s"][k]); d = A.setdefault(key, {})
                tq = yt[q]; top = np.abs(tq) >= np.quantile(np.abs(tq), 0.99); tt = sc * np.abs(tq[top]).sum()       # largest 1 % of the values
                for n, p in P.items():
                    p = p.double().cpu().numpy(); er = p - tq
                    d.setdefault(n, []).append((sc * np.abs(er).sum(), sc * np.abs(tq).sum(), np.linalg.norm(er) / np.linalg.norm(tq), int(j),
                                              sc * np.abs(er[top]).sum(), tt))
                tn = ytk[bk].double().cpu().numpy(); er = tab[bk].double().cpu().numpy() - tn
                d.setdefault("node", []).append((sc * np.abs(er).sum(), sc * np.abs(tn).sum(), np.linalg.norm(er) / max(np.linalg.norm(tn), 1e-30), int(j), 0.0, 0.0))
        r = {key: {n: dict(l1=float(100 * sum(v[0] for v in vs) / max(sum(v[1] for v in vs), 1e-300)), l2=float(100 * np.mean([v[2] for v in vs])),
                            top1=float(100 * sum(v[4] for v in vs) / max(sum(v[5] for v in vs), 1e-300)),
                            items=[[v[3], float(v[0]), float(v[1])] for v in vs])          # [item, sum |error|, sum |true|]
                   for n, vs in d.items()} | {"n": len(d["direct"])} for key, d in A.items()}
        out[name] = r
        ms = [n for n in next(iter(r.values())) if n != "n"]
        print(f"{name}: {len(sel)} items, mean over {len(r)} channels", flush=True)
        for n in ms:
            print(f"   {n:28s} rel-L1 {np.mean([v[n]['l1'] for v in r.values()]):7.3f}  rel-L2 {np.mean([v[n]['l2'] for v in r.values()]):7.2f}  "
                  f"median over channels {np.median([v[n]['l1'] for v in r.values()]):7.3f} {np.median([v[n]['l2'] for v in r.values()]):7.2f}  "
                  f"top 1 % {np.mean([v[n]['top1'] for v in r.values()]):7.2f}", flush=True)
    return out


def subset_means(r, n, m=24):
    """OLBC: mean over channels of the pooled rel-L1 on m evenly spaced items (the list of the withheld-node test of Ariadne)."""
    J = set(np.unique(np.linspace(0, n - 1, m).round().astype(int)).tolist()); o = {}
    for ch in r.values():
        for k, v in ch.items():
            if k != "n":
                it = [q for q in v["items"] if q[0] in J]
                o.setdefault(k, []).append(100 * sum(q[1] for q in it) / max(sum(q[2] for q in it), 1e-300))
    return {k: float(np.mean(v)) for k, v in o.items()}


KEEP = ("body", "run", "olbc", "h5", "datasets", "steps", "bs", "lr", "nq", "qmax", "ni", "heads", "d", "n_train", "seed")     # must agree when a run is resumed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--olbc", default=None); ap.add_argument("--h5", default=None)
    ap.add_argument("--datasets", nargs="+", default=None, help="training sets; the evaluation always covers all sets that are loaded")
    ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--nq", type=int, default=128); ap.add_argument("--qmax", type=int, default=320)
    ap.add_argument("--ni", type=int, default=16384, help="training: at most this many encoded nodes per item")
    ap.add_argument("--heads", nargs="+", default=["deg1_k16", "mix_k24", "mix_k24_dir", "mix_k24_dir_tok"])
    ap.add_argument("--d", type=int, default=96); ap.add_argument("--n_train", type=int, default=0, help="OLBC: first n training items per material (0 = all)")
    ap.add_argument("--n_eval", type=int, default=0, help="items per set in the final evaluation, 0 = all"); ap.add_argument("--n_mid", type=int, default=24)
    ap.add_argument("--eval_every", type=int, default=4000); ap.add_argument("--mem_frac", type=float, default=0.0)
    ap.add_argument("--body", action="store_true", help="neighbours only from the body of the query node (sets with several bodies)")
    ap.add_argument("--fp32", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    dev, amp = "cuda", not a.fp32
    torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
    m, ar = load_base(a.run, dev)
    if a.olbc:
        import olbc
        tr = olbc.OLBCData(a.olbc, "train", a.datasets or ("olbc_lin", "olbc_rub"), n=a.n_train) if a.steps else None
        va, te = olbc.OLBCData(a.olbc, "val"), olbc.OLBCData(a.olbc, "test")
    else:
        ds = a.datasets or h5data.ALL
        tr = h5data.H5Data(ds, "main", a.h5) if a.steps else None
        va = te = h5data.H5Data(h5data.ALL, "infer", a.h5)
    for d in (tr, va, te):
        if d is not None:
            d.unk = D.UNK
    heads = {n: parse_head(n, a.d, m.d).to(dev) for n in a.heads}
    kmax = max(h.k for h in heads.values())
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    print("head parameters", {n: sum(p.numel() for p in h.parameters()) for n, h in heads.items()}, "base", sum(p.numel() for p in m.parameters()), flush=True)
    ck, st0 = os.path.join(a.out, "ckpt.pt"), 1
    opts = {n: torch.optim.AdamW(h.parameters(), a.lr, weight_decay=1e-4) for n, h in heads.items()}
    scs = {n: torch.amp.GradScaler(enabled=False) for n in heads}
    if a.steps and os.path.exists(ck):
        c = torch.load(ck, weights_only=False); st0 = c["step"] + 1
        bad = [q for q in KEEP if c.get("args", {}).get(q, False if q == "body" else None) != vars(a)[q]]
        if bad:
            raise SystemExit(f"{ck} belongs to a run with other arguments: {bad}")
        for n in heads:
            heads[n].load_state_dict(c["head"][n]); opts[n].load_state_dict(c["opt"][n]); scs[n].load_state_dict(c["scaler"][n])
        print("resumed from step", c["step"], flush=True)
    rng = np.random.default_rng([a.seed, st0]); run = []; t0 = time.time()
    for st in range(st0, a.steps + 1):
        lr = a.lr * min(st / 200, 1) * 0.5 * (1 + np.cos(np.pi * st / a.steps)) + 1e-6
        its = []
        for _ in range(a.bs):
            d = tr.ds[tr.names[rng.integers(len(tr.names))]]
            its.append(make_item(tr, rng, d[int(rng.integers(len(d)))], rng.uniform(0.3, 0.9), a.ni, a.nq, a.qmax))
        b = collate(its, dev)
        if a.body:
            add_bodies(b, its, dev)
        inp = batch_inputs(m, b, kmax, amp)
        qv = b["qvalid"]; K = b["vals"].shape[-1]
        g = (torch.arange(len(its), device=dev)[:, None] * K + b["qk"])[qv]; n = torch.bincount(g, minlength=len(its) * K)
        ls = []
        for nm, hd in list(heads.items()) + [("poly", None)]:
            if hd is None:                                        # reference: the polynomial of the first head
                with torch.no_grad():
                    p = base_columns(next(iter(heads.values())), inp, amp)[:, 0]
            else:
                p = run_head(hd, inp, amp)
            e = torch.zeros(len(its) * K, device=dev).index_add_(0, g, (p - b["qv"][qv]).abs())
            wt = torch.tensor([it.get("wt", 1.0) for it in its], device=dev, dtype=torch.float32).repeat_interleave(K)      # item weight (region.py), else 1
            loss = (e[n > 0] / n[n > 0] * wt[n > 0]).mean()       # mean |error| / s_k per (item, channel)
            ls.append(loss.item())
            if hd is not None and np.isfinite(ls[-1]):
                opt, sc = opts[nm], scs[nm]
                for gr in opt.param_groups:
                    gr["lr"] = lr
                opt.zero_grad(set_to_none=True); sc.scale(loss).backward(); sc.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(hd.parameters(), 1.0); sc.step(opt); sc.update()
        run.append(ls)
        if st == 50:
            print(f"time/step {(time.time() - t0) / (st - st0 + 1):.3f}s peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        if st % 200 == 0:
            print(f"step {st} " + " ".join(f"{n} {v:.3f}" for n, v in zip(list(heads) + ["poly"], 100 * np.nanmean(np.array(run[-200:]), 0))) + f" %  median " + " ".join(f"{v:.3f}" for v in 100 * np.nanmedian(np.array(run[-200:]), 0)) + f"  {time.time() - t0:.0f}s", flush=True)
        if st % 1000 == 0 or st == a.steps:
            torch.save(dict(head={n: h.state_dict() for n, h in heads.items()}, opt={n: o.state_dict() for n, o in opts.items()},
                            scaler={n: o.state_dict() for n, o in scs.items()}, step=st, args=vars(a)), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
        if st % a.eval_every == 0 and st < a.steps:
            evaluate(m, heads, va, amp, a.n_mid, body=a.body)
    r = evaluate(m, heads, te, amp, a.n_eval, body=a.body)
    torch.save({n: h.state_dict() for n, h in heads.items()}, os.path.join(a.out, "head.pt"))
    json.dump(r, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    if a.olbc:
        for n, c in r.items():
            print(n, "24-item list:", " ".join(f"{k} {v:.3f}" for k, v in subset_means(c, len(te.ds[n])).items()), flush=True)


if __name__ == "__main__":
    main()
