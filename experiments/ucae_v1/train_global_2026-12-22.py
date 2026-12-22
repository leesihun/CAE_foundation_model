"""Masked pretraining of the universal encoder/decoder on the structural datasets, then forward-task evaluation.

python train.py --steps 30000 --out runs/universal
python train.py --steps 30000 --datasets ex10 --out runs/ex10_only     (specialist, same architecture)
python train.py --eval_only runs/universal/model.pt
"""
import argparse, json, math, os, time
import numpy as np
import torch

from data import Data, collate
from model import UCAE, N_STATES
from preprocess import NAMES, VOCAB

ALL = ["ex1", "ex5", "ex8", "ex9", "ex10"]
STATE_TXT = {0: "(cur)", 1: "(next)", 2: ""}        # replaced by h5data.STATE_TXT with --h5


def encode_chunked(model, b, chunk=32768):
    """The encoder never mixes nodes, so a large mesh (B = 1) is encoded in node chunks."""
    N = b["x"].shape[1]
    if N <= chunk:
        return model.encode(b)
    hs = []
    for c0 in range(0, N, chunk):
        bc = dict(b)
        for key in ["x", "node_valid", "vals", "bmask"]:
            bc[key] = b[key][:, c0:c0 + chunk]
        hs.append(model.encode(bc))
    return torch.cat(hs, 1)


def loss_fn(model, b, lam_s=0.1):
    v, ls = model(b)
    qv = b["qvalid"].float()
    lv = (((v.float() - b["qv"]) ** 2) * qv).sum() / qv.sum().clamp(min=1)
    fm = b["full"].float()
    lsc = (((ls.float() - b["log_s_true"]) ** 2) * fm).sum() / fm.sum().clamp(min=1)
    return lv + lam_s * lsc, lv.item(), lsc.item()


# ------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, data, train_data, n_max=100, ni_eval=None, seed=1, chunk=16384):
    """Forward task: all response channels hidden, queried at every node. Rel. L2 per channel vs. baselines."""
    model.eval()
    rng = np.random.default_rng(seed)
    res = {}
    for name, samples in data.ds.items():
        # baseline 1 (static): training mean of the channel; baseline 2 (increment): copy the 'cur' channel
        tr = train_data.ds[name] if train_data is not None else samples
        sel = rng.choice(len(samples), min(len(samples), n_max), replace=False)
        acc = {}
        for j in sel:
            s = samples[j]
            N = len(s["coords"])
            ni = N if ni_eval is None else min(N, ni_eval)
            nodes_in = rng.choice(N, ni, replace=False) if ni < N else np.arange(N)
            it = data.item(rng, s, forward=True, nodes_in=nodes_in, nodes_q=np.arange(0), p_name=0.0)
            b = collate([it])
            with torch.autocast("cuda", dtype=torch.float16):
                h = model.encode(b)
                z, mem_mask = model.memory(h, b)
            xh = (s["coords"] - (s["coords"].min(0) + s["coords"].max(0)) / 2) / it["L"]
            for k in np.where(s["role"] == 1)[0]:
                pres = np.isfinite(s["vals"][:, k])
                r = np.where(pres)[0]
                y = s["vals"][r, k].astype(np.float64)
                vh = []
                for c0 in range(0, len(r), chunk):
                    rr = r[c0:c0 + chunk]
                    b["qx"] = torch.from_numpy(xh[rr].astype(np.float32))[None].cuda()
                    b["qk"] = torch.full((1, len(rr)), int(k), device="cuda")
                    with torch.autocast("cuda", dtype=torch.float16):
                        v, ls = model.decode(z, b, mem_mask)
                    vh.append(v.float()[0].cpu().numpy())
                vh = np.concatenate(vh).astype(np.float64)
                s_hat = 10.0 ** float(ls.float()[0, k])
                yhat = s_hat * np.sinh(vh)
                yhat_oracle = s["s_true"][k] * np.sinh(vh)
                ny = np.linalg.norm(y) + 1e-30
                key = VOCAB[s["names"][k]] + ("(next)" if s["states"][k] == 1 else "")
                cur = [c for c in range(len(s["names"])) if s["names"][c] == s["names"][k] and s["states"][c] == 0]
                if cur:
                    base = s["vals"][r, cur[0]].astype(np.float64)
                    bname = "persistence"
                else:
                    m = np.nanmean([np.nanmean(t["vals"][:, k]) for t in tr[:500]])
                    base = np.full_like(y, m)
                    bname = "train_mean"
                d = acc.setdefault(key, dict(rel=[], rel_oracle_scale=[], base=[], baseline=bname, scale_err=[]))
                d["rel"].append(np.linalg.norm(yhat - y) / ny)
                d["rel_oracle_scale"].append(np.linalg.norm(yhat_oracle - y) / ny)
                d["base"].append(np.linalg.norm(base - y) / ny)
                d["scale_err"].append(abs(math.log10(s_hat) - math.log10(s["s_true"][k])))
        res[name] = {k: dict(rel_l2=float(np.mean(v["rel"])), rel_l2_oracle_scale=float(np.mean(v["rel_oracle_scale"])),
                             baseline=v["baseline"], baseline_rel_l2=float(np.mean(v["base"])),
                             abs_log10_scale_err=float(np.mean(v["scale_err"])), n=len(v["rel"]))
                     for k, v in acc.items()}
    model.train()
    return res


@torch.no_grad()
def evaluate_recon(model, data, n_max=100, seed=1, chunk=16384, q_nodes=None):
    """Reconstruction: every channel visible at every node; each channel queried at every node where it exists
    (or at q_nodes random nodes of a larger mesh). rel_l2 uses the decoded scale, rel_l2_oracle_scale the input's
    own scale. Baseline = channel mean of the sample."""
    model.eval()
    rng = np.random.default_rng(seed)
    res = {}
    for name, samples in data.ds.items():
        sel = rng.choice(len(samples), min(len(samples), n_max), replace=False)
        acc = {}
        for j in sel:
            s = samples[j]
            N = len(s["coords"])
            it = data.item(rng, s, recon=True, nodes_in=np.arange(N), nq=0, p_name=0.0)
            b = collate([it])
            with torch.autocast("cuda", dtype=torch.float16):
                h = encode_chunked(model, b)
                z, mem_mask = model.memory(h, b)
            if mem_mask is not None and bool(mem_mask.all()):
                mem_mask = None                                # one sample, every node valid: no mask (flash attention)
            xh = it["x"]
            qsub = np.sort(rng.choice(N, q_nodes, replace=False)) if q_nodes and N > q_nodes else None
            for k in np.where(it["enc_tag"])[0]:
                r = np.where(it["bmask"][:, k])[0]
                if qsub is not None:
                    r = np.intersect1d(r, qsub)
                    if len(r) == 0:
                        continue
                y = s["vals"][r, k].astype(np.float64)
                if not np.any(y):                          # all-zero channel: relative error undefined
                    continue
                vh = []
                for c0 in range(0, len(r), chunk):
                    rr = r[c0:c0 + chunk]
                    b["qx"] = torch.from_numpy(xh[rr])[None].cuda()
                    b["qk"] = torch.full((1, len(rr)), int(k), device="cuda")
                    with torch.autocast("cuda", dtype=torch.float16):
                        v, ls = model.decode(z, b, mem_mask)
                    vh.append(v.float()[0].cpu().numpy())
                vh = np.concatenate(vh).astype(np.float64)
                s_hat, s_in = 10.0 ** float(ls.float()[0, k]), 10.0 ** float(it["log_s"][k])
                ny = np.linalg.norm(y) + 1e-30
                key = VOCAB[s["names"][k]] + STATE_TXT[int(s["states"][k])]
                d = acc.setdefault(key, dict(rel=[], rel_o=[], base=[], se=[]))
                d["rel"].append(np.linalg.norm(s_hat * np.sinh(vh) - y) / ny)
                d["rel_o"].append(np.linalg.norm(s_in * np.sinh(vh) - y) / ny)
                d["base"].append(np.linalg.norm(y - y.mean()) / ny)
                d["se"].append(abs(math.log10(s_hat) - math.log10(s_in)))
        res[name] = {k: dict(rel_l2=float(np.mean(v["rel"])), rel_l2_oracle_scale=float(np.mean(v["rel_o"])),
                             baseline="sample_mean", baseline_rel_l2=float(np.mean(v["base"])),
                             abs_log10_scale_err=float(np.mean(v["se"])), n=len(v["rel"])) for k, v in acc.items()}
    model.train()
    return res


def print_eval(res, f=None):
    lines = []
    for name, d in res.items():
        for k, v in d.items():
            lines.append(f"  {name:22s} {k:18s} relL2 {v['rel_l2']:.4f}  (true scale {v['rel_l2_oracle_scale']:.4f})  "
                         f"{v['baseline']} {v['baseline_rel_l2']:.4f}  |dlog10 s| {v['abs_log10_scale_err']:.3f}  n={v['n']}")
    txt = "\n".join(lines)
    print(txt, flush=True)
    if f:
        f.write(txt + "\n"); f.flush()


# ------------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--datasets", nargs="+", default=ALL)
    ap.add_argument("--out", default="runs/universal")
    ap.add_argument("--eval_every", type=int, default=5000)
    ap.add_argument("--eval_only", default=None)
    ap.add_argument("--n_eval", type=int, default=200)
    ap.add_argument("--time_test", action="store_true")
    ap.add_argument("--init", default=None)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--recon", action="store_true", help="reconstruction: every channel visible, decoder rebuilds the input")
    ap.add_argument("--no_proc", action="store_true", help="encoder-decoder only: decoder cross-attends to node tokens H")
    ap.add_argument("--h5", action="store_true", help="read the .h5 files directly: train = main files, eval = _infer files")
    ap.add_argument("--src", default=None, help="folder of the .h5 files (--h5)")
    ap.add_argument("--q_nodes", type=int, default=20000, help="recon eval: query at most this many nodes per sample")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader worker processes for training batches (Linux)")
    ap.add_argument("--olbc", default=None, help="folder of olbc_m{1,2,3}.h5 (olbc.py prep): Ariadne's OLBC benchmark")
    ap.add_argument("--bottleneck", type=int, default=0, help="per-node latent size r (0 = none, H is the latent)")
    ap.add_argument("--ni", type=int, default=2048, help="training: input nodes per sample")
    ap.add_argument("--nq", type=int, default=512, help="training: query nodes per sample")
    ap.add_argument("--qmax", type=int, default=2048, help="training: at most this many (node, channel) queries per sample")
    a = ap.parse_args()
    global VOCAB, STATE_TXT
    n_states = N_STATES
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if a.olbc:
        import h5data, olbc
        VOCAB, STATE_TXT, n_states = h5data.VOCAB, h5data.STATE_TXT, h5data.N_STATES
        train = olbc.OLBCData(a.olbc, "train")
        test = olbc.OLBCData(a.olbc, "val")
    elif a.h5:
        import h5data
        VOCAB, STATE_TXT, n_states = h5data.VOCAB, h5data.STATE_TXT, h5data.N_STATES
        dsets = h5data.ALL if a.datasets == ALL else a.datasets
        src = a.src or h5data.SRC
        train = h5data.H5Data(dsets, "main", src)
        test = h5data.H5Data(dsets, "infer", src)
    else:
        train = Data(a.datasets, "train")
        test = Data(a.datasets, "test")
    print(f"data loaded {time.time() - t0:.0f}s:", {k: (len(train.ds[k]), len(test.ds[k])) for k in train.ds}, flush=True)
    json.dump(vars(a), open(os.path.join(a.out, "args.json"), "w"), indent=1)
    n_names = len(VOCAB)
    ck0 = os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ck0):                                   # resuming: keep the vocabulary size of the checkpoint
        n_names = torch.load(ck0, weights_only=False)["model"]["w_name.weight"].shape[0] - 1
    import data as D
    D.UNK = n_names
    model = UCAE(n_names, use_proc=not a.no_proc, n_states=n_states, bottleneck=a.bottleneck).cuda()
    kw = dict(recon=a.recon, ni=a.ni, nq=a.nq, qmax=a.qmax)
    ev = (lambda m, te, tr, n_max: evaluate_recon(m, te, n_max=n_max, q_nodes=a.q_nodes)) if a.recon else \
         (lambda m, te, tr, n_max: evaluate(m, te, tr, n_max=n_max))
    if a.init:                                                # fine-tuning: copy weights, extend the name table
        sd = torch.load(a.init)
        w_old = sd["w_name.weight"]                           # (n_old + 1, d), last row = <unk>
        w_new = model.w_name.weight.data.clone()
        n_old = w_old.shape[0] - 1
        w_new[:n_old] = w_old[:n_old]; w_new[n_names] = w_old[n_old]
        sd["w_name.weight"] = w_new
        miss = model.load_state_dict(sd, strict=False)       # a bottleneck (down, up) starts random
        if miss.missing_keys or miss.unexpected_keys:
            print("init: missing", miss.missing_keys, "unexpected", miss.unexpected_keys, flush=True)
        print(f"initialised from {a.init}; name rows {n_old} -> {len(VOCAB)} (new rows random)", flush=True)
    print("params", sum(p.numel() for p in model.parameters()) / 1e6, "M", flush=True)
    if a.eval_only:
        sd = torch.load(a.eval_only)
        if sd["w_name.weight"].shape != model.w_name.weight.shape:   # model trained with the base vocabulary
            w = model.w_name.weight.data.clone(); n_old = sd["w_name.weight"].shape[0] - 1
            w[:n_old] = sd["w_name.weight"][:n_old]; w[n_names] = sd["w_name.weight"][n_old]; sd["w_name.weight"] = w
        model.load_state_dict(sd)
        res = ev(model, test, train, a.n_eval)
        print_eval(res)
        json.dump(res, open(os.path.join(os.path.dirname(a.eval_only), "eval_full.json"), "w"), indent=1)
        return
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = a.warmup
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    scaler = torch.amp.GradScaler()
    rng = np.random.default_rng(0)
    log = open(os.path.join(a.out, "log.txt"), "a")
    run = []
    start = 1
    ck = os.path.join(a.out, "ckpt.pt")
    if os.path.exists(ck):                                   # resume after a crash
        st = torch.load(ck, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"]); scaler.load_state_dict(st["scaler"])
        start = st["step"] + 1
        rng = np.random.default_rng(start)
        print(f"resumed from step {st['step']}", flush=True); log.write(f"resumed from step {st['step']}\n")
    if a.workers > 0:                                         # batches built in worker processes (Linux: fork shares the RAM data)
        from data import BatchStream
        loader = iter(torch.utils.data.DataLoader(BatchStream(train, a.bs, start, **kw), batch_size=None,
                                                  num_workers=a.workers, pin_memory=True, prefetch_factor=4))
    t0 = time.time()
    for step in range(start, a.steps + 1):
        if a.workers > 0:
            b = {k: v.cuda(non_blocking=True) for k, v in next(loader).items()}
        else:
            b = train.batch(rng, a.bs, **kw)
        with torch.autocast("cuda", dtype=torch.float16):
            loss, lv, ls = loss_fn(model, b)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run.append((lv, ls))
        if a.time_test and step == 50:
            dt = (time.time() - t0) / 50
            print(f"time/step {dt:.3f}s, peak mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True)
            return
        if step % 200 == 0:
            r = np.array(run[-200:])
            msg = f"step {step} loss_v {r[:, 0].mean():.4f} loss_logs {r[:, 1].mean():.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
        if step % 2000 == 0:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), step=step), ck)
        if step % a.eval_every == 0 or step == a.steps:
            torch.save(model.state_dict(), os.path.join(a.out, "model.pt"))
            res = ev(model, test, train, 30 if step < a.steps else a.n_eval)
            log.write(f"eval step {step}\n")
            print_eval(res, log)
            if step == a.steps:
                json.dump(res, open(os.path.join(a.out, "eval_final.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
