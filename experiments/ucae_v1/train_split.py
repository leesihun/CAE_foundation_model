"""train.py with every batch computed in M parts (gradient accumulation), for a small GPU. Same data order, same options.

The items of a batch are sorted by their number of channels and cut into M parts; each part is trimmed to its own largest number of nodes, channels
and queries, so that padding is neither stored nor computed. The three loss terms are sums over a part divided by the counts of the whole batch, so
the gradient is that of train.py.loss_fn on the whole batch.
With --h5 --recon the batches are built ahead of time in a second thread, without the whole-mesh scales that this task never reads (see prefetch).
The training loop itself is taken from train.py at run time; the program stops if the lines to be replaced are not found there exactly once.

usage: UCAE_PARTS=2 python train_split.py <options of train.py>"""
import os, queue, sys, threading
import torch

M = int(os.environ.get("UCAE_PARTS", "2"))
PER_K = ("log_s", "zeta", "names", "qnames", "states", "tags", "enc_tag", "full", "log_s_true")
PER_Q = ("qx", "qk", "qv", "qvalid")


def split(b, m):
    nk, order = b["full"].shape[1], None
    used = b["bmask"].any(1) | b["full"] | (torch.zeros_like(b["full"]).scatter_(1, b["qk"], b["qvalid"]))        # (B, K) channels in use
    idx = torch.arange(1, nk + 1, device=used.device)
    k_max = (used * idx).amax(1)
    order = torch.argsort(k_max)
    out = []
    for sel in torch.tensor_split(order, m):
        if not len(sel):
            continue
        K = max(int(k_max[sel].max()), 1)
        N = max(int(b["node_valid"][sel].sum(1).max()), 1); Q = max(int(b["qvalid"][sel].sum(1).max()), 1)
        p = {}
        for key, v in b.items():
            v = v[sel]
            if key in ("vals", "bmask"):
                v = v[:, :N, :K]
            elif key in ("x", "node_valid"):
                v = v[:, :N]
            elif key in PER_K:
                v = v[:, :K]
            elif key in PER_Q:
                v = v[:, :Q]
            p[key] = v
        out.append(p)
    return out


def counts(b):
    """Denominators of the three loss terms of train.py.loss_fn, for the whole batch."""
    has_q = torch.zeros_like(b["full"], dtype=torch.float32).scatter_add_(1, b["qk"], b["qvalid"].float()) > 0
    return b["qvalid"].sum().clamp(min=1), b["full"].sum().clamp(min=1), has_q.sum().clamp(min=1)


def part_loss(model, p, n, lam_s, w_rel):
    """train.py.loss_fn with the denominators n of the whole batch; the values of the parts add up to the value of the batch."""
    v, ls = model(p)
    qv, fm = p["qvalid"].float(), p["full"].float()
    dv = v.float() - p["qv"]
    lv = (dv ** 2 * qv).sum() / n[0]
    lsc = (((ls.float() - p["log_s_true"]) ** 2) * fm).sum() / n[1]
    loss = lv + lam_s * lsc
    if w_rel:
        w = torch.cosh(p["qv"].clamp(-12, 12)) * qv
        num = torch.zeros_like(fm).scatter_add_(1, p["qk"], w * dv.abs())
        den = torch.zeros_like(fm).scatter_add_(1, p["qk"], w)
        ok = den > 0
        loss = loss + w_rel * (num[ok] / den[ok]).sum() / n[2]
    return loss, lv.item(), lsc.item()


def prefetch(data, rng, bs, kw, depth=3):
    """The batches of data.batch(rng, bs, **kw), in the same order, built on the CPU by a second thread.
    h5data.sample computes the scale of every channel over the whole mesh (s_true, z_true). The reconstruction task never reads them in training
    (data.item takes the scale of the input nodes), and for ex2 with its 180,000 nodes they are nearly all of the time of a batch: this thread skips
    them. Every other thread still gets the true values."""
    import h5data
    full, me = h5data.rms_scale, threading.local()
    if not getattr(full, "skips", False):
        def rms_scale(y):
            return (1.0, 0.0) if getattr(me, "skip", False) else full(y)
        rms_scale.skips = True
        h5data.rms_scale = rms_scale
    else:
        me = full.me
    h5data.rms_scale.me = me
    q = queue.Queue(depth)

    def work():
        me.skip = True
        try:
            while True:
                q.put(data.batch(rng, bs, device="cpu", **kw))
        except BaseException as e:                              # reaches the training loop
            q.put(e)

    threading.Thread(target=work, daemon=True).start()
    while True:
        b = q.get()
        if isinstance(b, BaseException):
            raise b
        yield b


OLD_L = """    for step in range(start, a.steps + 1):
        if a.workers > 0:
"""
NEW_L = """    feed = prefetch(train, rng, a.bs, kw) if a.h5 and a.recon and a.workers == 0 else None
    for step in range(start, a.steps + 1):
        if feed is not None:
            b = {k: v.cuda() for k, v in next(feed).items()}
        elif a.workers > 0:
"""
OLD = """        with torch.autocast("cuda", dtype=torch.float16, enabled=not a.fp32):
            loss, lv, ls = loss_fn(model, b, lam_s=a.lam_s, w_rel=a.w_rel)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
"""
NEW = """        opt.zero_grad(set_to_none=True)
        lv = ls = 0.0
        n = counts(b)
        for p in split(b, PARTS):
            with torch.autocast("cuda", dtype=torch.float16, enabled=not a.fp32):
                loss, l1, l2 = part_loss(model, p, n, a.lam_s, a.w_rel)
            scaler.scale(loss).backward()
            lv += l1; ls += l2
"""

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__)); f = os.path.join(here, "train.py")
    src = open(f, encoding="utf-8").read()
    if src.count(OLD) != 1 or src.count(OLD_L) != 1:
        sys.exit("train.py has changed: the lines to be replaced were not found exactly once")
    exec(compile(src.replace(OLD, NEW).replace(OLD_L, NEW_L), f, "exec"),
         dict(__name__="__main__", __file__=f, split=split, counts=counts, part_loss=part_loss, prefetch=prefetch, PARTS=M))
