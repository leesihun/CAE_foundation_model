"""Learned value interpolator with exact polynomial reproduction (no channel name, no unit, one set of weights).

For a query x_q and its k nearest encoded nodes: a weighted least-squares polynomial of degree deg gives the base value y0
and the residuals r_i = y_i - fit_i; rho = weighted RMS of r_i. The network sees only the relative positions d_i = (x_i -
x_q) / r_k and u_i = r_i / rho and returns f; the result is y0 + rho * f. A field that is a polynomial of degree <= deg
has rho = 0 and is returned exactly, whatever the weights of the network are.

python interp_net.py --code <code dir> --olbc <folder> --out <dir> [--deg 1] [--xch] [--train_on lin,rub] [--steps 6000]
"""
import argparse, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--code"); ap.add_argument("--olbc"); ap.add_argument("--out")
ap.add_argument("--deg", type=int, default=1); ap.add_argument("--k", type=int, default=16)
ap.add_argument("--xch", action="store_true", help="the residuals of all channels at the neighbours are read (upper bound: fixed order)")
ap.add_argument("--train_on", default="lin,rub"); ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--items", type=int, default=1500); ap.add_argument("--bi", type=int, default=16); ap.add_argument("--nq", type=int, default=384)
ap.add_argument("--log", type=int, default=200); ap.add_argument("--d", type=int, default=96); ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--device", default="cuda"); ap.add_argument("--mem_frac", type=float, default=0.0)
ap.add_argument("--n_test", type=int, default=0, help="0 = all"); ap.add_argument("--threads", type=int, default=4)
a = ap.parse_args()
sys.path.insert(0, a.code)
import h5py
torch.set_num_threads(a.threads); torch.manual_seed(0)
dev = a.device
if dev == "cuda" and a.mem_frac > 0: torch.cuda.set_per_process_memory_fraction(a.mem_frac)
os.makedirs(a.out, exist_ok=True)
EXC = [34, 77, 138, 223, 231]                                      # rubber test items outside the metric


def load(split, n=0):
    r = {"lin": [], "rub": []}
    for m, name in ((1, "lin"), (2, "lin"), (3, "rub")):
        with h5py.File(os.path.join(a.olbc, f"olbc_m{m}.h5"), "r") as h:
            c = h["coords"][:]; N = h[split].shape[0]
            v = h[split][:n] if 0 < n < N else h[split][:]
            if split == "test" and m == 3 and not n: v = np.delete(v, EXC, 0)
            r[name].append(v)
    return c, {k: torch.from_numpy(np.concatenate(v)) for k, v in r.items()}


def poly(d, deg):
    x, y = d[..., 0], d[..., 1]
    c = [torch.ones_like(x), x, y]
    if deg >= 2: c += [x * x, x * y, y * y]
    return torch.stack(c, -1)


def geometry(xq, xn, k, deg):
    """idx (Q, k), d (Q, k, 2), W (Q, k) base weights, R (Q, k, k) residual operator, w (Q, k)."""
    dist, idx = torch.cdist(xq, xn).topk(k, largest=False)
    r = dist[:, -1:]
    d = (xn[idx] - xq[:, None]) / r[..., None]
    w = torch.exp(-(2 * dist / r) ** 2)
    P, s = poly(d, deg), w.sqrt()[..., None]
    pin = torch.linalg.pinv(P * s, rtol=1e-6) * s.transpose(1, 2)               # (Q, m, k)
    return idx, d.float(), pin[:, 0].float(), (torch.eye(k, device=xq.device, dtype=P.dtype) - P @ pin).float(), w.float()


class Block(nn.Module):
    def __init__(s, d, h=4):
        super().__init__(); s.h = h; s.n1, s.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.o = nn.Linear(d, 3 * d), nn.Linear(d, d); s.ff = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))
    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D))
        return x + s.ff(s.n2(x))


class Net(nn.Module):
    def __init__(s, d, xch):
        super().__init__(); s.xch = xch
        s.geo = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        s.val = nn.Sequential(nn.Linear(3 + (15 if xch else 0), d), nn.GELU(), nn.Linear(d, d))
        s.b = nn.ModuleList([Block(d), Block(d)]); s.n = nn.LayerNorm(d); s.out = nn.Linear(d, 2)
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, d, w, u, extra=None):
        """d (Q, k, 2), w (Q, k), u (S, Q, k): S = item x channel."""
        g = s.geo(torch.cat([d, d.norm(dim=-1, keepdim=True), w[..., None]], -1))                     # (Q, k, D)
        f = torch.stack([u, u.abs().sqrt() * u.sign(), u * u.abs() / (1 + u.abs())], -1)
        if extra is not None: f = torch.cat([f, extra], -1)
        t = s.val(f) + g[None]
        S, Q, k, D = t.shape
        t = t.reshape(S * Q, k, D)
        for b in s.b: t = b(t)
        o = s.out(s.n(t)).float().view(S, Q, k, 2)
        return (o[..., 0] * u).sum(-1) + o[..., 1].mean(-1)


def predict(net, G, Y, base=False):
    """Y (n, C, Nn) values at the encoded nodes (NaN channels -> 0) -> (n, C, Q); values relative to mean |y|."""
    idx, d, W, R, w = G
    n, C, _ = Y.shape
    yn = Y[:, :, idx]                                                                                # (n, C, Q, k)
    y0 = yn[..., :1]; yc = yn - y0
    b0 = (yc * W).sum(-1) + y0[..., 0]
    if base: return b0
    res = torch.einsum("qij,ncqj->ncqi", R, yc)
    rho = ((w * res ** 2).sum(-1) / w.sum(-1)).sqrt()
    u = res / (rho + 1e-7)[..., None]
    ex = None
    if net.xch:                                                    # residuals of all channels, their size, own channel (one-hot)
        lr = torch.log10(rho + 1e-7)
        eye = torch.eye(C, device=Y.device)[None, :, None, None].expand(n, C, len(idx), a.k, C)
        ex = torch.cat([u.permute(0, 2, 3, 1)[:, None].expand(n, C, -1, -1, -1), eye,
                        lr.permute(0, 2, 1)[:, None, :, None].expand(n, C, -1, a.k, -1) / 3], -1).flatten(0, 1)
    f = net(d, w, u.flatten(0, 1), ex).view(n, C, -1)
    return b0 + rho * f


@torch.no_grad()
def evaluate(net, xy, V, splits=1, n_test=0, chunk=1024, bi=4):
    res = {}
    for name, v in V.items():
        v = v[:n_test] if n_test else v
        acc = torch.zeros(2, 2, 5, dtype=torch.float64)
        for sp in range(splits):
            perm = np.random.default_rng([7, sp]).permutation(len(xy)); held, kept = perm[:len(xy) // 2], perm[len(xy) // 2:]
            xn = xy[kept]
            for c in range(0, len(held), chunk):
                q = held[c:c + chunk]; G = geometry(xy[q], xn, a.k, a.deg)
                for i in range(0, len(v), bi):
                    y = v[i:i + bi].to(dev); ok = torch.isfinite(y).all(-1)
                    y = torch.nan_to_num(y); s = y.abs().mean(-1, keepdim=True).clamp(min=1e-30)
                    yk, yq = (y / s)[:, :, kept], (y / s)[:, :, q]
                    for m, p in enumerate((predict(net, G, yk, True), predict_amp(net, G, yk))):
                        e = ((p - yq).abs() * s * ok[..., None]).sum((0, 2)).double().cpu(); t = (yq.abs() * s * ok[..., None]).sum((0, 2)).double().cpu()
                        acc[m, 0] += e; acc[m, 1] += t
        r = 100 * acc[:, 0] / acc[:, 1]
        res[name] = dict(base=r[0].tolist() + [float(r[0].mean())], net=r[1].tolist() + [float(r[1].mean())])
    return res


def predict_amp(net, G, y):
    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"): return predict(net, G, y)


def main():
    t0 = time.time()
    c, tr = load("train", a.items); _, te = load("test", a.n_test)
    xy = c[:, :2].astype(np.float64); xy = (xy - (xy.min(0) + xy.max(0)) / 2) / ((xy.max(0) - xy.min(0)).max() / 2)
    xy = torch.from_numpy(xy).to(dev)
    pool = [tr[n] for n in a.train_on.split(",")]
    net = Net(a.d, a.xch).to(dev); opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-4)
    print("parameters", sum(p.numel() for p in net.parameters()), "data", {n: tuple(v.shape) for n, v in tr.items()}, f"{time.time()-t0:.0f}s", flush=True)
    rng = np.random.default_rng(0); run = 0.0; t0 = time.time()
    for st in range(1, a.steps + 1):
        lr = a.lr * min(st / 200, 1) * 0.5 * (1 + np.cos(np.pi * st / a.steps)) + 1e-6
        for g in opt.param_groups: g["lr"] = lr
        v = pool[rng.integers(len(pool))]; y = v[np.sort(rng.choice(len(v), a.bi, replace=False))].to(dev, non_blocking=True)
        ok = torch.isfinite(y).all(-1); y = torch.nan_to_num(y); y = y / y.abs().mean(-1, keepdim=True).clamp(min=1e-30)
        perm = rng.permutation(len(xy)); nk = int(rng.uniform(0.3, 0.9) * len(xy)); kept, q = perm[:nk], perm[nk:][:a.nq]
        G = geometry(xy[q], xy[kept], a.k, a.deg)
        p = predict_amp(net, G, y[:, :, kept])
        e = (p - y[:, :, q]).abs().mean(-1)                          # relative L1 error per item and channel
        loss = (e * ok).sum() / ok.sum()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        run += loss.item()
        if st % a.log == 0: print(f"step {st} rel-L1 {100 * run / a.log:.3f} % {time.time() - t0:.0f}s", flush=True); run = 0.0
        if st % 2000 == 0 or st == a.steps:
            torch.save(net.state_dict(), os.path.join(a.out, "net.pt"))
    r = evaluate(net, xy, te, n_test=a.n_test)
    r["args"] = vars(a); r["seconds"] = time.time() - t0
    json.dump(r, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    for n in ("lin", "rub"):
        for m in ("base", "net"): print(f"{n} {m}: per field {np.round(r[n][m][:5], 3)} mean {r[n][m][5]:.3f} %", flush=True)


if __name__ == "__main__":
    main()
