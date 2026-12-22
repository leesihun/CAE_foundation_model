"""Interpolating decoder that also holds when a whole region is not encoded.

MixHead (mixhead.py) reads the 24 nearest encoded nodes. Inside a hidden region they all lie on one side, and a polynomial through them
extrapolates. RegionHead differs in three points:
  1. every candidate is kept in the range of its neighbours' values, extended by half of that range on both sides;
  2. two more candidates read neighbours from all directions, the 3 nearest nodes of each octant around the query: a polynomial of degree 1
     and the mean with inverse squared distance weights;
  3. the query token also sees how one-sided the nearest nodes are, how many octants are occupied and how far the octant neighbours lie.
Every candidate returns the node value at an encoded node, so the read-out stays exact and continuous there.
Training items hide random nodes or, with probability UCAE_PHOLE, a connected region (the nodes nearest to a random node).

  python -u region.py <options of train_head.py> --heads mix_k24_dir region_k24_dir        (UCAE_PHOLE=0.4, UCAE_WHOLE=0.2)
"""
import os
import numpy as np
import torch
import torch.nn as nn

import data as D
import train_head as T
from head import fit_operator, knn_ch as knn_near, squash
from mixhead import MixHead

KN, KO = 24, 24                                                   # nearest nodes | 3 per octant
P_HOLE, W_HOLE = float(os.environ.get("UCAE_PHOLE", "0.4")), float(os.environ.get("UCAE_WHOLE", "0.2"))


def clip(p, y, ok):
    """p kept in [lo - m, hi + m], lo and hi the smallest and largest neighbour value, m = half of their difference"""
    inf = torch.full_like(y, float("inf")); lo, hi = torch.where(ok, y, inf).amin(1), torch.where(ok, y, -inf).amax(1); g = 0.5 * (hi - lo)
    return torch.minimum(torch.maximum(p, lo - g), hi + g)


@torch.no_grad()
def octants(qx, qk, x, bmask, k=KO // 8, budget=2 ** 24, qb=None, xb=None, least=5):
    """The k nearest nodes with the queried channel in each octant around the query; arguments and output as knn_ch, k -> 8k, sorted by distance."""
    B, Q, _ = qx.shape; N = x.shape[1]; has = bmask.transpose(1, 2); bi = torch.arange(B, device=x.device)[:, None]; I, E = [], []
    p2 = torch.tensor([1, 2, 4], device=x.device)
    for c in range(0, Q, max(1, budget // (B * N))):
        s = slice(c, c + max(1, budget // (B * N))); r = x[:, None].float() - qx[:, s, None].float(); h = has[bi, qk[:, s]]
        if qb is not None:
            same = h & (qb[:, s, None] == xb[:, None]); h = torch.where(same.sum(-1, keepdim=True) >= least, same, h)
        d = (r ** 2).sum(-1).masked_fill(~h, float("inf")); o = ((r > 0) * p2).sum(-1)
        t = [d.masked_fill(o != a, float("inf")).topk(min(k, N), dim=-1, largest=False) for a in range(8)]
        d, i = torch.cat([v.values for v in t], -1).sqrt(), torch.cat([v.indices for v in t], -1); j = d.argsort(-1)
        I.append(i.gather(-1, j)); E.append(d.gather(-1, j))
    return torch.cat(I, 1), torch.cat(E, 1)


def knn_both(qx, qk, x, bmask, k, budget=2 ** 25, **kw):
    """columns 0..23 the nearest nodes, columns 24..47 the octant neighbours (only if more than 24 are asked for)"""
    i, d = knn_near(qx, qk, x, bmask, min(k, KN), budget, **kw)
    if k <= KN:
        return i, d
    if i.shape[-1] < KN:                                          # tiny items: pad, distance inf
        n = KN - i.shape[-1]; i, d = nn.functional.pad(i, (0, n)), nn.functional.pad(d, (0, n), value=float("inf"))
    io, do = octants(qx, qk, x, bmask, **kw)
    if io.shape[-1] < KO:
        n = KO - io.shape[-1]; io, do = nn.functional.pad(io, (0, n)), nn.functional.pad(do, (0, n), value=float("inf"))
    return torch.cat([i, io], -1), torch.cat([d, do], -1)


class RegionHead(MixHead):
    def __init__(self, d=96, depth=2, use_dir=True):
        super().__init__(d=d, depth=depth, k=KN, use_dir=use_dir)
        self.k = KN + KO; self.M = 4 + use_dir + 2
        self.qry = nn.Sequential(nn.Linear(3 * (self.M - 1) + 4 + 4, d), nn.GELU(), nn.Linear(d, d))
        self.out_q = nn.Linear(d, self.M + 1); nn.init.zeros_(self.out_q.weight); nn.init.zeros_(self.out_q.bias)

    def _one(self, rel, dist, y, h, e, y_dir, base, memo=None):
        rn, dn, yn, ro, do, yo = rel[:, :KN], dist[:, :KN], y[:, :KN], rel[:, KN:], dist[:, KN:], y[:, KN:]
        with torch.autocast(rel.device.type, enabled=False):
            ok, t, w, P, r1, r2, ra, va, a0 = self.candidates(rn, dn, yn)
            k1 = self.k1; yn = torch.where(ok, yn.float(), torch.zeros_like(ra))
            P = torch.stack([clip(P[:, 0], yn[:, :k1], ok[:, :k1]), P[:, 1], clip(P[:, 2], yn, ok), P[:, 3]], -1)
            if base:
                return P
            oo = torch.isfinite(do); yo = torch.where(oo, yo.float(), torch.zeros_like(do, dtype=torch.float32)); c0 = yo[:, :1]
            to, Wo = fit_operator(ro, do, 1)[:2]
            q1 = clip(((yo - c0) * oo * Wo).sum(-1) + c0[:, 0], yo, oo)
            wi = oo / (torch.where(oo, do, torch.ones_like(do)) ** 2 + 1e-12); wi = wi / wi.sum(-1, keepdim=True)
            q2 = ((yo - c0) * wi).sum(-1) + c0[:, 0]
            C = torch.cat([P] + ([y_dir.float()[:, None]] if self.use_dir else []) + [q1[:, None], q2[:, None]], -1)
            sw = w.sum(-1); eps = 1e-7
            rms = lambda r: ((w * r ** 2).sum(-1) / sw).sqrt()
            rho, rho2, rhoa = rms(r1), rms(r2), rms(ra)
            u = (r1 / (rho + eps)[:, None]).clamp(-10, 10)
            fv = torch.cat([squash(u), squash(r2 / (rho + eps)[:, None]), squash(ra / (rhoa + eps)[:, None]), va[..., None]], -1)
            dl = squash((C[:, 1:] - C[:, :1]) / (rho + eps)[:, None]).flatten(1)
            lr = lambda a, b: torch.log((a + eps) / (b + eps)).clamp(-10, 10)
            side = (t * ok[..., None]).sum(1).norm(dim=-1) / ok.sum(-1).clamp(min=1)          # 0: neighbours all around, near 1: all on one side
            oc = ((ro > 0) * torch.tensor([1, 2, 4], device=ro.device)).sum(-1)
            occ = (nn.functional.one_hot(oc, 8) * oo[..., None]).amax(1).sum(-1).float() / 8
            far = torch.where(oo, do, torch.zeros_like(do)).amax(-1); r24 = torch.where(ok, dn, torch.zeros_like(dn)).amax(-1)
            fq = torch.cat([dl, torch.stack([lr(rho2, rho), lr(rhoa * self.f * torch.cosh(a0), rho), a0, 1 / sw, side, occ, lr(far, r24),
                                             lr(r24, torch.where(ok[:, 0], dn[:, 0], r24))], -1)], -1)
            geo = torch.cat([t, t.norm(dim=-1, keepdim=True), w[..., None]], -1)
        z = torch.cat([self.qry(fq)[:, None], self.geo(geo) + self.val(fv)], 1)
        mask = None if bool(ok.all()) else torch.cat([torch.ones_like(ok[:, :1]), ok], 1)[:, None, None, :]
        for b in self.blocks:
            z = b(z, mask)
        with torch.autocast(rel.device.type, enabled=False):
            z = self.n(z.float()); a, o = self.out_a(z[:, 1:])[..., 0] * ok, self.out_q(z[:, 0]); pi = torch.softmax(o[:, :self.M], -1)
            return C[:, 0] + (pi * (C - C[:, :1])).sum(-1) + rho * (1 - 1 / sw) * ((a * u).sum(-1) + o[:, -1])


item0, parse0 = T.make_item, T.parse_head


def make_item(data, rng, s, keep, ni, nq, qmax, nodes=None):
    """with probability P_HOLE a connected region is hidden: the 3-30 % of the nodes nearest to a random node; 30-100 % of the others are encoded"""
    if nodes is None and rng.random() < P_HOLE:
        x = D.normalise(s["coords"])[0]; N = len(x); d = ((x - x[rng.integers(N)]) ** 2).sum(1); n = max(int(rng.uniform(0.03, 0.3) * N), 1)
        o = np.argpartition(d, n) if n < N else np.arange(N); hid, rest = o[:n], o[n:]
        c = min(max(int(rng.uniform(0.3, 1.0) * len(rest)), 4), ni, len(rest))
        it = item0(data, rng, s, keep, ni, nq, qmax, nodes=(np.sort(rng.choice(rest, c, replace=False)), rng.permutation(hid)[:nq]))
        it["wt"] = W_HOLE
        return it
    return item0(data, rng, s, keep, ni, nq, qmax, nodes)


def parse_head(name, d, d_tok):
    return RegionHead(d=d, use_dir="dir" in name.split("_")) if name.startswith("region") else parse0(name, d, d_tok)


def patch():
    T.knn_ch, T.make_item, T.parse_head = knn_both, make_item, parse_head


if __name__ == "__main__":
    patch(); T.main()
