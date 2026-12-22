"""Interpolating decoder that mixes several exact interpolants and learns the rest.

Neighbours, singular weights and the residual operator are those of head.py. For a query point x_q and channel k, with y_i the values
(in units of the channel scale s_k) that the node decoder returns at the nearest encoded nodes:
  candidates  P_1 polynomial of degree 1 through y_i                P_3 polynomial of degree 2 through y_i
              P_2 the same through asinh(y_i / f), mapped back      P_4 the same through asinh(y_i / f), mapped back
              P_5 the node decoder queried at x_q (optional)
  y_q / s_k = sum_m pi_m P_m + rho (1 - lam) (sum_i a_i u_i + b)
pi = softmax of five logits, a_i and b come from one small attention network over the neighbours and one query token. u_i, rho, lam as in
head.py. Every candidate returns y_i at an encoded node and the learned part vanishes there, so the read-out stays exact and continuous.
A smooth channel is served by the raw polynomials, a channel with narrow peaks by the asinh ones; no name or unit enters.
"""
import torch
import torch.nn as nn

from head import Block, fit_operator, squash


class MixHead(nn.Module):
    def __init__(self, d=96, depth=2, k1=16, k=24, f=3.0, d_tok=128, use_tok=False, use_dir=True):
        super().__init__()
        self.k, self.k1, self.f, self.use_tok, self.use_dir, self.deg = k, k1, f, use_tok, use_dir, 2
        self.M = 4 + use_dir
        self.geo = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.val = nn.Sequential(nn.Linear(3 * 3 + 1, d), nn.GELU(), nn.Linear(d, d))        # u of degree 1, degree 2, asinh space; level
        self.qry = nn.Sequential(nn.Linear(3 * (self.M - 1) + 4, d), nn.GELU(), nn.Linear(d, d))
        if use_tok:
            self.tok = nn.Sequential(nn.LayerNorm(d_tok), nn.Linear(d_tok, d))
            self.idn = nn.Linear(d_tok, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(depth)])
        self.n = nn.LayerNorm(d)
        self.out_a = nn.Linear(d, 1)
        self.out_q = nn.Linear(d, self.M + 1)
        for o in (self.out_a, self.out_q):
            nn.init.zeros_(o.weight); nn.init.zeros_(o.bias)

    def forward(self, rel, dist, y, h=None, e=None, y_dir=None, base=False, memo=None):
        """rel (Q, k, 3), dist (Q, k), y (Q, k) decoded values / s_k, h (Q, k, d_tok), e (Q, d_tok), y_dir (Q,).
        base=True: the four polynomial candidates (Q, 4). memo: dict that belongs to these inputs; heads with the same k share the fits."""
        out = []
        for c in range(0, dist.shape[0], 16384):
            s = slice(c, c + 16384)
            out.append(self._one(rel[s], dist[s], y[s], None if h is None else h[s], None if e is None else e[s],
                                 None if y_dir is None else y_dir[s], base, None if memo is None else (memo, (self.k, self.k1, self.f, c))))
        return torch.cat(out)

    def candidates(self, rel, dist, y):
        ok = torch.isfinite(dist); k1 = min(self.k1, dist.shape[1]); f = self.f
        y = torch.where(ok, y.float(), torch.zeros_like(y, dtype=torch.float32))
        t, W2, R2, w = fit_operator(rel, dist, 2)
        _, W1, R1, _ = fit_operator(rel[:, :k1], dist[:, :k1], 1)
        W1 = nn.functional.pad(W1, (0, dist.shape[1] - k1))
        va = torch.asinh(y / f)
        c0, a0 = y[:, :1], va[:, :1]                              # differences to the nearest value keep float32 precision
        yc, ac = (y - c0) * ok, (va - a0) * ok

        def back(v, n):                                           # may leave the range of the neighbours by half that range
            lo, hi = ac[:, :n].amin(1), ac[:, :n].amax(1); m = 0.5 * (hi - lo)
            return f * torch.sinh(a0[:, 0] + torch.minimum(torch.maximum(v, lo - m), hi + m))
        P = torch.stack([(yc * W1).sum(-1) + c0[:, 0], back((ac * W1).sum(-1), k1),
                         (yc * W2).sum(-1) + c0[:, 0], back((ac * W2).sum(-1), y.shape[1])], -1)
        r1 = nn.functional.pad(torch.einsum("qij,qj->qi", R1, yc[:, :k1]) * ok[:, :k1], (0, dist.shape[1] - k1))
        r2 = torch.einsum("qij,qj->qi", R2, yc) * ok
        ra = nn.functional.pad(torch.einsum("qij,qj->qi", R1, ac[:, :k1]) * ok[:, :k1], (0, dist.shape[1] - k1))
        return ok, t, w, P, r1, r2, ra, va * ok, a0[:, 0]

    def _one(self, rel, dist, y, h, e, y_dir, base, memo=None):
        with torch.autocast(rel.device.type, enabled=False):
            if memo is None:
                c = self.candidates(rel, dist, y)
            else:                                                 # the fits have no trainable part
                if memo[1] not in memo[0]:
                    memo[0][memo[1]] = self.candidates(rel, dist, y)
                c = memo[0][memo[1]]
            ok, t, w, P, r1, r2, ra, va, a0 = c
            if base:
                return P
            sw = w.sum(-1); eps = 1e-7
            rms = lambda r: ((w * r ** 2).sum(-1) / sw).sqrt()
            rho, rho2, rhoa = rms(r1), rms(r2), rms(ra)
            u = (r1 / (rho + eps)[:, None]).clamp(-10, 10)        # bounded: the correction goes to 0 with rho, i.e. at an encoded node
            fv = torch.cat([squash(u), squash(r2 / (rho + eps)[:, None]), squash(ra / (rhoa + eps)[:, None]), va[..., None]], -1)
            C = torch.cat([P, y_dir.float()[:, None]], -1) if self.use_dir else P
            dl = squash((C[:, 1:] - C[:, :1]) / (rho + eps)[:, None]).flatten(1)
            lr = lambda a, b: torch.log((a + eps) / (b + eps)).clamp(-10, 10)
            fq = torch.cat([dl, torch.stack([lr(rho2, rho), lr(rhoa * self.f * torch.cosh(a0), rho), a0, 1 / sw], -1)], -1)
            geo = torch.cat([t, t.norm(dim=-1, keepdim=True), w[..., None]], -1)
        z, q = self.geo(geo) + self.val(fv), self.qry(fq)
        if self.use_tok:
            z, q = z + self.tok(h), q + self.idn(e)
        z = torch.cat([q[:, None], z], 1)
        mask = None if bool(ok.all()) else torch.cat([torch.ones_like(ok[:, :1]), ok], 1)[:, None, None, :]
        for b in self.blocks:
            z = b(z, mask)
        with torch.autocast(rel.device.type, enabled=False):
            z = self.n(z.float())
            a, o = self.out_a(z[:, 1:])[..., 0] * ok, self.out_q(z[:, 0])
            pi = torch.softmax(o[:, :self.M], -1)
            y0 = P[:, 0] + (pi * (C - P[:, :1])).sum(-1)
            return y0 + rho * (1 - 1 / sw) * ((a * u).sum(-1) + o[:, -1])
