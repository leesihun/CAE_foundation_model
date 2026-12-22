"""Interpolating decoder on top of a trained (frozen) encoder-decoder.

The node decoder returns the value y_i of channel k at every encoded node i. For a query point x_q:
  1. the k nearest encoded nodes that have channel k;
  2. a weighted least-squares polynomial through y_i / s_k with singular weights: at an encoded node it returns y_i;
  3. residuals r_i of the fit, rho = weighted RMS of r_i, u_i = r_i / rho, clipped to [-10, 10];
  4. a small network over the neighbours gives a_i, b, g and
        y_q / s_k = y0 + rho (1 - lam) (sum_i a_i u_i + b) + g (y_dir - y0),      lam = largest weight / sum of weights,
     y_dir = the node decoder queried at x_q (optional). The output layer starts at zero: training starts from step 2.
No name, unit or physical constant enters; a channel that is a polynomial of degree <= deg is returned exactly for g = 0.
At an encoded node rho -> 0, lam -> 1 and y_dir = y_i, so the learned part vanishes and the node value is returned (continuous read-out).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def knn_ch(qx, qk, x, bmask, k, budget=2 ** 25, qb=None, xb=None, least=5):
    """k nearest nodes that have the queried channel. qx (B, Q, 3), qk (B, Q), x (B, N, 3), bmask (B, N, K)
    -> idx (B, Q, k), dist (B, Q, k), inf where a channel has fewer than k nodes.
    qb (B, Q), xb (B, N): body of the queries and of the nodes (optional). Neighbours then come from the body of the query, unless fewer than
    `least` of its nodes have the channel."""
    B, Q, _ = qx.shape
    N = x.shape[1]
    k = min(k, N)
    has = bmask.transpose(1, 2)                                   # (B, K, N)
    bi = torch.arange(B, device=x.device)[:, None]
    step = max(1, budget // (B * N))
    I, D = [], []
    for c in range(0, Q, step):
        d = ((qx[:, c:c + step, None].float() - x[:, None].float()) ** 2).sum(-1)
        h = has[bi, qk[:, c:c + step]]
        if qb is not None:
            same = h & (qb[:, c:c + step, None] == xb[:, None])
            h = torch.where(same.sum(-1, keepdim=True) >= least, same, h)
        d = d.masked_fill(~h, float("inf"))
        t = d.topk(k, dim=-1, largest=False)
        I.append(t.indices); D.append(t.values.sqrt())
    return torch.cat(I, 1), torch.cat(D, 1)


def poly(d, deg):
    x, y, z = d.unbind(-1)
    c = [torch.ones_like(x), x, y, z]
    if deg >= 2:
        c += [x * x, y * y, z * z, x * y, y * z, z * x]
    return torch.stack(c, -1)


@torch.no_grad()
def fit_operator(rel, dist, deg):
    """rel (M, k, 3) = x_i - x_q, dist (M, k). Returns t (M, k, 3) scaled offsets, W0 (M, k) weights of the value at the
    query, R (M, k, k) residual operator, w (M, k) base weights. Neighbours at inf distance get weight 0."""
    ok = torch.isfinite(dist)
    dd = torch.where(ok, dist, torch.zeros_like(dist)).double()
    r = dd.amax(-1, keepdim=True).clamp(min=1e-12)
    t = torch.where(ok[..., None], rel.double() / r[..., None], torch.zeros((), dtype=torch.float64, device=rel.device))
    a = dd / r
    w = torch.exp(-(2 * a) ** 2) / (a ** 2 + 1e-6) * ok
    w = w / w.amax(-1, keepdim=True).clamp(min=1e-300)
    n = ok.sum(-1)[:, None, None]                                 # too few neighbours: lower degree
    P = torch.cat([torch.ones_like(a)[..., None], poly(t, deg)[..., 1:4] * (n >= 5), poly(t, deg)[..., 4:] * (n >= 12)], -1)
    G = torch.einsum("qki,qk,qkj->qij", P, w, P)
    m = G.shape[-1]
    g = torch.diagonal(G, dim1=1, dim2=2)
    sc = (g + 1e-13 * g.sum(-1, keepdim=True) + 1e-300).rsqrt()                                 # unit diagonal; flat directions stay at 0
    G = G * sc[:, :, None] * sc[:, None] + 1e-10 * torch.eye(m, device=G.device, dtype=G.dtype)
    A = torch.cholesky_solve((P * w[..., None]).transpose(1, 2) * sc[..., None], torch.linalg.cholesky(G)) * sc[..., None]   # (M, m, k)
    A[:, 0] = A[:, 0] + (1 - A[:, 0].sum(-1, keepdim=True)) * w / w.sum(-1, keepdim=True)       # constants stay exact
    k = P.shape[1]
    R = torch.eye(k, device=G.device, dtype=G.dtype) - P @ A
    return t.float(), A[:, 0].float(), R.float(), w.float()


class Block(nn.Module):
    def __init__(self, d, h=4):
        super().__init__()
        self.h = h
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))

    def forward(self, x, mask):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        x = x + self.o(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, T, D))
        return x + self.ff(self.n2(x))


def squash(u):
    return torch.stack([u.clamp(-10, 10), u.sign() * u.abs().clamp(max=100).sqrt(), torch.asinh(u)], -1)


class InterpHead(nn.Module):
    def __init__(self, d=96, depth=2, deg=1, k=16, d_tok=128, use_tok=False, use_dir=False):
        super().__init__()
        self.k, self.deg, self.use_tok, self.use_dir = k, deg, use_tok, use_dir
        self.geo = nn.Sequential(nn.Linear(5, d), nn.GELU(), nn.Linear(d, d))
        self.val = nn.Sequential(nn.Linear(3 + 3 * use_dir, d), nn.GELU(), nn.Linear(d, d))
        if use_tok:                                               # neighbour tokens and the identity of the queried channel
            self.tok = nn.Sequential(nn.LayerNorm(d_tok), nn.Linear(d_tok, d))
            self.idn = nn.Linear(d_tok, d)
        self.blocks = nn.ModuleList([Block(d) for _ in range(depth)])
        self.n = nn.LayerNorm(d)
        self.out = nn.Linear(d, 3 if use_dir else 2)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, rel, dist, y, h=None, e=None, y_dir=None, base=False):
        """rel (M, k, 3), dist (M, k), y (M, k) decoded values / s_k, h (M, k, d_tok), e (M, d_tok), y_dir (M,)."""
        M, k = dist.shape
        out = []
        for c in range(0, M, 16384):                              # attention grid limit
            s = slice(c, c + 16384)
            out.append(self._one(rel[s], dist[s], y[s], None if h is None else h[s], None if e is None else e[s],
                                 None if y_dir is None else y_dir[s], base))
        return torch.cat(out)

    def _one(self, rel, dist, y, h, e, y_dir, base):
        ok = torch.isfinite(dist)
        with torch.autocast(rel.device.type, enabled=False):
            t, W, R, w = fit_operator(rel, dist, self.deg)
            y = torch.where(ok, y.float(), torch.zeros_like(y, dtype=torch.float32))
            c0 = y[:, :1]                                         # nearest value: differences keep float32 precision
            yc = (y - c0) * ok
            y0 = (yc * W).sum(-1) + c0[:, 0]
            if base:
                return y0
            r = torch.einsum("qij,qj->qi", R, yc) * ok
            rho = ((w * r ** 2).sum(-1) / w.sum(-1)).sqrt()
            u = (r / (rho + 1e-7)[:, None]).clamp(-10, 10)        # bounded: the correction goes to 0 with rho, i.e. at an encoded node
            f = [squash(u)]
            if self.use_dir:
                dl = (y_dir.float() - y0) / (rho + 1e-7)
                f.append(squash(dl)[:, None].expand(-1, y.shape[1], -1))
            f = torch.cat(f, -1)
        z = self.geo(torch.cat([t, t.norm(dim=-1, keepdim=True), w[..., None]], -1)) + self.val(f)
        if self.use_tok:
            z = z + self.tok(h) + self.idn(e)[:, None]
        mask = None if bool(ok.all()) else ok[:, None, None, :]
        for b in self.blocks:
            z = b(z, mask)
        with torch.autocast(rel.device.type, enabled=False):
            o = self.out(self.n(z.float())) * ok[..., None]
            n = ok.sum(-1).clamp(min=1)
            y1 = y0 + rho * (1 - 1 / w.sum(-1)) * ((o[..., 0] * u).sum(-1) + o[..., 1].sum(-1) / n)
            if self.use_dir:
                y1 = y1 + (o[..., 2].sum(-1) / n) * (y_dir.float() - y0)
        return y1
