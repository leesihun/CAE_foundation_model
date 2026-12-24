"""Encoder, decoder and stage-1 loss (design note 4, 5, 6.1).

Encoder (one, shared by table A and table B):
  h_ik = MLP_v(v_ik) + c_k,   c_k = MLP_c(vbar_k, ell_k) + e_k,   e_k = E[j(k)]   (name table E: n_name x d)
  L pre-LN Transformer blocks of self-attention over the K_i channels of ONE node (channels with B = 0 left out)
  t_i = MHA(q, LN(H), LN(H)): attention pooling with one learned query q -> token t_i (d)
Decoder (one MLP per node, input = token only):
  z <- z + W2 GELU(W1 LN(z) + b1) + b2   (M blocks, hidden 4d)
  o = W_out LN(z) + b_out;   O_i = reshape(o) (n_name x 3)
  channel k uses row j(k) of O_i: (v_hat_ik, vbar_hat_ik, ell_hat_ik); vbar_hat_k, ell_hat_k = mean over I_k
  y_hat_ik = 10^ell_hat_k (sinh v_hat_ik + sinh vbar_hat_k)
"""
from dataclasses import dataclass

import torch
from torch import nn

from general_modules.names import N_NAME


class SmallMLP(nn.Module):
    """First layer -> LayerNorm -> GELU -> second layer (MLP_v: 1 -> d, MLP_c: 2 -> d).
    Always 32-bit: in bf16 the rounding of an input ell alone changes the scale 10^ell by up to 7 %."""
    def __init__(self, n_in, d):
        super().__init__()
        self.fc1, self.norm, self.fc2 = nn.Linear(n_in, d), nn.LayerNorm(d), nn.Linear(d, d)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return self.fc2(nn.functional.gelu(self.norm(self.fc1(x))))


class ChannelBlock(nn.Module):
    """Pre-LN Transformer block over the channels of one node: H' = H + MHA(LN H); H = H' + MLP(LN H')."""
    def __init__(self, d, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h, pad):
        x = self.norm1(h)
        h = h + self.attn(x, x, x, key_padding_mask=pad, need_weights=False)[0]
        return h + self.mlp(self.norm2(h))


def heads_of(d, head_size):
    h = max(1, d // head_size)
    if d % h:
        raise ValueError(f"token size {d} is not divisible into {h} heads of size {head_size}")
    return h


class Encoder(nn.Module):
    def __init__(self, d, blocks, head_size, n_name=N_NAME):
        super().__init__()
        heads = heads_of(d, head_size)
        self.mlp_v, self.mlp_c = SmallMLP(1, d), SmallMLP(2, d)
        self.E = nn.Parameter(0.02 * torch.randn(n_name, d))           # name table, small random start
        self.blocks = nn.ModuleList(ChannelBlock(d, heads) for _ in range(blocks))
        self.pool_norm = nn.LayerNorm(d)
        self.query = nn.Parameter(0.02 * torch.randn(1, 1, d))          # q, the same for every node
        self.pool = nn.MultiheadAttention(d, heads, batch_first=True)

    def forward(self, pack):
        """Pack -> tokens (R, d), one per node row."""
        c = self.mlp_c(torch.stack([pack.ch_vbar, pack.ch_ell], -1)) + self.E[pack.ch_name]     # (C, d)
        h = self.mlp_v(pack.row_v.unsqueeze(-1)) + c[pack.row_ch]                                  # (R, Kmax, d)
        pad = ~pack.row_mask                                                                         # B = 0: left out
        for block in self.blocks:
            h = block(h, pad)
        x = self.pool_norm(h)
        t = self.pool(self.query.expand(h.shape[0], 1, -1), x, x, key_padding_mask=pad, need_weights=False)[0]
        return t[:, 0]                                                                               # (R, d)


class DecoderBlock(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm, self.fc1, self.fc2 = nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(self, z):
        return z + self.fc2(nn.functional.gelu(self.fc1(self.norm(z))))


class Decoder(nn.Module):
    def __init__(self, d, blocks, n_name=N_NAME):
        super().__init__()
        self.n_name = n_name
        self.blocks = nn.ModuleList(DecoderBlock(d) for _ in range(blocks))
        self.norm = nn.LayerNorm(d)
        self.out = nn.Linear(d, 3 * n_name)

    def forward(self, t):
        """tokens (R, d) -> O (R, n_name, 3): (normalized value, mean input, scale input) for every name."""
        z = t
        for block in self.blocks:
            z = block(z)
        with torch.autocast(z.device.type, enabled=False):          # 32-bit output, same reason as SmallMLP
            return self.out(self.norm(z.float())).reshape(t.shape[0], self.n_name, 3)


@dataclass
class Reconstruction:
    v_hat: torch.Tensor          # (R, Kmax) normalized values
    vbar_node: torch.Tensor      # (R, Kmax) mean input of each node (before the channel mean)
    ell_node: torch.Tensor       # (R, Kmax) scale input of each node
    vbar_ch: torch.Tensor       # (C,) channel mean over I_k
    ell_ch: torch.Tensor        # (C,)


def channel_mean(values, pack):
    """values (R, Kmax) -> (C,) mean over the nodes I_k of every channel (masked slots ignored)."""
    idx = pack.row_ch[pack.row_mask]
    C = len(pack.ch_name)
    total = values.new_zeros(C).index_add(0, idx, values[pack.row_mask])
    count = values.new_zeros(C).index_add(0, idx, torch.ones_like(values[pack.row_mask]))
    return total / count.clamp(min=1)


class UCAE(nn.Module):
    def __init__(self, d=128, encoder_blocks=2, decoder_blocks=2, head_size=16, n_name=N_NAME):
        super().__init__()
        self.settings = dict(d=d, encoder_blocks=encoder_blocks, decoder_blocks=decoder_blocks, head_size=head_size,
                             n_name=n_name)
        self.encoder = Encoder(d, encoder_blocks, head_size, n_name)
        self.decoder = Decoder(d, decoder_blocks, n_name)

    @staticmethod
    def from_config(cfg, n_name=N_NAME):
        return UCAE(cfg["latent_dim"], cfg["encoder_blocks"], cfg["decoder_blocks"], cfg["head_size"], n_name)

    def encode(self, pack):
        return self.encoder(pack)

    def decode_rows(self, tokens, pack):
        """tokens (R, d) -> (R, Kmax, 3): the rows j(k) of O_i for the channels of each node row."""
        o_all = self.decoder(tokens)
        j = pack.ch_name[pack.row_ch]                                                  # (R, Kmax)
        return o_all.gather(1, j.unsqueeze(-1).expand(-1, -1, 3))

    def reconstruct(self, pack, chunk=0):
        """Encode and decode every node row; chunk > 0 runs the rows in pieces (memory only, same result)."""
        R = pack.n_rows
        step = chunk if chunk > 0 else max(R, 1)
        parts = [self.decode_rows(self.encode(p), p) for p in (pack.rows(s, s + step) for s in range(0, R, step))]
        out = torch.cat(parts, 0)
        v_hat, vbar_node, ell_node = out.unbind(-1)
        return Reconstruction(v_hat, vbar_node, ell_node, channel_mean(vbar_node, pack), channel_mean(ell_node, pack))


def decoded_values(rec, pack):
    """y_hat (R, Kmax) with the DECODED channel mean and scale; 0 at masked slots. Computed in float64."""
    ch = pack.row_ch
    ell, vbar = rec.ell_ch.double()[ch], rec.vbar_ch.double()[ch]
    y = torch.pow(10.0, ell) * (torch.sinh(rec.v_hat.double()) + torch.sinh(vbar))
    return torch.where(pack.row_mask, y, torch.zeros_like(y))


def table_losses(rec, pack, lambda_vbar=1.0, lambda_ell=1.0):
    """Design note 6.1. Per channel: mean over I_k of (v_hat - v)^2 + lambda_vbar (vbar_hat_ik - vbar_k)^2
    + lambda_ell (ell_hat_ik - ell_k)^2 with the PER-NODE vbar_hat_ik, ell_hat_ik. Per table: mean over its channels.
    Returns (T,) table losses and a dict of the three terms (mean over the tables, for the log)."""
    ch = pack.row_ch
    terms = [(rec.v_hat - pack.row_v) ** 2, (rec.vbar_node - pack.ch_vbar[ch]) ** 2,
             (rec.ell_node - pack.ch_ell[ch]) ** 2]
    per_ch = [channel_mean(t, pack) for t in terms]
    T = pack.n_tables
    n_ch = per_ch[0].new_zeros(T).index_add(0, pack.ch_table, torch.ones_like(per_ch[0]))

    def per_table(x):
        return x.new_zeros(T).index_add(0, pack.ch_table, x) / n_ch.clamp(min=1)

    tv, tb, tl = (per_table(x) for x in per_ch)
    return tv + lambda_vbar * tb + lambda_ell * tl, dict(v=tv.mean(), vbar=tb.mean(), ell=tl.mean())


def stage1_loss(model, batch, lambda_vbar=1.0, lambda_ell=1.0):
    """L = mean over the samples of (L^A + L^B). Returns the loss and a dict of parts for the log."""
    S = batch.n_samples
    loss_a, parts_a = table_losses(model.reconstruct(batch.pack_a), batch.pack_a, lambda_vbar, lambda_ell)
    loss_b, parts_b = table_losses(model.reconstruct(batch.pack_b), batch.pack_b, lambda_vbar, lambda_ell)
    per_sample = loss_a.new_zeros(S).index_add(0, batch.pack_a.table_sample, loss_a)
    per_sample = per_sample.index_add(0, batch.pack_b.table_sample, loss_b)
    parts = dict(A=loss_a.mean(), B=loss_b.mean(), **{f"A_{k}": v for k, v in parts_a.items()},
                 **{f"B_{k}": v for k, v in parts_b.items()})
    return per_sample.mean(), parts
