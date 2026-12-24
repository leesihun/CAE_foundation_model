"""Batching: all tables of one kind (A or B) of a batch, flattened to node rows for the channel attention.

Nodes are the batch dimension of the channel attention: one row = one node of one table, its channels on a padded
channel axis with a mask (row_mask = Boolean B). Nodes without any value in a table are skipped for that table.
Every channel of every table gets one global channel index (ch_*), used for the channel vector c_k, for the decoder's
channel mean over I_k and for the loss.
"""
from dataclasses import dataclass, fields

import numpy as np
import torch


@dataclass
class Pack:
    ch_name: torch.Tensor       # (C,) long  closed-name index j(k) of every channel
    ch_vbar: torch.Tensor       # (C,) float mean input vbar_k
    ch_ell: torch.Tensor        # (C,) float scale input ell_k
    ch_table: torch.Tensor      # (C,) long  table of the channel (0 ... T-1)
    table_sample: torch.Tensor   # (T,) long  sample of the table
    row_ch: torch.Tensor        # (R, Kmax) long  global channel index of every slot (padding: 0, masked)
    row_v: torch.Tensor          # (R, Kmax) float normalized values v_ik (0 where masked)
    row_mask: torch.Tensor       # (R, Kmax) bool  B_ik (False = no value or padding)
    row_table: torch.Tensor      # (R,) long  table of the row
    row_node: torch.Tensor       # (R,) long  node index of the row within its table

    @property
    def n_tables(self):
        return len(self.table_sample)

    @property
    def n_rows(self):
        return self.row_v.shape[0]

    def to(self, device, non_blocking=False):
        return Pack(**{f.name: getattr(self, f.name).to(device, non_blocking=non_blocking) for f in fields(self)})

    def pin_memory(self):
        """Called by the DataLoader with pin_memory=True (faster, asynchronous copies to the GPU)."""
        return Pack(**{f.name: getattr(self, f.name).pin_memory() for f in fields(self)})

    def rows(self, start, stop):
        """The rows start ... stop-1 (channel tensors unchanged); used to run the encoder in chunks."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        for name in ("row_ch", "row_v", "row_mask", "row_table", "row_node"):
            out[name] = out[name][start:stop]
        return Pack(**out)


def make_pack(tables, table_sample=None):
    """tables: list of Normalized (one kind, A or B). table_sample: sample index of every table (default 0, 1, ...)."""
    T = len(tables)
    table_sample = np.arange(T) if table_sample is None else np.asarray(table_sample)
    kmax = max(t.K for t in tables)
    keeps = [t.B.any(1) for t in tables]
    R = int(sum(k.sum() for k in keeps))
    row_ch = np.zeros((R, kmax), np.int64)
    row_v = np.zeros((R, kmax), np.float32)
    row_mask = np.zeros((R, kmax), bool)
    row_table = np.zeros(R, np.int64)
    row_node = np.zeros(R, np.int64)
    names, vbar, ell, ch_table = [], [], [], []
    r = c = 0
    for t, (tab, keep) in enumerate(zip(tables, keeps)):
        n, K = int(keep.sum()), tab.K
        nodes = np.flatnonzero(keep)
        row_ch[r:r + n, :K] = c + np.arange(K)
        row_v[r:r + n, :K] = np.where(tab.B[nodes], tab.v[nodes], 0.0)
        row_mask[r:r + n, :K] = tab.B[nodes]
        row_table[r:r + n] = t
        row_node[r:r + n] = nodes
        names.append(tab.names)
        vbar.append(tab.vbar)
        ell.append(tab.ell)
        ch_table.append(np.full(K, t))
        r += n
        c += K
    cat = np.concatenate
    return Pack(torch.from_numpy(cat(names).astype(np.int64)), torch.from_numpy(cat(vbar).astype(np.float32)),
                torch.from_numpy(cat(ell).astype(np.float32)), torch.from_numpy(cat(ch_table).astype(np.int64)),
                torch.from_numpy(table_sample.astype(np.int64)), torch.from_numpy(row_ch), torch.from_numpy(row_v),
                torch.from_numpy(row_mask), torch.from_numpy(row_table), torch.from_numpy(row_node))


@dataclass
class Batch:
    """S samples: pack_a holds their tables A, pack_b their tables B."""
    pack_a: Pack
    pack_b: Pack
    n_samples: int

    def to(self, device, non_blocking=False):
        return Batch(self.pack_a.to(device, non_blocking), self.pack_b.to(device, non_blocking), self.n_samples)

    def pin_memory(self):
        return Batch(self.pack_a.pin_memory(), self.pack_b.pin_memory(), self.n_samples)


def make_batch(samples):
    """samples: list of (Normalized table A, Normalized table B)."""
    return Batch(make_pack([a for a, _ in samples]), make_pack([b for _, b in samples]), len(samples))
