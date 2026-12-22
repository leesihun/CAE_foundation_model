"""A batch holding an all-NaN OLBC item (m2 train 7016) must give a finite loss and gradients.
python check_nan_item.py <olbc dir>"""
import sys
import numpy as np
import torch
import h5data as H
import olbc
import data as D
from model import UCAE
from train import loss_fn

d = olbc.OLBCData(sys.argv[1], "train", datasets=("olbc_lin",))
it = d.ds["olbc_lin"]
pos = it.ids.index((2, 7016))
rng = np.random.default_rng(0)
items = [d.item(rng, it[pos], ni=2048, nq=512, qmax=2048, recon=True), d.item(rng, it[0], ni=2048, nq=512, qmax=2048, recon=True)]
print("nan item: channels visible", items[0]["enc_tag"].sum(), "queries", len(items[0]["qk"]))
b = D.collate(items, "cuda")
torch.manual_seed(0)
m = UCAE(len(H.VOCAB), use_proc=False, n_states=H.N_STATES).cuda()
loss, lv, ls = loss_fn(m, b)
loss.backward()
g = sum(p.grad.abs().sum().item() for p in m.parameters() if p.grad is not None)
print("loss", loss.item(), "lv", lv, "ls", ls, "grad finite", np.isfinite(g))
