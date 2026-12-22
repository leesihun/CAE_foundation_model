"""Trained heads (no retraining) with the neighbour search restricted to the body of the query node.
Body = connected component of the mesh (h5data.bodies); the label is used by the search only, no network reads it.
usage: python eval_body.py <head run dir> <set> <n_items> <all|own> [heads ...]      writes <run dir>/body_<set>_<all|own>.json"""
import json, os, sys
import torch
import data as D, h5data, train_head as T

run, S, n, mode = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
torch.set_num_threads(2); torch.cuda.set_per_process_memory_fraction(0.5)
a = json.load(open(os.path.join(run, "args.json"))); dev = "cuda"
m, ar = T.load_base(a["run"], dev)
names = sys.argv[5:] or ["mix_k24", "mix_k24_dir"]
heads = {k: T.parse_head(k, a["d"], m.d).to(dev) for k in a["heads"] if k in names}
sd = torch.load(os.path.join(run, "head.pt"), map_location=dev)
for k in heads:
    heads[k].load_state_dict(sd[k]); heads[k].eval()
da = h5data.H5Data([S], "infer", a["h5"]); da.unk = D.UNK
r = T.evaluate(m, heads, da, not a["fp32"], n, dev=dev, body=mode == "own")
json.dump(r, open(os.path.join(run, f"body_{S}_{mode}.json"), "w"), indent=1)
