"""ex5: does a neighbourhood that mixes the plate and the rigid body explain the error of the polynomial fit at hidden nodes?
True values, half of the nodes hidden, degree 2 through 24 neighbours: all nodes / split by neighbourhoods of one or two bodies / neighbours of the same body only."""
import sys, os
import numpy as np, h5py, torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "interp_head"))
from head import fit_operator
import h5data
torch.set_num_threads(4)
p = "C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/dataset/deterministic/ex5_deforming_plate_infer.h5"
ds = h5data.READERS["ex5"](h5py.File(p, "r"))
names = None; E = {}
with h5py.File(p, "r") as h:
    keys = sorted(h["data"].keys(), key=int); T = h["data"][keys[0]]["nodal_data"].shape[1]
    for j, k in enumerate(keys):
        e = h["data"][k]["mesh_edge"][:]
        s = ds[j * (T - 1) + 200]; x = np.asarray(s["coords"], np.float64); N = len(x)
        nc, lab = connected_components(coo_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(N, N)), directed=False)
        perm = np.random.default_rng([1, j]).permutation(N); held, kept = perm[:N // 2], perm[N // 2:]
        d = np.linalg.norm(x[held][:, None] - x[kept][None], axis=-1)
        same = lab[held][:, None] == lab[kept][None]
        cols = [c for c in range(s["vals"].shape[1]) if np.isfinite(s["vals"][:, c]).all() and np.any(s["vals"][:, c])]
        res = {}
        for mode, dd in (("all", d), ("same", np.where(same, d, np.inf))):
            I = np.argsort(dd, 1)[:, :24]; D = np.take_along_axis(dd, I, 1)
            _, W, _, _ = fit_operator(torch.from_numpy(x[kept][I] - x[held][:, None]), torch.from_numpy(D), 2)
            res[mode] = (I, W.numpy().astype(np.float64))
        mixed = np.take_along_axis(~same, res["all"][0], 1).any(1)
        for c in cols:
            y = s["vals"][:, c].astype(np.float64); t = y[held]; nm = f"{h5data.VOCAB[s['names'][c]]}({h5data.STATE_TXT[s['states'][c]]})"
            a = E.setdefault(nm, np.zeros(6))
            ea, es = (np.abs((y[kept][res[m][0]] * res[m][1]).sum(1) - t) for m in ("all", "same"))
            a += [ea.sum(), np.abs(t).sum(), ea[mixed].sum(), es.sum(), es[mixed].sum(), 1]
        if j < 3: print(f"trajectory {k}: N {N}, bodies {nc}, sizes {np.bincount(lab)}, share of hidden nodes with mixed neighbours {mixed.mean():.2f}")
        E.setdefault("_mix", []).append(mixed.mean())
print(f"mean share of hidden nodes with mixed neighbours {np.mean(E.pop('_mix')):.3f}")
print("channel: rel-L1 % all | share of that error at nodes with mixed neighbours | rel-L1 % with neighbours of the same body only")
for n, a in E.items():
    print(f"{n:24s} {100*a[0]/a[1]:7.2f}   {a[2]/a[0]:.2f}   {100*a[3]/a[1]:7.2f}")
