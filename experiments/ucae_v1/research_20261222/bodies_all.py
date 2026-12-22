"""Bodies (connected components of the mesh) in the neighbourhoods of hidden nodes. True values, half of the nodes hidden, degree 2, 24 neighbours.
Neighbours: all / body of the hidden node itself (needs a label of the query) / body of the nearest encoded node (needs labels of the encoded nodes only).
usage: python bodies_all.py ex5 [n_items]"""
import sys, os
import numpy as np, h5py, torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "interp_head"))
from head import fit_operator
import h5data
torch.set_num_threads(3)
S = sys.argv[1]; n_it = int(sys.argv[2]) if len(sys.argv) > 2 else 20
p = f"C:/Users/Lee/Desktop/Huni/AI-CAE4ALL/dataset/deterministic/{h5data.FILES[S]}_infer.h5"
f = h5py.File(p, "r"); ds = h5data.READERS[S](f); keys = h5data.keys_of(f); per = len(ds) // len(keys)
E, mix, wrong, nb = {}, [], [], []
for t in np.unique(np.linspace(0, len(keys) - 1, min(n_it, len(keys))).round().astype(int)):
    e = f["data"][keys[t]]["mesh_edge"][:]; s = ds[int(t) * per + per // 2]; x = np.asarray(s["coords"], np.float64); N = len(x)
    nc, lab = connected_components(coo_matrix((np.ones(e.shape[1]), (e[0], e[1])), shape=(N, N)), directed=False); nb.append(nc)
    perm = np.random.default_rng([1, int(t)]).permutation(N); held, kept = perm[:N // 2][:20000], perm[N // 2:]
    D0, I0 = cKDTree(x[kept]).query(x[held], 24); near = lab[kept][I0[:, 0]]
    def by_body(body):
        D, I = np.full(D0.shape, np.inf), np.zeros_like(I0)
        for b in np.unique(body):
            c = np.where(lab[kept] == b)[0]; q = np.where(body == b)[0]; m = min(24, len(c))
            if m == 0: D[q], I[q] = D0[q], I0[q]; continue
            d, i = cKDTree(x[kept][c]).query(x[held][q], m); D[q, :m], I[q, :m] = d.reshape(len(q), -1), c[i.reshape(len(q), -1)]
        return D, I
    sets = dict(all=(D0, I0)) if nc == 1 else dict(all=(D0, I0), own=by_body(lab[held]), near=by_body(near))
    W = {m: fit_operator(torch.from_numpy(x[kept][I] - x[held][:, None]), torch.from_numpy(D), 2)[1].numpy().astype(np.float64) for m, (D, I) in sets.items()}
    mix.append((lab[kept][I0] != lab[held][:, None]).any(1).mean()); wrong.append((near != lab[held]).mean())
    for c in range(s["vals"].shape[1]):
        y = s["vals"][:, c].astype(np.float64)
        if not np.isfinite(y).all() or not np.any(y): continue
        nm = h5data.VOCAB[s["names"][c]] + "(" + str(h5data.STATE_TXT[s["states"][c]]) + ")"; a = E.setdefault(nm, np.zeros(4)); a[0] += np.abs(y[held]).sum()
        for q, m in enumerate(("all", "own", "near")):
            D, I = sets.get(m, sets["all"]); a[q + 1] += np.abs((y[kept][I] * W.get(m, W["all"])).sum(1) - y[held]).sum()
print(f"{S}: {len(nb)} meshes, bodies {sorted(set(nb))}, hidden nodes with mixed neighbours {np.mean(mix):.3f}, body of the nearest node wrong {np.mean(wrong):.4f}")
for n, a in E.items(): print(f"   {n:22s} rel-L1 %: all {100*a[1]/a[0]:7.3f}  own body {100*a[2]/a[0]:7.3f}  body of nearest node {100*a[3]/a[0]:7.3f}")
