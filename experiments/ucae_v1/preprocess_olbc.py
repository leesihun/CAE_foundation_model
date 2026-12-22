"""OLBC elasticity-squarehollow (Mousavi et al., ICML 2026; Zenodo 18377676/18377706/18377727), as used by Ariadne.

SUPERSEDED (2026-12-22) by olbc.py for every comparison with Ariadne. This script cuts its own training and test
sets out of the official test.nc files (m1, m2: 205 / 51, m3: 166 / 42), drops rubber samples with non-finite
stress as a whole and does not apply Ariadne's exclusion of high-stress samples. Its pickles (olbc_m1/2/3) and the
runs olbc_scratch / olbc_finetune are a small-data forward-prediction test; their "test" numbers are not results on
the official test split and must not be quoted next to Ariadne's.

Fixed square-with-holes mesh (15,074 nodes, [-1, 1]^2), 8 random boundary segments per sample with free / traction /
clamped / prescribed-displacement conditions. Per component c in {x, y}: Dirichlet nodes and values (= u_c there), Neumann
nodes and values (traction, nondimensionalised by Sigma; free boundary = 0).
Units: tractions and stresses are taken as multiples of Sigma (m1 steel 100 MPa, m2 bone 10 MPa, m3 rubber 50 MPa), which
is consistent with u ~ Sigma/E; displacements are in the units of the domain. E, nu from the paper's Lame parameters.

Channels: ubar_x, ubar_y, t_x, t_y (next, input), E, nu (none, input); u_x, u_y, s_xx, s_xy, s_yy (next, response).
"""
import sys, pickle
import numpy as np
import h5py

from preprocess import CACHE, NEXT, NONE, IN, OUT, split

SRC = "D:/CAE_datasets_raw/ariadne_olbc/"
NAMES_OLBC = ["ubar_x", "ubar_y", "t_x", "t_y", "E", "nu", "u_x", "u_y", "s_xx", "s_xy", "s_yy"]
MAT = {  # lambda, mu [Pa], Sigma [Pa]
    "m1": (115e9, 76.9e9, 100e6),
    "m2": (5.77e9, 3.85e9, 10e6),
    "m3": (1e9, 0.01e9, 50e6),
}


def load(material, fname, n_max=None):
    lam, mu, sig = MAT[material]
    E = mu * (3 * lam + 2 * mu) / (lam + mu)
    nu = lam / (2 * (lam + mu))
    out = []
    with h5py.File(SRC + f"{material}_{fname}", "r") as f:
        n = f["coordinates"].shape[0] if n_max is None else min(n_max, f["coordinates"].shape[0])
        for i in range(n):
            c = f["coordinates"][i, 0]
            xyz = np.stack([np.asarray(c[0]), np.asarray(c[1]), np.zeros(len(c[0]))], 1)
            N = len(xyz)
            sol = f["interior/solution"][i, 0]
            st = f["interior/cauchystress"][i, 0]
            if not all(np.isfinite(np.asarray(a)).all() for a in st):
                continue                                         # m3 has NaN stress at a few nodes in some samples
            cols = []
            for comp, cn in [("0", "x"), ("1", "y")]:
                d = f[f"boundaries/{comp}/dirichlet"]
                idx = np.asarray(d["indices"][i, 0, 0]).astype(int); g = np.asarray(d["g"][i, 0, 0])
                v = np.full(N, np.nan); v[idx] = g
                cols.append(("ubar_" + cn, NEXT, IN, v))
            for comp, cn in [("0", "x"), ("1", "y")]:
                nm = f[f"boundaries/{comp}/neumann"]
                idx = np.asarray(nm["indices"][i, 0, 0]).astype(int); g = np.asarray(nm["g"][i, 0, 0])
                v = np.full(N, np.nan); v[idx] = g * sig
                cols.append(("t_" + cn, NEXT, IN, v))
            cols += [("E", NONE, IN, np.full(N, E)), ("nu", NONE, IN, np.full(N, nu)),
                     ("u_x", NEXT, OUT, np.asarray(sol[0])), ("u_y", NEXT, OUT, np.asarray(sol[1])),
                     ("s_xx", NEXT, OUT, np.asarray(st[0]) * sig), ("s_xy", NEXT, OUT, np.asarray(st[1]) * sig),
                     ("s_yy", NEXT, OUT, np.asarray(st[3]) * sig)]
            out.append(dict(ds=f"olbc_{material}", coords=xyz.astype(np.float32),
                            vals=np.stack([c[3] for c in cols], 1).astype(np.float32),
                            names_str=[c[0] for c in cols], states=np.array([c[1] for c in cols]),
                            role=np.array([c[2] for c in cols])))
    return out


if __name__ == "__main__":
    # small-data setting: test.nc (256 per material) split 200 train / rest test, seed 0
    for m in sys.argv[1:] or ["m1", "m2", "m3"]:
        s = load(m, "test.nc")
        tr, te = split(len(s), frac=0.2)
        d = {"train": [x for j, x in enumerate(s) if j in tr], "test": [x for j, x in enumerate(s) if j in te]}
        with open(CACHE + f"olbc_{m}.pkl", "wb") as fh:
            pickle.dump(d, fh, protocol=4)
        print(m, "train", len(d["train"]), "test", len(d["test"]), "K", d["train"][0]["vals"].shape[1], flush=True)
