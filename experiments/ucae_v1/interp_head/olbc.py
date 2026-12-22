"""OLBC elasticity benchmark of Ariadne (arXiv 2612.19893, Table 1) for the encoder-decoder.

Data: Zenodo records 18377676 (m1 steel), 18377706 (m2 bone), 18377727 (m3 rubber), one fixed square-with-holes mesh
(15,074 nodes). Fields u_x, u_y, s_xx, s_xy, s_yy. Splits and exclusions follow Ariadne's registry.yaml:
  linear (m1 + m2): train = train.nc[0:8192] per material, val = 64 of train.nc[8192:8448] (seed 0), test = test.nc (256)
  rubber (m3):      same, minus the 99 train_exclude members (max |stress| > 1000); test items 34, 77, 138, 223, 231
                    are left out of the metric (251 of 256). A field with any non-finite value is invalid for that
                    item (no loss, no metric): stored here as an all-NaN channel.

  python olbc.py prep  <raw dir with m{1,2,3}_{train,test}.nc>  <out dir>  <Ariadne registry.yaml>
  python olbc.py check <out dir>
"""
import os, sys, time
import numpy as np
import h5py

import data as D
from h5data import sample, NEXT, OUT, Static

FIELDS = ["u_x", "u_y", "s_xx", "s_xy", "s_yy"]
FMAP = [("interior/solution", 0), ("interior/solution", 1), ("interior/cauchystress", 0),
        ("interior/cauchystress", 1), ("interior/cauchystress", 3)]
MATS = {1: "lin", 2: "lin", 3: "rub"}
RUBBER_TEST_EXCLUDE = [34, 77, 138, 223, 231]
N_TRAIN, N_VAL_POOL, N_VAL = 8192, 256, 64


def read_row(h, i):
    xy = h["coordinates"][i]
    pts = np.stack([np.asarray(xy[0, d], np.float64) for d in range(2)], 1).astype(np.float32)
    rows = {}
    out = np.empty((5, len(pts)), np.float32)
    for f, (g, c) in enumerate(FMAP):
        if g not in rows:
            rows[g] = h[g][i]
        out[f] = np.asarray(rows[g][0, c], np.float64)
    return pts, out


def prep(raw, out, registry):
    import yaml
    reg = yaml.safe_load(open(registry, encoding="utf-8"))
    excl = set(int(m) for m in reg["datasets"]["olbc_sqh_rubber"]["train_exclude"]["members"])
    os.makedirs(out, exist_ok=True)
    for k in (1, 2, 3):
        fn = os.path.join(out, f"olbc_m{k}.h5")
        if os.path.exists(fn):
            print("exists", fn); continue
        t0 = time.time()
        with h5py.File(os.path.join(raw, f"m{k}_test.nc"), "r") as h:
            n_test = h["coordinates"].shape[0]
            coords, _ = read_row(h, 0)
            test = np.stack([read_row(h, i)[1] for i in range(n_test)])
        rng = np.random.default_rng(0)
        val_ids = np.sort(N_TRAIN + rng.choice(N_VAL_POOL, N_VAL, replace=False))
        train_ids = np.array([i for i in range(N_TRAIN) if not (k == 3 and 100000 * k + i in excl)])
        with h5py.File(os.path.join(raw, f"m{k}_train.nc"), "r") as h, h5py.File(fn + ".part", "w") as o:
            o["coords"] = coords
            o["test"] = test
            o["test_ids"] = np.arange(n_test)
            o["train_ids"], o["val_ids"] = train_ids, val_ids
            for split, ids in (("val", val_ids), ("train", train_ids)):
                dset = o.create_dataset(split, (len(ids), 5, len(coords)), np.float32, chunks=(1, 5, len(coords)))
                for j, i in enumerate(ids):
                    pts, v = read_row(h, int(i))
                    if j == 0 and not np.array_equal(pts, coords):
                        raise ValueError(f"m{k}: {split} item {i} coordinates differ from the test mesh")
                    dset[j] = v
                    if j % 1000 == 0:
                        print(f"  m{k} {split} {j}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
            o.attrs["fields"] = ",".join(FIELDS)
            o.attrs["material"] = k
        os.replace(fn + ".part", fn)
        print(f"m{k}: train {len(train_ids)} val {len(val_ids)} test {n_test}, {time.time() - t0:.0f}s", flush=True)


def set_scale(kind):
    """Scale statistic s_k of a channel: 'rms' (default) or 'l1', the mean absolute value. One node with a very large
    value can hold most of the RMS (rubber stress: up to 123 x RMS), which pushes all other values of the channel to
    |v| << 1; the mean absolute value keeps them near 1 and leaves the peak to asinh."""
    if kind == "rms":
        return
    if kind != "l1":
        raise ValueError(kind)
    import h5data

    def l1_scale(y):
        f = y[np.isfinite(y)]
        if f.size == 0:
            return 1.0, 0.0
        s = float(np.mean(np.abs(f.astype(np.float64))))
        return (1.0, 1.0) if s == 0 else (s, 0.0)
    D.rms_scale = h5data.rms_scale = l1_scale


def invalidate(v):
    """(5, N) -> copy where a field with any non-finite value is all NaN (Ariadne: invalid (item, field) pair)."""
    v = v.copy()
    bad = ~np.isfinite(v).all(1)
    v[bad] = np.nan
    return v


class Items:
    """Samples built on the fly from the (n, 5, N) array of one dataset."""
    def __init__(self, ds, coords, arrays, ids):
        self.dsn, self.x = ds, np.concatenate([coords, np.zeros((len(coords), 1), np.float32)], 1)
        self.a, self.ids = arrays, ids                   # list of (array, row) pairs, ids = (material, local id)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return [self[j] for j in range(*i.indices(len(self)))]
        k, j = self.ids[int(i)]
        v = invalidate(self.a[k][j])
        return sample(self.dsn, self.x, [(FIELDS[f], NEXT, OUT, v[f]) for f in range(5)])


class OLBCData(D.Data):
    """ds = {'olbc_lin': m1 + m2, 'olbc_rub': m3}; split = train | val | test (test: rubber exclusions applied)."""
    def __init__(self, folder, split, datasets=("olbc_lin", "olbc_rub"), n=0):          # n: first n items per material only (0 = all)
        self.ds = {}
        for name, mats in (("olbc_lin", (1, 2)), ("olbc_rub", (3,))):
            if name not in datasets:
                continue
            arrays, ids, coords = {}, [], None
            t0 = time.time()
            for k in mats:
                with h5py.File(os.path.join(folder, f"olbc_m{k}.h5"), "r") as f:
                    coords = f["coords"][()]
                    arrays[k] = f[split][:n] if n else f[split][()]
                    loc = f[split + "_ids"][:n] if n else f[split + "_ids"][()]
                keep = [j for j in range(len(loc)) if not (split == "test" and k == 3 and int(loc[j]) in RUBBER_TEST_EXCLUDE)]
                ids += [(k, j) for j in keep]
            self.ds[name] = Items(name, coords, arrays, ids)
            print(f"  {split:5s} {name:8s} {len(ids):6d} items  {time.time() - t0:.0f}s", flush=True)
        self.names = list(self.ds)


if __name__ == "__main__":
    if sys.argv[1] == "prep":
        prep(*sys.argv[2:5])
    elif sys.argv[1] == "check":
        for split in ("val", "test"):
            d = OLBCData(sys.argv[2], split)
            for n, it in d.ds.items():
                s = it[0]
                print(n, split, len(it), s["vals"].shape, np.array2string(s["s_true"], precision=3),
                      "nan channels", int((~np.isfinite(s["vals"]).all(0)).sum()))
