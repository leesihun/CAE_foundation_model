"""Reads the structural .h5 files and turns them into tables (design note 1-2, appendix A).

File format (AI-CAE4ALL mesh HDF5):
  root attribute unit_system = "SI"
  metadata/feature_names       one name per row: a name of names.NAMES, or an ignored label row (IGNORED_ROWS)
  data/{id}/nodal_data         float32, rows x times x nodes; NaN = no value (B = 0), 0 is a value
  data/{id}/mesh_edge          (not read here)
Every row holds the value AT time n, results and conditions alike. Time 0 is stored: the unloaded state of a static
analysis, the initial condition of a transient one. Coordinates x, y, z are read at time 0.

  table A at time n          physics field at time n                               (names.TABLE_A_NAMES)
  table B of step n -> n+1   coordinates + condition rows at time n+1              (names.TABLE_B_NAMES)
  stage-1 pair at time n     table A at n and table B of the step that leads to n (n-1 -> n; 0 -> 1 for n = 0)
A table is (closed-name indices K, values N x K, Boolean B N x K); channels without any value are dropped.

Training file = <name>.h5, validation file = <name>_infer.h5 in dataset_dir. Training analyses that are byte-identical
to a validation analysis or to an earlier training analysis are dropped; the kept list is cached in `cache_dir`.

Data cache (use_data_cache): the h5 files are compressed in chunks that span many nodes and times, so reading a few
nodes of one analysis decompresses far more than it uses. The cache holds the same float32 values uncompressed, one flat
file per h5 file, arranged so that a training sample is ONE short contiguous read (also fast on a hard disk):
  - per analysis times x nodes x rows, with the nodes in a fixed random order (node_order). `count` consecutive nodes
    from a random start are then `count` random nodes of the mesh;
  - x, y, z are repeated at every time (their time-0 values), so one time holds everything of a stage-1 pair at n >= 1;
  - rows without any value in the analysis and label rows are left out.
It also holds mu, s of table A and table B of every stage-1 pair (analysis, n), computed from all nodes. A sample read
from the cache (stage1_pair_nodes) equals the full read followed by node selection bit for bit. A cache is rebuilt when
its h5 file changes (size, modification time) or the kept analyses change.
"""
import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass, field
from typing import Optional

import h5py
import numpy as np

from general_modules.names import INDEX, N_NAME, TABLE_A_NAMES, TABLE_B_NAMES
from general_modules.preprocess import statistics

IGNORED_ROWS = ("node_type", "part_id")      # label rows that AI-CAE4ALL files may carry; not channels
CACHE_VERSION = "v4"


@dataclass
class Table:
    """One table: names (K,) closed-name indices, y (N, K) float64 with 0 where missing, B (N, K) bool."""
    names: np.ndarray
    y: np.ndarray
    B: np.ndarray

    @staticmethod
    def from_channels(channels, order, n_nodes):
        """channels: name -> n_nodes values (NaN = missing). Channels follow `order`; a channel without any value is
        dropped."""
        names, ys, bs = [], [], []
        for name in order:
            if name not in channels:
                continue
            ch = np.asarray(channels[name], np.float64)
            present = np.isfinite(ch)
            if not present.any():
                continue
            names.append(INDEX[name])
            ys.append(np.where(present, ch, 0.0))
            bs.append(present)
        if not names:
            return Table(np.zeros(0, np.int64), np.zeros((n_nodes, 0)), np.zeros((n_nodes, 0), bool))
        return Table(np.array(names, np.int64), np.stack(ys, 1), np.stack(bs, 1))

    @property
    def K(self):
        return len(self.names)

    @property
    def N(self):
        return self.y.shape[0]


@dataclass(frozen=True)
class Layout:
    """Which row of nodal_data holds which name (read from metadata/feature_names)."""
    rows_a: tuple                            # ((name, row), ...) in TABLE_A_NAMES order
    rows_b: tuple                            # ((name, row), ...) in TABLE_B_NAMES order, coordinates first

    @staticmethod
    def from_feature_names(names, path=""):
        unknown = [n for n in names if n not in INDEX and n not in IGNORED_ROWS]
        if unknown:
            raise ValueError(f"{path}: rows {unknown} are not in the name table (names.py) nor {IGNORED_ROWS}")
        if len(set(names)) != len(names):
            raise ValueError(f"{path}: repeated row names in feature_names")
        missing = [c for c in ("x", "y", "z") if c not in names]
        if missing:
            raise ValueError(f"{path}: coordinate rows {missing} missing")
        row = {n: r for r, n in enumerate(names)}
        return Layout(tuple((n, row[n]) for n in TABLE_A_NAMES if n in row),
                      tuple((n, row[n]) for n in TABLE_B_NAMES if n in row))

    def only(self, channels):
        """The same layout with only the named channels (config key `channels`); the coordinates are always kept.
        Empty = all channels."""
        if not channels:
            return self
        keep = set(channels) | {"x", "y", "z"}
        return Layout(tuple(p for p in self.rows_a if p[0] in keep), tuple(p for p in self.rows_b if p[0] in keep))


def read_layout(f, path):
    """Checks the file (SI, known row names) and returns its Layout."""
    system = f.attrs.get("unit_system")
    system = system.decode() if isinstance(system, bytes) else system
    if system != "SI":
        raise ValueError(f"{path}: unit_system is {system!r}, not 'SI'; refusing to read it")
    names = [x.decode() if isinstance(x, bytes) else str(x) for x in f["metadata/feature_names"][()]]
    return Layout.from_feature_names(names, path)


# ------------------------------------------------------------------------------------------------------- file access
_FILES = {}
_STORES = {}
_STATS = {}


def _file(path):
    """h5py file handle, opened once per process (handles are not passed to worker processes)."""
    key = (os.getpid(), path)
    if key not in _FILES:
        _FILES[key] = h5py.File(path, "r")
    return _FILES[key]


def _read(file, start, count):
    """`count` float32 values of a cache file from value number `start`, in one read (file opened once per process)."""
    key = (os.getpid(), file)
    if key not in _STORES:
        _STORES[key] = open(file, "rb", buffering=0)
    out = np.empty(count, np.float32)
    _STORES[key].seek(4 * start)
    view, done = memoryview(out).cast("B"), 0
    while done < len(view):
        got = _STORES[key].readinto(view[done:])
        if not got:
            raise OSError(f"{file} ends before value {start + count}")
        done += got
    return out


def _stats(file):
    """Precomputed statistics of a cache (arrays (pairs, n_name), NaN = channel absent), loaded once per process."""
    key = (os.getpid(), file)
    if key not in _STATS:
        with np.load(file) as z:
            _STATS[key] = {k: z[k] for k in z.files}
    return _STATS[key]


@dataclass
class Analysis:
    """One analysis of one file. Nothing is held in memory; every call reads the rows it needs."""
    key: str                                 # dataset name (file stem)
    path: str
    group: str                               # id under data/
    n_nodes: int
    times: int                               # stored times n = 0 ... times-1 (time 0 included)
    layout: Layout = field(repr=False)
    store: Optional[tuple] = field(default=None, repr=False)   # (cache file, offset, stored rows, file rows) or None
    stats: Optional[tuple] = field(default=None, repr=False)   # (statistics file, first row) of the cache, or None

    @property
    def steps(self):
        """Number of steps n -> n+1."""
        return self.times - 1

    def _check_time(self, n):
        if not 0 <= n < self.times:
            raise IndexError(f"time {n} outside 0 ... {self.times - 1}")

    def _check_step(self, n):
        if not 0 <= n < self.steps:
            raise IndexError(f"step {n} -> {n + 1} outside 0 ... {self.steps - 1}")

    def node_order(self):
        """The fixed random order of the nodes, (N,): the same in every process and for every way of reading."""
        seed = hashlib.sha256(f"{self.key}/{self.group}".encode()).digest()[:8]
        return np.random.default_rng([int.from_bytes(seed, "little"), self.n_nodes]).permutation(self.n_nodes)

    def block_nodes(self, start, count):
        """Mesh node numbers of the block of `count` nodes from place `start` of node_order (wraps around)."""
        return self.node_order()[(start + np.arange(count)) % self.n_nodes]

    def _rows(self, n):
        """rows x N float64 at time n in mesh order, NaN = no value; x, y, z always at time 0."""
        self._check_time(n)
        if self.store is not None:
            out = np.empty((self.store[3], self.n_nodes))
            out[:, self.node_order()] = self._stored(n, 0, self.n_nodes)
            return out
        arr = _file(self.path)["data"][self.group]["nodal_data"]
        out = np.asarray(arr[:, n, :], np.float64)
        if n:
            xyz = [r for name, r in self.layout.rows_b if name in ("x", "y", "z")]
            out[xyz] = np.stack([arr[r, 0, :] for r in xyz])
        return out

    def _stored(self, n, start, count):
        """rows x count float64 at time n from the cache: the block of node_order that starts at `start` (wraps)."""
        file, offset, rows, n_rows = self.store
        first = min(count, self.n_nodes - start)
        place = offset + n * self.n_nodes * len(rows)
        parts = [_read(file, place + start * len(rows), first * len(rows))]
        if first < count:
            parts.append(_read(file, place, (count - first) * len(rows)))
        out = np.full((n_rows, count), np.nan)
        out[rows] = np.concatenate(parts).reshape(count, len(rows)).T
        return out

    def _table_a(self, rows):
        return Table.from_channels({n: rows[r] for n, r in self.layout.rows_a}, TABLE_A_NAMES, rows.shape[1])

    def _table_b(self, rows):
        return Table.from_channels({n: rows[r] for n, r in self.layout.rows_b}, TABLE_B_NAMES, rows.shape[1])

    def table_a(self, n):
        """Table A: physics field at time n."""
        return self._table_a(self._rows(n))

    def table_b(self, n):
        """Table B: coordinates (time 0) + condition rows at time n+1, i.e. what is given for the step n -> n+1."""
        self._check_step(n)
        return self._table_b(self._rows(n + 1))

    def _pair(self, n, read):
        """(table A at n, table B of the step that leads to n); read(time) gives the rows of one time."""
        m = max(n, 1)
        self._check_step(m - 1)
        now = read(n)
        return self._table_a(now), self._table_b(now if m == n else read(m))

    def stage1_pair(self, n):
        """Stage-1 sample at time n: table A at n and table B of the step that leads to n (n-1 -> n; 0 -> 1 for
        n = 0)."""
        return self._pair(n, self._rows)

    def pair_statistics(self, n):
        """Precomputed (mu, s) by closed name (n_name,) of table A and of table B of stage1_pair(n)."""
        file, row = self.stats
        z = _stats(file)
        return (z["mu_a"][row + n], z["s_a"][row + n]), (z["mu_b"][row + n], z["s_b"][row + n])

    def stage1_pair_nodes(self, n, start, count):
        """stage1_pair(n) at the nodes block_nodes(start, count) only, plus the statistics of the full tables as (mu, s)
        aligned with the channels of each returned table. Needs the data cache; one short read for n >= 1. Equal to
        the full pair followed by node selection (channels without a value at these nodes are dropped)."""
        table_a, table_b = self._pair(n, lambda time: self._stored(time, start, count))
        (mu_a, s_a), (mu_b, s_b) = self.pair_statistics(n)
        return table_a, table_b, (mu_a[table_a.names], s_a[table_a.names]), (mu_b[table_b.names], s_b[table_b.names])


# ---------------------------------------------------------------------------------------------- opening a dataset
def file_path(folder, name, split):
    return f"{folder}/{name}" + (".h5" if split == "train" else "_infer.h5")


def _digest(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def _sorted_groups(f):
    return sorted(f["data"], key=lambda k: (len(k), k))


def _kept_groups(name, folder, split, cache_dir, limit=0):
    """Ids of the analyses to use. Training: without analyses that repeat a validation or an earlier training one.
    With limit > 0 the scan stops after `limit` kept analyses (and nothing is cached)."""
    path = file_path(folder, name, split)
    with h5py.File(path, "r") as f:
        groups = _sorted_groups(f)
    if split != "train":
        return groups[:limit] if limit else groups
    infer = file_path(folder, name, "infer")
    stamp = [(os.path.getsize(p), os.path.getmtime(p)) for p in (path, infer) if os.path.exists(p)]
    cache = None
    if cache_dir and not limit:
        key = hashlib.sha256(repr((path, stamp)).encode()).hexdigest()[:12]
        cache = f"{cache_dir}/kept_{name}_{key}.json"
        if os.path.exists(cache):
            with open(cache, encoding="utf-8") as fh:
                return json.load(fh)
    seen = set()
    if os.path.exists(infer):
        with h5py.File(infer, "r") as f:
            seen = {_digest(f["data"][g]["nodal_data"][()]) for g in _sorted_groups(f)}
    kept = []
    with h5py.File(path, "r") as f:
        for g in groups:
            h = _digest(f["data"][g]["nodal_data"][()])
            if h not in seen:
                seen.add(h)
                kept.append(g)
                if len(kept) == limit:
                    break
    if cache:
        os.makedirs(cache_dir, exist_ok=True)
        with open(cache + ".tmp", "w", encoding="utf-8") as fh:
            json.dump(kept, fh)
        os.replace(cache + ".tmp", cache)
    return kept


def _cache_index(name, path, layout, groups, cache_dir):
    """{group: ((file, offset, stored rows, file rows), (statistics file, first row))} of the data cache of one h5
    file; written first when missing (see top)."""
    stamp = (CACHE_VERSION, os.path.basename(path), os.path.getsize(path), os.path.getmtime(path), groups)
    tag = hashlib.sha256(repr(stamp).encode()).hexdigest()[:12]
    base = f"{cache_dir}/data_{os.path.splitext(os.path.basename(path))[0]}_{tag}"
    if not os.path.exists(base + ".json"):
        _write_cache(name, path, layout, groups, base)
    with open(base + ".json", encoding="utf-8") as fh:
        index = json.load(fh)
    return {g: ((base + ".f32", offset, rows, n_rows), (base + ".stats.npz", first))
            for g, (offset, rows, n_rows, first) in index.items()}


def stored_rows(x, layout):
    """The rows of x (rows x times x nodes) that the cache keeps: named channels with at least one value."""
    named = sorted({r for _, r in layout.rows_a + layout.rows_b})
    return [r for r in named if np.isfinite(x[r]).any()]


def stored_array(x, layout, rows, order):
    """x (rows x times x nodes) as it is written to the cache: times x nodes x stored rows, float32, nodes in `order`,
    x, y, z of time 0 at every time."""
    out = np.ascontiguousarray(x[rows][:, :, order].transpose(1, 2, 0), np.float32)
    for name, r in layout.rows_b:
        if name in ("x", "y", "z"):
            out[:, :, rows.index(r)] = out[0, :, rows.index(r)]
    return out


def _write_cache(name, path, layout, groups, base):
    os.makedirs(os.path.dirname(base), exist_ok=True)
    with h5py.File(path, "r") as f:
        need = sum(4 * int(np.prod(f["data"][g]["nodal_data"].shape)) for g in groups)
    free = shutil.disk_usage(os.path.dirname(base)).free
    if need > 0.9 * free:
        raise OSError(f"the data cache of {path} needs up to {need / 1e9:.1f} GB, {os.path.dirname(base)} has "
                      f"{free / 1e9:.1f} GB free; set use_data_cache false or move cache_dir")
    print(f"writing the data cache of {path} ({len(groups)} analyses, at most {need / 1e9:.2f} GB) to {base}.f32 ...",
          flush=True)
    index, offset, first, t0 = {}, 0, 0, time.time()
    out = {k: [] for k in ("mu_a", "s_a", "mu_b", "s_b")}
    with h5py.File(path, "r") as f, open(base + ".f32.tmp", "wb") as fh:
        for i, g in enumerate(groups):
            x = f["data"][g]["nodal_data"][()]
            a = Analysis(name, path, g, x.shape[2], x.shape[1], layout)
            rows = stored_rows(x, layout)
            stored = stored_array(x, layout, rows, a.node_order())
            stored.tofile(fh)
            index[g] = [offset, rows, x.shape[0], first]
            offset, first = offset + stored.size, first + a.times
            _append_statistics(out, a, x)
            if (i + 1) % max(1, len(groups) // 10) == 0:
                print(f"  {i + 1}/{len(groups)} analyses, {time.time() - t0:.0f} s", flush=True)
    os.replace(base + ".f32.tmp", base + ".f32")
    np.savez(base + ".stats.tmp.npz", **{k: np.array(v).reshape(-1, N_NAME) for k, v in out.items()})
    os.replace(base + ".stats.tmp.npz", base + ".stats.npz")
    with open(base + ".json.tmp", "w", encoding="utf-8") as fh:
        json.dump(index, fh)
    os.replace(base + ".json.tmp", base + ".json")


def _append_statistics(out, a, x):
    """mu, s of table A and table B of every stage-1 pair (a, n), from all nodes (x = rows x times x nodes)."""
    xyz = [r for name, r in a.layout.rows_b if name in ("x", "y", "z")]

    def read(n):
        rows = np.asarray(x[:, n], np.float64)
        rows[xyz] = x[xyz, 0]
        return rows

    for n in range(a.times):
        for kind, table in zip("ab", a._pair(n, read)):
            full_mu, full_s = np.full(N_NAME, np.nan), np.full(N_NAME, np.nan)
            if table.K:
                full_mu[table.names], full_s[table.names] = statistics(table.y, table.B, table.names)
            out[f"mu_{kind}"].append(full_mu)
            out[f"s_{kind}"].append(full_s)


def open_dataset(name, folder, split, limit=0, cache_dir=None, use_cache=False, channels=()):
    """All analyses of the file <name>.h5 (split 'train') or <name>_infer.h5 (split 'infer') in `folder`; limit > 0
    keeps only the first ones. use_cache: read the values from the data cache in cache_dir (written first when
    missing). channels: use only these channels (plus the coordinates); empty = all. The cache always holds every
    channel and the statistics of every channel, so changing `channels` does not rebuild it (statistics are per channel,
    so they do not depend on which other channels are kept)."""
    if split not in ("train", "infer"):
        raise ValueError(split)
    if use_cache and not cache_dir:
        raise ValueError("use_data_cache needs cache_dir")
    path = file_path(folder, name, split)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found (dataset {name!r}, split {split})")
    with h5py.File(path, "r") as f:
        layout = read_layout(f, path)
    groups = _kept_groups(name, folder, split, cache_dir, limit)
    store = _cache_index(name, path, layout, groups, cache_dir) if use_cache else {}
    used = layout.only(channels)
    out = []
    with h5py.File(path, "r") as f:
        for g in groups:
            rows, times, nodes = f["data"][g]["nodal_data"].shape
            if times < 2:
                raise ValueError(f"{path}: analysis {g} has {times} stored time; time 0 and at least one more needed")
            out.append(Analysis(name, path, g, nodes, times, used, *store.get(g, (None, None))))
    return out
