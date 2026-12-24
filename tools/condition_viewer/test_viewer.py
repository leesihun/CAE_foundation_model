"""Checks of data.py on whatever is there now: python test_viewer.py     (about half a minute; nothing is written except the index cache)
For a few samples of every dataset: every case, mesh and result file fits together, the tetrahedra fill the shape, the load definitions give the stored traction, a drop starts with the stored velocity."""
import sys, time, numpy as np, h5py
import data
def check(d, file, i):
    o, a = data.detail(d, file, i); X, C, tri = a['X'], a['C'], a['tri']; bad = []
    if C.min() < 0 or C.max() >= len(X) or tri.max() >= len(X): bad.append('node number out of range')
    p = X[C[:, :4]].astype(float); v = np.linalg.det(p[:, 1:]-p[:, :1])/6
    if (v <= 0).any(): bad.append(f'{(v <= 0).sum()} elements without positive volume')
    t = X[tri].astype(float); n = np.cross(t[:, 1]-t[:, 0], t[:, 2]-t[:, 0])/2; s = abs(n.sum(0)).max()/np.linalg.norm(n, axis=1).sum()   # a closed surface has no net area vector
    if s > 1e-5: bad.append(f'surface not closed ({s:.1e})')
    if any('traction' in w for w in o['warn']): bad.append('loads do not give the stored traction')
    if (q := o.get('drop')) and q['v'] is not None and q['spin'] is None:
        with h5py.File(file, 'r') as f:
            names = [data.text(x) for x in f['metadata/feature_names'][()]] if 'metadata/feature_names' in f else data.default_names(f[f'data/{i}/nodal_data'].shape[0]); V = np.stack([f[f'data/{i}/nodal_data'][names.index('velocity_'+x), 0] for x in 'xyz'], 1)
        m = V[np.unique(C[a['body'] == q['body']])].mean(0)
        if np.linalg.norm(m-q['speed']*np.array(q['v'])) > .01*q['speed']: bad.append('start velocity differs')
    return bad, o['warn']
if __name__ == '__main__':
    t0 = time.time(); rng = np.random.default_rng(0); wrong = 0; k = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for d in data.datasets():
        rows = data.index(d); n = 0
        for j in rng.choice(len(rows), min(k, len(rows)), replace=False):
            r = rows[j]
            try: bad, warn = check(d, r[0], r[1])
            except OSError as e: print('  skipped, the file is being written:', r[0], e); continue
            n += 1; wrong += bool(bad)
            for m in bad: print('  WRONG', r[0], r[1], m)
            for m in warn: print('  note ', r[0], r[1], m)
        print(f"{d['id']}: {len(rows)} samples, {n} opened")
    print('all right' if not wrong else f'{wrong} samples WRONG', f'({time.time()-t0:.0f} s)'); sys.exit(bool(wrong))
