"""Read-only inference. Run from the workspace with python -B audit_20261221/compare_recon.py.
Two asymmetric training histories. No changes to released models, splits, or training outputs.
"""
import sys, types, time, json, argparse
from pathlib import Path
import h5py
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parent/'data/ariadne/repo'
EXP = HERE.parent/'experiments/ucae_v1'
sys.path[:0] = [str(EXP), str(REPO), str(HERE/'deps')]
from scripts.joint.eval_joint import Evaluator, Acc, FieldCodec, OVERLAP, build_from_checkpoint
from ariadne.joint.patch_cache import build_leaf_cache, bbox
from ariadne.joint.pou_cache import live_item_pairs
from ariadne.joint.metrics import SetMetrics
from model import UCAE
from data import Data, collate
from preprocess import NID
from preprocess_olbc import SRC
from h5data import H5Data
FIELDS = ['u_x', 'u_y', 's_xx', 's_xy', 's_yy']
DROP = [34,77,138,223,231]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

class Mesh:
    """In-memory equivalent of fixed geometry, dataset and live PoU used by Evaluator.eval_point_item."""
    dim = 2
    manifest = {}
    def __init__(self, name, fields, pts):
        self.name, self.fields = name, fields
        self.points = pts.astype(np.float32)
        self.geo = types.SimpleNamespace(points=self.points, extent=bbox(self.points)[1], n_phases=1, gid=0)
        self.lc = build_leaf_cache(self.points, 32, base_div=8, max_depth=12, knn=12)
        self.lc.check(len(self.points))
        self.ip = live_item_pairs(self.points.astype(np.float64), self.lc, OVERLAP)
    def item(self, split, i):
        return dict(values=self.y, valid=self.valid, member=i, time=0, tag=0)
    def geometry(self, *a): return self.geo
    def cache(self, split, i, n_max, phase):
        assert (n_max,phase)==(32,0)
        return self.lc
    def pairs(self, *a, **kw): return self.ip

def u_recon(m, ds, s, rng):
    it = ds.item(rng, s, recon=True, nodes_in=np.arange(len(s['coords'])), nq=0, p_name=0.)
    b = collate([it], device=DEVICE)
    # FP16 on the original GPU with the same all-valid mask shortcut as evaluate_recon.
    with torch.autocast('cuda', dtype=torch.float16, enabled=DEVICE=='cuda'):
        h = m.encode(b)
        z, mask = m.memory(h, b)
        assert mask.all()
        pred, oracle = [], []
        b['qx'] = b['x']
        for k in range(len(it['names'])):
            b['qk'] = torch.full(b['qx'].shape[:2], k, dtype=torch.long, device=DEVICE)
            v, ls = m.decode(z, b, None)
            base = np.sinh(v[0].double().cpu().numpy())
            pred.append(base * (10.**float(ls[0,k])))
            oracle.append(base * (10.**float(it['log_s'][k])))
    return np.stack(pred,1), np.stack(oracle,1), h.element_size()*h.numel()*8

def score(ms, key, field, p, t):
    assert np.isfinite(p).all() and np.isfinite(t).all()
    ms.setdefault(key, SetMetrics()).add(field,p,t)
    return float(100*np.linalg.norm(p-t)/np.linalg.norm(t))

def evaluate(group, cases, fields, codec, ev, m, limit, u_count, out):
    ms, rows, mesh, rng = {}, [], None, np.random.default_rng(1)
    acc = Acc(fields, [], caps=ev.caps)
    reader = object.__new__(Data)
    start = time.time()
    for j,(source,i,pts,raw) in enumerate(cases):
        if limit and j >= limit: break
        pts, raw = pts.astype(np.float32), raw.astype(np.float32)
        if mesh is None or group=='ex8':
            mesh = Mesh(group,fields,pts)
        assert np.array_equal(pts,mesh.points)
        valid = np.isfinite(raw).all(axis=0)
        mesh.y, mesh.valid = np.where(np.isfinite(raw), raw, 0.), valid
        saved = []
        ev.eval_point_item(mesh,codec,mesh,'test',j,acc,keep=saved)
        row = dict(source=source, index=i, n=len(pts), n_leaves=mesh.lc.n_leaves, a_rel2_pct={})
        for item in saved:
            f = item['field']
            assert np.array_equal(np.sort(item['gidx']),np.arange(len(pts)))
            assert np.array_equal(item['true'],raw[item['gidx'],fields.index(f)])
            row['a_rel2_pct'][f] = score(ms,'Ariadne',f,item['pred'],item['true'])
        if group=='ex8' or u_count < 0 or i < u_count:
            # Use only channels which have trained UCAE name embeddings.
            sub = fields if group=='ex8' else fields[:2]
            y = raw[:,:len(sub)]
            assert np.isfinite(y).all()
            s = dict(coords=np.column_stack([pts,np.zeros(len(pts),np.float32)]),vals=y,
                     names=np.array([NID[f] for f in sub]),states=np.ones(len(sub),int))
            p, o, bits = u_recon(m,reader,s,rng)
            row.update(u_bits=bits, u_rel2_pct={}, u_input_scale_rel2_pct={})
            for k,f in enumerate(sub):
                t = y[:,k].astype(np.float64)
                a = next(item for item in saved if item['field']==f)
                score(ms,'Ariadne_matched',f,a['pred'],a['true'])
                row['u_rel2_pct'][f] = score(ms,'UCAE',f,p[:,k],t)
                row['u_input_scale_rel2_pct'][f] = score(ms,'UCAE_input_scale',f,o[:,k],t)
                score(ms,'sample_mean',f,np.full_like(t,t.mean()),t)
        rows.append(row)
        if j in [0,4,19] or j%100==99:
            print(group,len(rows),round(time.time()-start,2), 'sec',flush=True)
    report = dict(n=len(rows), n_matched=sum('u_bits' in r for r in rows), invalid=acc.n_invalid,
                  transforms=codec.record(), official=acc.summary('mesh2d'), results={})
    for k,metric in ms.items():
        summary=metric.summary(list(metric.s))
        summary['mean_sample_rel2_pct'] = {f:float(np.mean([r[field][f] for r in rows if field in r and f in r[field]
                    and (k!='Ariadne_matched' or 'u_bits' in r)])) for f in metric.s
                    for field in [{'Ariadne':'a_rel2_pct','Ariadne_matched':'a_rel2_pct','UCAE':'u_rel2_pct',
                        'UCAE_input_scale':'u_input_scale_rel2_pct'}.get(k)] if field}
        report['results'][k]=summary
        print(k,summary['mean_relL1'],summary['mean_relL2'],flush=True)
    for k in ['mean_relL1','mean_relL2']:
        assert np.isclose(report['results']['Ariadne'][k],report['official'][k])
    report['items']=rows
    (HERE/(out+group+'.json')).write_text(json.dumps(report,allow_nan=False,indent=1))

def olbc(mats):
    for mat in mats:
        with h5py.File(Path(SRC)/(mat+'_test.nc')) as h:
            for i in range(256):
                if mat=='m3' and i in DROP: continue
                pts = np.stack(h['coordinates'][i,0],1)
                u,t = h['interior/solution'][i,0], h['interior/cauchystress'][i,0]
                yield mat,i,pts,np.stack([u[0],u[1],t[0],t[1],t[3]],1)

@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--u-count',type=int,default=-1,help='OLBC samples per material, -1 for all')
    parser.add_argument('--sets',nargs='+',default=['ex8','linear','rubber'])
    a=parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    ck=torch.load(REPO/'weights/ariadne_final.pt',map_location='cpu',weights_only=True)
    ev=Evaluator(build_from_checkpoint(ck,DEVICE),DEVICE,precision='fp32',n_max=32,chunk=32768)
    sd=torch.load(EXP/'runs/recon_encdec/model.pt',map_location='cpu',weights_only=True)
    m=UCAE(sd['w_name.weight'].shape[0]-1,use_proc=False).to(DEVICE).eval()
    m.load_state_dict(sd)
    for g in a.sets:
        if g=='ex8':
            # No ex8 in Ariadne's registry. Fit an affine transform only on UCAE's cached train split.
            tr=Data(['ex8'],'train').ds['ex8']
            v=np.concatenate([s['vals'][:,0] for s in tr]).astype(np.float64)
            te=H5Data(['ex8'],'infer').ds['ex8']
            assert all(np.max(np.abs(s['coords'][:,2]))==0 for s in te)
            fields=['von_mises']
            codec=FieldCodec({'von_mises':dict(kind='none',c=None,center=float(v.mean()),scale=float(v.std()))},dataset='ex8')
            cases=(('ex8_infer',j,s['coords'][:,:2],s['vals']) for j,s in enumerate(te))
        else:
            assert g in ('linear','rubber')
            fields=FIELDS
            codec=FieldCodec.from_record(ck['config']['transforms']['olbc_sqh_'+g])
            cases=olbc(['m1','m2'] if g=='linear' else ['m3'])
        evaluate(g,cases,fields,codec,ev,m,a.limit,a.u_count,'smoke_' if a.limit else 'recon_')
    print('done', flush=True)

if __name__=='__main__': main()
