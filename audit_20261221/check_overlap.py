"""All bytes of raw nodal_data, all frames, then compare to the cached split."""
from pathlib import Path
import hashlib, json, numpy as np, sys, h5py, pickle
from collections import defaultdict
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'experiments/ucae_v1'))
from preprocess import SRC, CACHE, split

def key(a):return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
def scan(name):
    sets=[]
    for suffix in ['', '_infer']:
        ix = defaultdict(list); geo=defaultdict(list)
        with h5py.File(SRC+name+suffix+'.h5') as f:
            for k in sorted(f['data'].keys()):
                g=f['data'][k]
                a=g['nodal_data'][()]
                meta=g['metadata'].attrs
                ref=[k,str(meta.get('bracket',meta.get('filename_id')))]
                ix[key(a)].append(ref)
                geo[key(a[:3,0])].append(ref)
        sets.append((ix,geo))
    (tr,gt),(ev,ge)=sets
    same={h:dict(main=tr[h],infer=ev[h]) for h in tr.keys()&ev.keys()}
    return dict(train_distinct=len(tr),infer_distinct=len(ev),overlap=len(same),matches=same,
           repeated_main=[v for v in tr.values() if len(v)>1],
           geometry_only_matches=[dict(main=gt[h],infer=ge[h]) for h in gt.keys()&ge.keys() if name.startswith('ex10')])
def cached():
    with open(CACHE+'ex9.pkl','rb') as f: d=pickle.load(f)
    sets=[]
    for kind in ['train','test']:
        ix=defaultdict(list)
        for i in range(0,len(d[kind]),19):
            group=d[kind][i:i+19]
            h=hashlib.sha256()
            for s in group:
                h.update(s['coords'].tobytes());h.update(s['vals'].tobytes())
            ix[h.hexdigest()].append(i//19)
        sets.append(ix)
    tr,ev=sets
    return dict(train=len(d['train'])//19,test=len(d['test'])//19,train_distinct=len(tr),test_distinct=len(ev),
                matches=[dict(train=tr[k],test=ev[k]) for k in sorted(tr.keys()&ev.keys())])
if __name__=='__main__':
    x=scan('ex9_plasticity')
    print('ex9',x['overlap'],list(x['matches'].values())[:4])
    y=scan('ex10_deepjeb_ver')
    print('ex10', y['overlap'], y['geometry_only_matches'])
    z=cached()
    print('cache',z)
    (HERE/'overlap.json').write_text(json.dumps(dict(ex9=x,ex10=y,cache=z),indent=1))

