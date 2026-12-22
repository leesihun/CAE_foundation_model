"""Diagnose source duplication and output candidate IDs for retraining only."""
from pathlib import Path
import sys, h5py, hashlib, json, numpy as np
from scipy.io import loadmat
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'experiments/ucae_v1'))
from preprocess import SRC
raw = loadmat('D:/CAE_datasets_raw/geo_fno/plasticity/plas_N987_T20.mat',variable_names=['input'])['input']
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()
unique = {digest(a) for a in raw[:900]}
dupes = [i for i in range(900,987) if digest(raw[i]) in unique]
print('Raw MAT input duplication',len(unique),len(dupes),flush=True)
def read(suffix):
    with h5py.File(SRC+'ex9_plasticity'+suffix+'.h5') as f:
        for key in sorted(f['data'],key=int):
            nd=f['data'][key]['nodal_data']
            prof=nd[6,0]
            ref=raw[int(key)-1+(900 if suffix else 0)].astype(np.float32)
            yield key,digest(prof),min(float(abs(prof-np.repeat(ref,31)).max()),float(abs(prof-np.tile(ref,31)).max()))
te=list(read('_infer'))
tr=list(read(''))
seen={h for k,h,_ in te}
keep=[];exclude=[]
for k,h,_ in tr:
    if h in seen: exclude.append(k)
    else: keep.append(k);seen.add(h)
assert not {h for k,h,_ in tr if k in keep}&{h for k,h,_ in te}
out=dict(raw_train_unique=len(unique),raw_infer_in_train=len(dupes),max_profile_diff=max(e for _,_,e in tr+te),
         kept_main=keep,excluded_main=exclude,kept_infer=[k for k,_,_ in te],infer_unique=len({h for k,h,_ in te}))
print({k:len(v) if isinstance(v,list) else v for k,v in out.items()})
(HERE/'candidate_ex9_split.json').write_text(json.dumps(out,indent=1))

