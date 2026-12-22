"""Fixed-output probe to compare olbc_eval on raw, valid and partly invalid items to SetMetrics."""
import json,sys,torch,numpy as np,h5py
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/'experiments/ucae_v1'),str(HERE.parent/'data/ariadne/repo')]
from ariadne.joint.metrics import SetMetrics
import olbc,olbc_eval,preprocess_olbc,data,h5data
class Known:
    def eval(self):pass
    def encode(self,b):return b['x']
    def memory(self,h,b):return h,b['node_valid']
    def decode(self,z,b,mask):return b['qx'][:,:,0], torch.zeros_like(b['log_s'])
data.UNK=len(h5data.VOCAB)
ds=object.__new__(olbc.OLBCData)
with h5py.File(preprocess_olbc.SRC+'m3_test.nc') as h:
    rows=[olbc.read_row(h,i) for i in [0,3,5,10]]
items=olbc.Items('probe',rows[0][0],{3:np.stack([v for _,v in rows])},[(3,i) for i in range(len(rows))])
ds.ds={'probe':items}
res=olbc_eval.run(Known(),ds,str(HERE),chunk=2048)['probe']
errors={}
for mode in ['input','decoded']:
    met=SetMetrics()
    for i in range(len(rows)):
        s=items[i]
        v=np.sinh(s['coords'][:,0].astype(float))
        for k,f in enumerate(olbc.FIELDS):
            t=s['vals'][:,k].astype(float)
            if np.isfinite(t).all():
                a=10**float(np.float32(np.log10(np.sqrt((t*t).mean())))) if mode=='input' else 1.
                met.add(f,v*a,t)
    ref=met.summary(olbc.FIELDS)
    errors[mode]={k:abs(res[mode][k]-ref[k]) for k in ['mean_relL1','mean_relL2','pooled_relL1']}
    assert max(errors[mode].values())<1e-8
print(errors)
(HERE/'metric_parity.json').write_text(json.dumps(errors,indent=1))

