"""Diagnostic only: ridge regression from full BC nodes on the *old* custom OLBC split.
A separate model for each material, no use of outer test data for regularization or scaling.
"""
import numpy as np, sys, json, pickle
from pathlib import Path
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'experiments/ucae_v1'))
from preprocess import CACHE
EXP=Path(sys.path[0])
def fit(mat):
    with open(CACHE+'olbc_'+mat+'.pkl','rb') as f: d=pickle.load(f)
    nt=len(d['train'])
    arr=d['train']+d['test']
    assert all(np.array_equal(s['coords'],arr[0]['coords']) for s in arr)
    y=np.stack([s['vals'][:,6:] for s in arr]).astype(float)
    a=np.stack([s['vals'][:,:4] for s in arr])
    # Union of boundary nodes known from training alone
    a=a[:,np.isfinite(a[:nt]).any((0,2))].astype(float)
    b=np.isfinite(a)
    a=np.nan_to_num(a)
    x=np.concatenate((a/np.sqrt(np.mean(a[:nt]**2,axis=(0,1))), b.astype(float)),axis=2).reshape(len(arr),-1)
    x-=x[:nt].mean(0)
    gram=x@x[:nt].T
    # Fixed regularization, 1 percent of the average training diagonal
    ridge=0.01*np.trace(gram[:nt])/nt
    w=np.linalg.solve(gram[:nt]+ridge*np.eye(nt),gram[nt:].T).T
    mu=y[:nt].mean(0)
    pred=(w@(y[:nt]-mu).reshape(nt,-1)).reshape(y[nt:].shape)+mu
    t=y[nt:]
    rel=np.linalg.norm(t-pred,axis=1)/np.linalg.norm(t,axis=1)
    res=dict(n=len(rel),ridge=ridge,bc_ridge=list(rel.mean(0)),bc_ridge_median=list(np.median(rel,axis=0)))
    for run in ['olbc_scratch','olbc_finetune']:
        vals=json.loads((EXP/'runs'/run/'eval_final.json').read_text())['olbc_'+mat]
        res[run]=[vals[n+'(next)']['rel_l2'] for n in arr[0]['names_str'][6:]]
    print(mat,res,flush=True)
    return res
with threadpool_limits(limits=2):
    r={mat:fit(mat) for mat in ['m1','m2','m3']}
(HERE/'ridge.json').write_text(json.dumps(r,indent=1))

