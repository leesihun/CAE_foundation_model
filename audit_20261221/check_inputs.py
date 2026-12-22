"""Check raw sources, data contracts and split assumptions. Does not train or change datasets."""
from pathlib import Path
import numpy as np, h5py, sys, hashlib, json
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'experiments/ucae_v1'))
import data, h5data, preprocess as pp, preprocess_olbc as ol
import torch
from model import UCAE, fps

def digest(a): return hashlib.sha256(np.ascontiguousarray(a)).hexdigest()

def sources():
    checks = {}
    for name,f in h5data.FILES.items():
        splits = []
        for suffix in ['', '_infer']:
            ids, shapes, fingerprint, geo, boundary, nu = [], [], set(),set(), [], []
            with h5py.File(h5data.SRC+f+suffix+'.h5') as h:
                for key in h5data.keys_of(h):
                    g = h['data'][key]
                    d = g['nodal_data']
                    a = d[:,0,:]
                    b = d[:,-1,:] if d.shape[1]>1 else a
                    shapes.append(d.shape[2])
                    ids.append(str(g['metadata'].attrs.get('filename_id',key)))
                    fingerprint.add(digest(np.concatenate((a,b),1)))
                    geo.add(digest(a[:3]))
                    if name=='ex1':
                        boundary.append(int(np.sum(((a[3]==0)&(a[4]==0))!=(a[7]==2))))
                    if name=='ex2':
                        t=a[7]==3
                        boundary.append(float(np.abs(b[3:6,t]-np.array([[0.],[-160.],[0.]])).max()))
                        nu.append(int(np.sum(np.linalg.norm(a[3:6],axis=0)==0)))
                    if name in ('ex5','ex6','ex10'):
                        boundary.append(int(np.sum(a[-1]=={'ex5':1,'ex6':3,'ex10':2}[name])))
                    if name=='ex8': nu.append(float(a[3].min()))
            entry=dict(n=len(ids), unique_endpoints=len(fingerprint), min_N=min(shapes), max_N=max(shapes))
            if boundary: entry.update(boundary_min=min(boundary),boundary_max=max(boundary),boundary_nonzero=sum(v!=0 for v in boundary))
            if nu:entry.update(min_aux=min(nu),max_aux=max(nu))
            splits.append((entry,fingerprint,geo,set(ids)))
        a,b = splits
        checks[name]=dict(main=a[0],infer=b[0], shared_endpoints=len(a[1]&b[1]),shared_geometry=len(a[2]&b[2]),shared_filename_id=len(a[3]&b[3]))
        print(name,checks[name],flush=True)
    return checks

def olbc():
    result={}
    for mat,(lam,mu,sig) in ol.MAT.items():
        bad=[]; high=[]; errors=[]; dif=[]; eq=[]; sizes=[]; good=[]
        with h5py.File(ol.SRC+mat+'_test.nc') as h:
            for i in range(len(h['coordinates'])):
                u=h['interior/solution'][i,0]
                s=np.stack(h['interior/cauchystress'][i,0])
                if not np.isfinite(s).all(): bad.append(i)
                else: good.append(i)
                if np.nanmax(np.abs(s))>1e3:high.append(i)
                if mat!='m3':
                    e=np.stack(h['interior/strain'][i,0])
                    pred=(2*mu*e+lam*np.array([1,0,0,1])[:,None]*(e[0]+e[3]))/sig
                    eq.append(float(np.linalg.norm(s-pred)/np.linalg.norm(s)))
                for c in (0,1):
                    a=h['boundaries/'+str(c)+'/dirichlet']
                    b=h['boundaries/'+str(c)+'/neumann']
                    di=a['indices'][i,0,0].astype(int); nm=b['indices'][i,0,0].astype(int)
                    assert not np.intersect1d(di,nm).size
                    assert len(di)==len(np.unique(di)) and len(nm)==len(np.unique(nm))
                    e=u[c][di]-a['g'][i,0,0]
                    errors.append(float(np.max(np.abs(e),initial=0)))
                    sizes.append(len(di))
        tr,te=pp.split(len(good),.2)
        row=dict(n_bad=len(bad),bad=bad,over1000=high,cache_train=[good[j] for j in sorted(tr)],
                 cache_test=[good[j] for j in sorted(te)],max_abs_dirichlet_error=max(errors),
                 n_dirichlet_range=[min(sizes),max(sizes)])
        if eq: row.update(median_linear_stress_rel=float(np.median(eq)),max_linear_stress_rel=max(eq))
        result[mat]=row
        print(mat,{k:v for k,v in row.items() if k not in ['cache_train','cache_test','bad']},flush=True)
    return result

def tests():
    rng=np.random.default_rng(14)
    d=data.Data(['ex8'],'test')
    s=d.ds['ex8'][0]
    count=0
    for i in range(2000):
        it=d.item(rng,s)
        count+=int(len(it['qk'])==0 and not np.any(it['full']))
    print('empty ex8',count)
    d1=data.Data(['ex1'],'test')
    r=d1.ds['ex1'][0]
    def make(rec):
        return data.collate([d1.item(np.random.default_rng(0),rec,forward=True,ni=384,nq=32,p_name=0)],'cpu')
    x=make(r); altered=dict(r,vals=r['vals'].copy(),s_true=r['s_true'].copy())
    altered['vals'][:,r['role']==1]*=7
    altered['s_true'][r['role']==1]*=7
    z=make(altered)
    torch.manual_seed(0)
    m=UCAE(len(pp.VOCAB),d=32,n_super=16,depth=1,n_latent=16).eval()
    with torch.no_grad():
        out=m(x)
        out2=m(z)
        err=max(float(torch.max((a-b).abs())) for a,b in zip(out,out2))
        assert err==0.
        # Full mask on a completely missing channel.
        miss=dict(r,vals=r['vals'].copy(),s_true=r['s_true'].copy())
        miss['vals'][:,-1]=np.nan
        miss['s_true'][-1]=data.rms_scale(miss['vals'][:,-1])[0]
        y=make(miss)
        # Last 3 channels only, and 2 valid nodes for a four-center request.
        tiny=fps(torch.tensor([[[0.,0.,0.],[1.,0.,0.]]]),torch.ones(1,2,dtype=torch.bool),4)
        b1=d.item(np.random.default_rng(1),s,ni=128,nq=12,recon=True,p_name=1)
        same=d.item(np.random.default_rng(1),s,ni=128,nq=12,recon=True,p_name=0)
        # Replay Windows spawn serialization of a dynamic Steps object
        import pickle
        path=h5data.SRC+h5data.FILES['ex6']+'_infer.h5'
        with h5py.File(path) as h:
            one=h5data.ex6({'data':{'1':h['data']['1']}})
            try:pickle.dumps(one); fail=None
            except Exception as e: fail=str(e)
        sizes={}
        for name in ['universal','recon_encdec','olbc_scratch','olbc_finetune']:
            sd=torch.load(Path(sys.path[0])/'runs'/name/'model.pt',weights_only=True,map_location='cpu')
            sizes[name]=dict(n_names=len(sd['w_name.weight'])-1,n_states=len(sd['w_state.weight']),
                         params=sum(t.numel() for t in sd.values()),processor='latents' in sd)
    return dict(ex8_empty_count=count,ex8_draws=2000,hidden_label_max_change=err,missing_channel_in_scale_loss=bool(y['full'][0,-1]),
                missing_channel_queries=int((y['qk']==len(r['role'])-1).sum()),tiny_fps=tiny.tolist(),
                name_drop_input_id=int(b1['names'][0]),name_drop_query_id=int(b1['qnames'][0]),
                normal_query_id=int(same['qnames'][0]),windows_worker_error=fail,checkpoints=sizes)

if __name__=='__main__':
    torch.set_num_threads(2)
    result=dict(tests=tests(),sources=sources(),olbc=olbc())
    print(result['tests'])
    (HERE/'input_audit.json').write_text(json.dumps(result,indent=1))

