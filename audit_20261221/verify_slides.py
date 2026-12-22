"""Verify the v3 deck's native chart and its displayed examples without writing original assets."""
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import json, numpy as np, sys, torch, hashlib
here=Path(__file__).resolve().parent
exp=here.parent/'experiments/ucae_v1'
sys.path[:0]=[str(exp),str(exp/'figs')]
import data, model
from make_fig_assets import run, load_model
torch.set_num_threads(2)
def read(p):return json.loads(p.read_text(encoding='utf8'))
rows=[(k,f,v) for k,d in read(exp/'runs/recon_encdec/eval_final.json').items() for f,v in d.items()]
A=np.array([[v[k] for k in ('rel_l2','rel_l2_oracle_scale','baseline_rel_l2')] for _,_,v in rows])
with ZipFile(here.parent/'output/UCAE_encoder_KO_v3.pptx') as z:
    root=ET.fromstring(z.read('ppt/charts/chart1.xml'))
    ser=root.findall('.//{*}ser')
    labels=[v.text for v in ser[0].findall('.//{*}cat//{*}v')]
    assert labels==[ds+' '+f.replace('von_mises','vm').replace('die_profile','die') for ds,f,_ in rows]
    B=np.array([[float(v.text) for v in s.findall('.//{*}val//{*}v')] for s in ser]).T
    assert np.allclose(A,B,rtol=0,atol=.0005)
report=dict(n_rows=len(A),n_cells=int(B.size),max_abs_rounding=float(abs(A-B).max()),median=np.median(A,axis=0).tolist(),
            middle=np.sort(A[:,0])[13:15].tolist(),maximum=A.max(0).tolist(),wins=int((A[:,0]<A[:,2]).sum()))
print(report,flush=True)
d=data.Data(['ex10','ex5','ex1'],'test')
info=read(exp/'figs/assets/info.json')
ed=read(exp/'figs/assets/ed_info.json')
with torch.no_grad():
    m=load_model()
    for ds in ('ex1','ex5','ex10'):
        smp=d.ds[ds]
        k=next(j for j,n in enumerate(smp[0]['names']) if n==3 and smp[0]['role'][j]==1)
        idx=info['ex10']['sample'] if ds=='ex10' else int(np.argsort([np.linalg.norm(np.nan_to_num(t['vals'][:,k])) for t in smp])[int(len(smp)*.75)])
        s=smp[idx]
        sc=run(m,s)
        report[ds]=dict(index=idx,n=len(s['coords']),vM_rel=sc['rel'][k],max_test_N=max(len(u['coords']) for u in smp))
        if ds=='ex5':report[ds]['actuator_fraction']=float(np.isfinite(s['vals'][:,5]).mean())
        assert report[ds]['n']==info[ds]['N']
        print(ds,report[ds],flush=True)
    sd=torch.load(exp/'runs/recon_encdec/model.pt',map_location='cpu',weights_only=True)
    m=model.UCAE(len(sd['w_name.weight'])-1,use_proc=False).cuda().eval()
    m.load_state_dict(sd)
    data.UNK=m.unk
    it=d.item(np.random.default_rng(0),s,recon=True,nodes_in=np.arange(len(s['coords'])),nq=0,p_name=0.)
    b=data.collate([it])
    h=m.encode(b)
    r={}
    for k,f in enumerate(ed['names']):
        ix=np.flatnonzero(it['bmask'][:,k])
        b['qx']=b['x'][:,ix];b['qk']=torch.full((1,len(ix)),k,device='cuda')
        p,ls=m.decode(h,b)
        t=s['vals'][ix,k].astype(np.float64)
        val=10.**float(ls[0,k])*np.sinh(p[0].double().cpu().numpy())
        r[f]=float(np.linalg.norm(val-t)/np.linalg.norm(t))
    report['ex10_recon']=r
    print('ex10 reconstruction',r,flush=True)
    # Proposition 1 (same tags), also check true empty support vs zero.
    perm=torch.arange(5,-1,-1)
    t=dict(b)
    for k in ['names','qnames','states','tags','log_s','zeta','enc_tag']:
        t[k]=b[k][:,perm]
    for k in ['vals','bmask']:t[k]=b[k][:,:,perm]
    report['perm_h_max_abs']=float((h-m.encode(t)).abs().max())
    for k in ('vals','bmask'):t[k]=torch.cat([b[k],torch.zeros_like(b[k][:,:,:1])],2)
    for k in ['names','qnames','states','tags','log_s','zeta','enc_tag']:t[k]=torch.cat([b[k],torch.zeros_like(b[k][:,:1])],1)
    report['empty_h_max_abs']=float((h-m.encode(t)).abs().max())
    t['bmask'][:,:,-1]=True
    t['enc_tag'][:,-1]=True
    t['zeta'][:,-1]=1
    report['zero_h_max_abs']=float((h-m.encode(t)).abs().max())
print(report,flush=True)
(here/'v3_check.json').write_text(json.dumps(report,indent=1))

