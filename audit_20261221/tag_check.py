"""Quantify tag draw and name visibility, holding samples, nodes and weights fixed."""
import torch, json, numpy as np, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'experiments/ucae_v1'))
import data, h5data, train
from model import UCAE
@torch.no_grad()
def run():
    torch.set_num_threads(2)
    m=UCAE(18,use_proc=False).cuda().eval()
    m.load_state_dict(torch.load(Path(sys.path[0])/'runs/recon_encdec/model.pt',weights_only=True,map_location='cpu'))
    d=h5data.H5Data(['ex8'],'infer')
    samples=list(d.ds['ex8'])
    out={}
    for variant in ['known','encoder_unk','both_unk','tag_zero']:
        errs=[]
        for seed in range(1,6):
            rng=np.random.default_rng(seed)
            rows=[]
            for s in samples:
                it=d.item(rng,s,recon=True,nodes_in=np.arange(len(s['coords'])),nq=0,p_name=0.)
                if 'unk' in variant:it['names'][:]=18
                if variant=='both_unk':it['qnames'][:]=18
                if variant=='tag_zero':it['tags']*=0
                b=data.collate([it])
                b['qx']=b['x']
                b['qk']=torch.zeros(b['qx'].shape[:2],device='cuda',dtype=torch.long)
                with torch.autocast('cuda',dtype=torch.float16):
                    z=m.encode(b)
                    v,l=m.decode(z,b,None)
                base=np.sinh(v[0].double().cpu().numpy())
                truth=s['vals'][:,0].astype(float)
                p=base*(10.**float(l[0,0]))
                q=base*(10.**float(it['log_s'][0]))
                rows.append([np.abs(p-truth).sum(),np.abs(q-truth).sum(),np.abs(truth).sum()])
            a,b,c=np.sum(rows,axis=0)
            errs.append([100*a/c,100*b/c])
            if variant=='tag_zero':break
        print(variant,errs,flush=True)
        out[variant]=errs
    (HERE/'tag_check.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':run()

