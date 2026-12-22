"""Read-only parity and failure probes for current OLBC code path."""
from pathlib import Path
import json, sys, numpy as np, h5py, torch, yaml
HERE=Path(__file__).resolve().parent
EXP=HERE.parent/'experiments/ucae_v1'
REPO=HERE.parent/'data/ariadne/repo'
sys.path[:0]=[str(EXP),str(REPO)]
import olbc, data, h5data, model, train, preprocess_olbc
from ariadne.joint.registry import subsample_members
torch.set_num_threads(2)
torch.manual_seed(0)
reg=yaml.safe_load((REPO/'ariadne/joint/registry.yaml').read_text(encoding='utf8'))['datasets']['olbc_sqh_rubber']
val=subsample_members(np.arange(8192,8448),reg['subsample']['val']['members'])
assert np.array_equal(val,np.sort(8192+np.random.default_rng(0).choice(256,64,replace=False)))
ex=set(reg['train_exclude']['members'])
out=dict(num_train_rub=sum((300000+i not in ex) for i in range(8192)),val_match=True)
bad=json.loads((HERE/'input_audit.json').read_text())['olbc']['m3']['bad'][0]
with h5py.File(preprocess_olbc.SRC+'m3_test.nc') as f:
    xy,v=olbc.read_row(f,bad)
    it=olbc.Items('olbc_rub',xy,{3:v[None]},[(3,0)])
    s=it[0]
    out.update(rubber_index=bad,valid_fields=list(np.isfinite(s['vals']).all(0).astype(int).tolist()))
    ds=object.__new__(olbc.OLBCData)
    rng=np.random.default_rng(0)
    data.UNK=len(h5data.VOCAB)
    r=ds.item(rng,s,forward=True)
    out['forward_visible_values']=int(r['bmask'].sum())
    out['forward_scale_targets']=int(r['full'].sum())
    r=ds.item(rng,s,recon=True,ni=128,nq=32)
    out['recon_scale_targets']=int(r['full'].sum())
    m=model.UCAE(data.UNK,n_states=4,use_proc=False,bottleneck=1)
    b=data.collate([r],device='cpu')
    loss,*_=train.loss_fn(m,b)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(m.down.weight.grad).all()
    out.update(bottleneck_backward_finite=True,latent_bits=16*15074,ariadne_5fields_bits=23*1145*5)
    try:
        sd=torch.load(EXP/'runs/recon_encdec/model.pt',weights_only=True,map_location='cpu')
        w=m.w_name.weight.detach().clone()
        old=sd['w_name.weight']
        w[:len(old)-1]=old[:-1]
        w[-1]=old[-1]
        sd['w_name.weight']=w
        m.load_state_dict(sd,strict=False)
        out['init_error']=None
    except RuntimeError as e:out['init_error']=str(e)
for mat in [1,2,3]:
    try:
        with h5py.File(preprocess_olbc.SRC+f'm{mat}_train.nc') as f: out[f'm{mat}_train']=len(f['coordinates'])
    except OSError as e:out[f'm{mat}_train']=str(e)
print(out)
(HERE/'olbc_check.json').write_text(json.dumps(out,indent=1))

