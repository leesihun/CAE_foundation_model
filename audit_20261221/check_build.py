"""Read-only snapshot of sources, latest artifacts, and the supplied Ariadne summaries."""
import hashlib, json, h5py, numpy as np, fitz, zipfile, re, datetime, sys
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parent
ex=root/'experiments/ucae_v1'
paper=root/'paper/encoder_method'
deck=max((root/'output').glob('*.pptx'),key=lambda f:f.stat().st_mtime)
ref=ex/'ariadne_ref'
def read(f): return json.loads(f.read_text(encoding='utf-8'))
files=[deck, paper/'encoder_method.pdf',paper/'encoder_method.tex',paper/'references.bib', *paper.glob('*results.*'),
       *ex.glob('*.py'), *ex.glob('runs/*/model.pt'), *ex.glob('runs/*/eval_final.json'),
       *ex.glob('figs/*.py'), *ref.glob('*.*'), root/'data/ariadne/repo/weights/ariadne_final.pt']
def info(f):
    t=f.stat()
    return dict(modified_local=str(datetime.datetime.fromtimestamp(t.st_mtime)),size=t.st_size,
                sha256=hashlib.sha256(f.read_bytes()).hexdigest())
r=dict(checked=str(datetime.datetime.now()),files={str(f.relative_to(root).as_posix()):info(f) for f in files})
with fitz.open(paper/'encoder_method.pdf') as pdf:
    pages=[p.get_text() for p in pdf]
r['pdf_pages']=len(pages)
r['pending_pages']={i+1:t.count('pending') for i,t in enumerate(pages) if 'pending' in t}
with zipfile.ZipFile(deck) as z:
    assert z.testzip() is None
    r['deck']=dict(name=deck.name,n=sum(bool(re.match(r'ppt/slides/slide\d+.xml$', n)) for n in z.namelist()))
r['BF16_vs_FP32']={}
for name,record in read(ref/'ariadne_pretrained_olbc.json')['datasets'].items():
    fp=read(here/('recon_'+name.split('_')[-1]+'.json'))
    assert record['n_items']==fp['n'] and record['n_invalid_pairs']==fp['invalid']
    assert abs(np.mean(list(record['per_field_relL1'].values()))-record['mean_relL1'])<1e-12
    r['BF16_vs_FP32'][name]=dict(n=fp['n'],invalid=fp['invalid'],bf16=record['mean_relL1'],
                               fp32=fp['official']['mean_relL1'],bf16_l2=record['per_field_relL2'])
r['examples']={}
sys.path.insert(0,str(ex))
from preprocess_olbc import SRC
for mat,path in zip(('m1','m2','m3'), ['linear_item0','linear_item256','rubber_item0']):
    a=np.load(ref/('recon_olbc_sqh_'+path+'.npz'))
    with h5py.File(Path(SRC)/(mat+'_test.nc'),'r') as h:
        x=np.stack(h['coordinates'][0,0],1)
        u,t=h['interior/solution'][0,0],h['interior/cauchystress'][0,0]
        y=np.stack([u[0],u[1],t[0],t[1],t[3]])
    assert np.array_equal(a['coords'],x.astype('f4')) and np.array_equal(a['true'],y.astype('f4'))
    err=100*np.abs(a['pred']-a['true']).sum(1)/np.abs(a['true']).sum(1)
    assert np.allclose(err,a['relL1_item'])
    r['examples'][path]=dict(original_test_index=0,material=mat,rel1_pct=err.tolist())
r['storage_assuming_all_5_valid']={str(b):dict(ariadne_discrete_bits=1145*23*5,
    ariadne_cont_bits=1145*9*5*b,ucae4_bits=(15074*4+5)*b,ucae128_bits=(15074*128+5)*b,
    factor_r4=(15074*4+5)*b/(1145*23*5)) for b in (16,32)}
(here/'build_check.json').write_text(json.dumps(r,indent=1,ensure_ascii=False),encoding='utf8')
print({k:v for k,v in r.items() if k!='files'})

