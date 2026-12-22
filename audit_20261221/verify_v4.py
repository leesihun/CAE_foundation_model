"""Check the chart, examples and the spatial error observation in UCAE v4."""
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET
import re,json,sys,numpy as np
from scipy.spatial import cKDTree
here=Path(__file__).resolve().parent
ex=here.parent/'experiments/ucae_v1'
sys.path[:0]=[str(here.parent/'data/ariadne/repo'),str(here/'deps')]
from ariadne.joint.patch_cache import build_leaf_cache
log=ex/'runs/recon_h5_v2/log.txt'
values={int(t):(float(v),float(s)) for t,v,s in re.findall(r'^step (\d+) loss_v (\S+) loss_logs (\S+)',log.read_text(),re.M)}
z=ZipFile(here.parent/'output/UCAE_encoder_KO_v4.pptx')
r={}
for n in z.namelist():
    if not re.match(r'ppt/charts/chart\d+.xml$',n): continue
    series=ET.fromstring(z.read(n)).findall('.//{*}ser')
    if not series or not any('loss' in (e.text or '') or '손실' in (e.text or '') for e in series[0].findall('.//{*}v')):continue
    for i,s in enumerate(series):
        steps=[int(e.text) for e in s.findall('.//{*}cat//{*}v')]
        y=[float(e.text) for e in s.findall('.//{*}val//{*}v')]
        assert y==[values[t][i] for t in steps]
        r['loss'+str(i)]=dict(first=steps[0],last=steps[-1],count=len(steps),first_y=y[0],last_y=y[-1])
assert 'loss1' in r
# Test all unique edges among 4-NN, compare jumps in absolute residuals at comparable lengths.
a=np.load(ex/'ariadne_ref/recon_olbc_sqh_linear_item0.npz')
x=a['coords'].astype(np.float32)
lc=build_leaf_cache(x,32,base_div=8,max_depth=12,knn=12)
idx=np.empty(len(x),int)
idx[lc.perm]=np.repeat(np.arange(lc.n_leaves),lc.count)
assert lc.n_leaves==1145
j=cKDTree(x).query(x,k=5)[1][:,1:].ravel()
i=np.repeat(np.arange(len(x)),4)
i,j=np.unique(np.sort(np.stack([i,j],1),axis=1),axis=0).T
d=np.linalg.norm(x[i]-x[j],axis=1)
bins=np.quantile(d,np.linspace(0,1,11))
cross=idx[i]!=idx[j]
score=[]
for y in [np.abs(a['pred'][0]-a['true'][0]),a['true'][0]]:
    dy=abs(y[i]-y[j])
    zvals=np.searchsorted(bins[1:-1],d)
    stat=[]
    for k in range(10):
        m=zvals==k
        stat.append([int(m.sum()),float(dy[m&cross].mean()),float(dy[m&~cross].mean())])
    nw,u,v=np.array(stat).T
    score.append(dict(cross_to_same=float(nw.dot(u)/nw.dot(v)),bins=stat))
r['nearest4']=dict(edges=len(i),cross=int(cross.sum()),absolute_error=score[0],truth_control=score[1])
print(r['loss0'],r['loss1'],len(i),int(cross.sum()),[s['cross_to_same'] for s in score])
(here/'v4_check.json').write_text(json.dumps(r,indent=1))

