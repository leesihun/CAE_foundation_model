import numpy as np, json
a=np.load('olbc_tmp.npz'); x,qn,nin,idx,dist,y,p,w0,w1,al,T=[a[k] for k in ('x','qn','nin','idx','dist','y','p','w0','w1','all','T')]
e=np.abs(p-y)/np.abs(y); nb=al[nin[idx]]; near=np.abs(nb[:,0]-y)/np.abs(y); spread=(nb.max(1)-nb.min(1))/np.abs(y)
print('median weight sorted layer2',np.round(np.sort(w1,1)[:,::-1].mean(0),3),'layer1',np.round(np.sort(w0,1)[:,::-1].mean(0),3))
c=np.flatnonzero((np.abs(y)>.15)&(e<.03)&(e>.008)&(near>.05)&(np.abs(x[qn]).max(1)<.8)&(spread>.25))
print(len(c)); 
for i in c[:: max(1,len(c)//16)]: print(i,np.round(x[qn[i]],3),'y %.4f p %.4f near %.4f'%(y[i],p[i],nb[i,0]),'w1',np.round(w1[i],2),'w0',np.round(w0[i],2),'nbv',np.round(nb[i],3))
v=lambda s:np.arcsinh(T/s); r=np.sqrt((T**2).mean()); l=np.abs(T).mean(); print('T',r,l,np.abs(T).max(),v(r).min(),v(r).max(),v(l).min(),v(l).max(),'share |v|<0.05 under rms',(np.abs(v(r))<.05).mean(),'under mean',(np.abs(v(l))<.05).mean(), 'peak node',x[np.argmax(np.abs(T))], 'nodes with |y|>rms',(np.abs(T)>r).sum(), 'share of sum sq in top node', (T**2).max()/(T**2).sum())
i=3734; k=lambda v,d=3:round(float(v),d)
enc=np.zeros(len(x),bool); enc[nin]=True; j=qn[i]; c=np.clip(np.abs(al)/np.percentile(np.abs(al),99.5),0,1)
rl=np.arcsinh(T/r); ll=np.arcsinh(T/l); ct=np.clip(np.abs(T)/np.percentile(np.abs(T),99.5),0,1)
O=dict(P=[[k(a),k(b),k(q),int(e),k(ctt)] for (a,b),q,e,ctt in zip(x,c,enc,ct)],j=int(j),q=[k(t,4) for t in x[j]],nb=[[k(x[n][0],4),k(x[n][1],4),k(al[n],3),k(w,3),int(n)] for n,w in zip(nin[idx[i]],w1[i])],y=k(y[i],4),p=k(p[i],4),
 vr=[k(t) for t in rl],vl=[k(t) for t in ll],sr=k(r),sl=k(l,4),mx=k(np.abs(T).max(),1),jm=int(np.argmax(np.abs(T))))
open('data4.js','w').write('window.G4='+json.dumps(O,separators=(',',':'))+';'); print(O['q'],O['nb'],O['y'],O['p'],O['sr'],O['sl'],O['mx'],len(json.dumps(O)))
