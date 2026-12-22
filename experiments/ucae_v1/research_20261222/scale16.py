import numpy as np
for n in ("lin","rub"):
    d=np.load(f"hyb/test_olbc_{n}.npz"); y=d["y_kept"].astype(np.float64); p=d["p_kept"]; s=d["s"][:,None,:5] if d["s"].shape[1]>=5 else d["s"][:,None]
    m=np.isfinite(p); den=np.where(m,np.abs(y),0).sum((0,1))
    for b in (None,16,12,10,8):
        if b is None: q=p
        else:
            st=20/2**b; ls=np.log10(np.abs(s)); q=p*10**(np.round((ls+10)/st)*st-10-ls)
        e=100*np.where(m,np.abs(q-y),0).sum((0,1))/den
        print(n,"scale bits",b,np.round(e,3),"mean",round(np.nanmean(e),3))
