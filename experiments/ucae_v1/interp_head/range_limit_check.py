import json,os,numpy as np
fs=("direct","nearest","snap_deg2","snap_mix","L2","LM","clip_deg1","oct_deg1","oct_idw"); T={}
wr=[]
for s in ("ex1","ex2","ex5","ex6","ex8","ex9","ex10","olbc_lin","olbc_rub"):
    p=f"r_local/share_v2/{s}.json"
    if not os.path.exists(p): print("missing",s); continue
    r=json.load(open(p))[s]; use=set.intersection(*(set(v) for v in r.values()))
    print(f"\n{s} n={max(v['n'] for v in next(iter(r.values())).values())} ch={len(use)}  "+" ".join(f"{f:>9s}" for f in fs))
    for g,chs in r.items():
        o={f:[] for f in fs}
        for c in sorted(use):
            v=chs[c]; few=abs(v["snap_mix"]["l1"]-v["mix"]["l1"])>1e-12 or abs(v["snap_deg2"]["l1"]-v["deg2"]["l1"])>1e-12
            v=dict(v,L2=v["snap_deg2"] if few else v["clip_deg2"],LM=v["snap_mix"] if few else v["clip_mix"])
            for f in fs:o[f].append(v[f]["l1"])
            if g.startswith("rand"): wr.append((v["LM"]["l1"]-v["snap_mix"]["l1"],(v["LM"]["l1"]/max(v["snap_mix"]["l1"],1e-9)-1)*100,s,g,c))
        T.setdefault(g,{})[s]=[np.mean(o[f]) for f in fs]
        print(f"{g:20s}"+" ".join(f"{np.mean(o[f]):9.3f}" for f in fs))
st=[s for s in T["rand50"] if s.startswith("ex")]; print("\nmean over",st)
for g in T: print(f"{g:20s}"+" ".join(f"{x:9.3f}" for x in np.mean([T[g][s] for s in st],0)))
wr.sort(); print("random settings: largest decrease",wr[:3],"largest increase",wr[-3:])
