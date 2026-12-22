# all5.py [scene ids...] : renders the given scenes (default: all) in parts of at most 45 s, nine at a time, below-normal priority;
# seg5/list.txt always lists every part of the whole film in order, so a change to one scene needs only that scene again.
import subprocess,sys,json,os,time,math
from concurrent.futures import ThreadPoolExecutor
FPS=30; TL=json.loads(open('timeline2.js',encoding='utf8').read()[10:-1]); want=set(sys.argv[1:]) or {s['id'] for s in TL}
parts=[]
for i,s in enumerate(TL):
    a,b=round(s['s']*FPS),round(s['e']*FPS); k=math.ceil((b-a)/1350)
    for j in range(k): parts.append((f"{i:02d}_{s['id']}_{j}",a+(b-a)*j//k,a+(b-a)*(j+1)//k,s['id']))
assert parts[0][1]==0 and all(parts[i][2]==parts[i+1][1] for i in range(len(parts)-1)) and parts[-1][2]==round(TL[-1]['e']*FPS)
open('seg5/list.txt','w').write(''.join(f"file '{n}.mp4'\n" for n,_,_,_ in parts))
json.dump([[n,a,b] for n,a,b,_ in parts],open('seg5/parts.json','w'))
todo=[p for p in parts if p[3] in want]; t0=time.time()
for n,*_ in todo:
    if os.path.exists(f'seg5/{n}.mp4'): os.remove(f'seg5/{n}.mp4')
def run(p):
    n,a,b,_=p; r=subprocess.run([sys.executable,'render5.py',n,str(a),str(b)],stdout=open(f'seg5/{n}.log','w'),stderr=subprocess.STDOUT,creationflags=subprocess.IDLE_PRIORITY_CLASS).returncode
    print(n,b-a,'rc',r,round(time.time()-t0),flush=True); return r
R=list(ThreadPoolExecutor(int(os.environ.get('RENDER_WORKERS','3'))).map(run,sorted(todo,key=lambda p:p[1]-p[2])))
miss=[n for n,*_ in parts if not os.path.exists(f'seg5/{n}.mp4')]
print('parts',len(parts),'rendered',len(todo),'failed',sum(1 for r in R if r),'missing',miss,'frames',parts[-1][2],round(time.time()-t0),flush=True)
