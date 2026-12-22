# chk5.py clipdir film : every lesson clip against the whole film - duration, first video time, and pictures at four times
import sys,subprocess,re,os
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageChops,ImageStat
import lessons
F=lessons.F; D,FILM=sys.argv[1],sys.argv[2]; os.makedirs('still/chk',exist_ok=True); low=dict(creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
def frame(src,t,out):
    subprocess.run([F,'-y','-loglevel','error','-ss',f'{t:.3f}','-i',src,'-frames:v','1','-vf','scale=480:-1',out],check=True,**low); return Image.open(out).convert('RGB')
def one(k):
    sc=lessons.L[k][0].split(); a,b=lessons.T[sc[0]]['s'],lessons.T[sc[-1]]['e']; d=b-a
    o=subprocess.run([F,'-i',f'{D}/{k}.mp4'],capture_output=True,text=True,encoding='utf8',errors='replace',**low).stderr
    m=re.search(r'Duration: (\d+):(\d+):([\d.]+)',o); dur=int(m[1])*3600+int(m[2])*60+float(m[3])
    p=subprocess.run([F,'-loglevel','error','-i',f'{D}/{k}.mp4','-map','0:v','-c','copy','-f','framecrc','-'],capture_output=True,text=True,**low).stdout
    pts=sorted(int(l.split(',')[2]) for l in p.splitlines() if l and l[0]!='#'); diff=[]
    for j,t in enumerate((1.5,d*.37,d*.71,d-1.5)):
        x,y=frame(f'{D}/{k}.mp4',t,f'still/chk/{k}_{j}c.png'),frame(FILM,a+t,f'still/chk/{k}_{j}f.png')
        diff.append(round(sum(ImageStat.Stat(ImageChops.difference(x,y)).mean)/3,2))
    ok=abs(dur-d)<0.12 and pts[0]==0 and max(diff)<4
    return f"{'OK ' if ok else 'BAD'} {k:9s} want {d:7.2f} has {dur:7.2f} first pts {pts[0]} frames {len(pts)} picture difference {diff}"
for r in ThreadPoolExecutor(3).map(one,lessons.L): print(r,flush=True)
