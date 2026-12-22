# aud5.py clipdir film : the sound of every lesson clip against the sound of the whole film at the clip's place in the timeline.
# For each clip: the shift (ms) at which its sound fits the film's sound best, and how alike the two are there (1 = the same).
import sys,subprocess,numpy as np
import lessons
F=lessons.F; D,FILM=sys.argv[1],sys.argv[2]; R=8000; W=3*R
low=dict(creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
def pcm(src):
    o=subprocess.run([F,'-loglevel','error','-threads','1','-i',src,'-vn','-ac','1','-ar',str(R),'-f','f32le','-'],capture_output=True,check=True,**low).stdout
    return np.frombuffer(o,dtype=np.float32)
film=pcm(FILM); print('film sound',round(len(film)/R,2),'s',flush=True); bad=0
for k in lessons.L:
    sc=lessons.L[k][0].split(); a,b=lessons.T[sc[0]]['s'],lessons.T[sc[-1]]['e']
    c=pcm(f'{D}/{k}.mp4'); n=min(len(c),int((b-a)*R)); x=c[:n]
    i0=int(round(a*R))-W; ref=np.zeros(n+2*W,dtype=np.float32); lo,hi=max(i0,0),min(i0+n+2*W,len(film)); ref[lo-i0:hi-i0]=film[lo:hi]
    N=1<<int(np.ceil(np.log2(len(ref)+n)))
    cc=np.fft.irfft(np.fft.rfft(ref,N)*np.conj(np.fft.rfft(x,N)),N)[:2*W+1]   # cc[j] = sum over t of ref[t+j]*x[t]
    j=int(np.argmax(cc)); lag=(j-W)/R; seg=ref[j:j+n]
    r=float(np.dot(seg,x)/(np.linalg.norm(seg)*np.linalg.norm(x)+1e-12))
    ok=abs(lag)<0.08 and r>0.9 and abs(len(c)/R-(b-a))<0.15; bad+=not ok
    print('OK ' if ok else 'BAD',f'{k:9s} sound shift {lag*1000:7.1f} ms  likeness {r:.3f}  clip sound {len(c)/R:7.2f} s  want {b-a:7.2f} s',flush=True)
print('bad',bad)
