# lessons.py crf outdir [posters] [lesson id ...] : cuts the film into one clip per lesson (run in the folder that holds seg5/ and narration2.wav).
# Every scene fades from and to black, so the clips start and end at scene borders. 'posters' = only the poster pictures; ids = only those lessons.
# A clip that starts at 0 gets no -ss: with '-ss 0' the concat reader starts at the second keyframe (2 s late) and runs 2 s into the next scene.
import json,subprocess,sys,os,time,pathlib
from concurrent.futures import ThreadPoolExecutor
F=r"C:\Users\Lee\AppData\Local\Programs\Python\Python310\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
SEG='seg5/list.txt'
# lesson id: (scenes, scene of the poster picture, place in that scene as 'cue+fraction': cue = number of a main cue or the key of a card)
L={'problem':('hook why','why','5+.86'),'req':('req','req','7+.79'),'overview':('map','map','12+.92'),'scale':('scale','scale','5+.7'),'token':('wave mlp','mlp','4+.77'),
   'ident':('ident','ident','6+.6'),'attn':('attn','attn','4+.9'),'pool':('pool','pool','4+.89'),'rope':('rope','rope','7+.9'),'pos':('pos','pos','2+.69'),'encoder':('allnodes','allnodes','3+.83'),
   'decoder':('dec','dec','7+.77'),'train':('train','train','2+.61'),'limits':('result','result','1+.82'),'interp':('interp','interp','7+.9'),'interp2':('interp2','interp2','3+.95'),'variant':('variant','variant','4+.75'),'check':('check end','check','3+.36')}
T={s['id']:s for s in json.loads((pathlib.Path(__file__).parent/'timeline2.js').read_text(encoding='utf8')[10:-1])}
def when(k):
    s=T[L[k][1]]; c,f=L[k][2].split('+'); q=[x for x in s['cues'] if 'x' not in x][int(c)] if c.isdigit() else next(x for x in s['cues'] if x.get('x')==c)
    return q['t']+float(f)*(q['e']-q['t'])
if __name__=='__main__':
    crf,out=sys.argv[1],sys.argv[2]; os.makedirs(out,exist_ok=True); t0=time.time(); low=dict(creationflags=subprocess.IDLE_PRIORITY_CLASS,check=True)
    span=lambda k:(T[L[k][0].split()[0]]['s'],T[L[k][0].split()[-1]]['e'])
    if not os.path.exists('nar_norm.wav'): subprocess.run([F,'-y','-loglevel','error','-i','narration2.wav','-af','loudnorm=I=-16:TP=-1.5:LRA=11','-ar','32000','-ac','1','nar_norm.wav'],**low)
    def run(k):
        a,b=span(k); d=b-a; src=['-f','concat','-safe','0','-ss']; cut=[*src,str(a)] if a>0 else src[:-1]
        subprocess.run([F,'-y','-loglevel','error',*src,str(round(when(k),3)),'-i',SEG,'-frames:v','1','-vf','scale=1280:-1','-q:v','4',f'{out}/{k}.jpg'],**low)
        subprocess.run([F,'-y','-loglevel','error','-i',f'{out}/{k}.jpg','-vf','scale=400:-1','-q:v','5',f'{out}/{k}_t.jpg'],**low)
        if 'posters' in sys.argv[3:]: return
        subprocess.run([F,'-y','-loglevel','error',*cut,'-t',str(d),'-i',SEG,'-ss',str(a),'-t',str(d),'-i','nar_norm.wav','-map','0:v','-map','1:a','-c:v','libx264','-preset','medium','-tune','animation','-crf',crf,'-maxrate','1300k','-bufsize','6500k','-g','150','-threads',os.environ.get('ENC_THREADS','3'),'-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv','-ar','32000','-ac','1','-c:a','aac','-b:a','48k','-movflags','+faststart',f'{out}/{k}.mp4'],**low)
        print(k,round(d,2),os.path.getsize(f'{out}/{k}.mp4'),round(time.time()-t0),flush=True)
    todo=[k for k in L if k in sys.argv[3:]] or list(L)
    list(ThreadPoolExecutor(int(os.environ.get('ENC_WORKERS','2'))).map(run,sorted(todo,key=lambda k:span(k)[0]-span(k)[1])))
