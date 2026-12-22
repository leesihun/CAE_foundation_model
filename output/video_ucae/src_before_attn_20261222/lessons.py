# lessons.py crf outdir : cuts the film into one clip per lesson (run in the folder that holds seg2/ and narration2.wav).
# Every scene fades from and to black, so the clips start and end at scene borders.
import json,subprocess,sys,os,time,pathlib
from concurrent.futures import ThreadPoolExecutor
F=r"C:\Users\Lee\AppData\Local\Programs\Python\Python310\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
# lesson id: (scenes, time of the poster picture in the film)
L={'problem':('hook why',78),'req':('req',160),'overview':('map',212),'scale':('scale',293),'token':('wave mlp',386),'ident':('ident',455),'pool':('pool',488),
   'pos':('pos',553),'encoder':('allnodes',592),'decoder':('dec',676),'train':('train',703),'limits':('result',729),'variant':('variant',780),'check':('check end',915)}
T={s['id']:s for s in json.loads((pathlib.Path(__file__).parent/'timeline2.js').read_text(encoding='utf8')[10:-1])}
if __name__=='__main__':
    crf,out=sys.argv[1],sys.argv[2]; os.makedirs(out,exist_ok=True); t0=time.time(); low=dict(creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS,check=True)
    span=lambda k:(T[L[k][0].split()[0]]['s'],T[L[k][0].split()[-1]]['e'])
    if not os.path.exists('nar_norm.wav'): subprocess.run([F,'-y','-loglevel','error','-i','narration2.wav','-af','loudnorm=I=-16:TP=-1.5:LRA=11','-ar','32000','-ac','1','nar_norm.wav'],**low)
    def run(k):
        a,b=span(k); d=b-a; src=['-f','concat','-safe','0','-ss']
        subprocess.run([F,'-y','-loglevel','error',*src,str(L[k][1]),'-i','seg2/list.txt','-frames:v','1','-vf','scale=1280:-1','-q:v','4',f'{out}/{k}.jpg'],**low)
        subprocess.run([F,'-y','-loglevel','error','-i',f'{out}/{k}.jpg','-vf','scale=400:-1','-q:v','5',f'{out}/{k}_t.jpg'],**low)
        subprocess.run([F,'-y','-loglevel','error',*src,str(a),'-t',str(d),'-i','seg2/list.txt','-ss',str(a),'-t',str(d),'-i','nar_norm.wav','-map','0:v','-map','1:a','-c:v','libx264','-preset','slow','-tune','animation','-crf',crf,'-maxrate','1300k','-bufsize','6500k','-g','150','-threads','5','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv','-ar','32000','-ac','1','-c:a','aac','-b:a','48k','-movflags','+faststart',f'{out}/{k}.mp4'],**low)
        print(k,round(d,2),os.path.getsize(f'{out}/{k}.mp4'),round(time.time()-t0),flush=True)
    list(ThreadPoolExecutor(4).map(run,sorted(L,key=lambda k:span(k)[0]-span(k)[1])))
