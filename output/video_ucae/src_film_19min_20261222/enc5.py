# enc5.py crf outdir height [join] : encodes the parts of seg5 in parallel (below-normal priority) at the given height,
# then joins them with the narration -> film_<outdir>.mp4. A two-pass encode of the whole film is too slow (lookahead on one thread).
import subprocess,sys,os,time
from concurrent.futures import ThreadPoolExecutor
F=r"C:\Users\Lee\AppData\Local\Programs\Python\Python310\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
crf,out,H=sys.argv[1],sys.argv[2],sys.argv[3]; os.makedirs(out,exist_ok=True); L=[l.split("'")[1] for l in open('seg5/list.txt')]; t0=time.time()
vf=[] if H=='1080' else ['-vf',f'scale=-2:{H}:flags=lanczos']
def run(n):
    if 'join' in sys.argv[4:]: return 0   # 'join' = reuse the encoded parts
    r=subprocess.run([F,'-y','-loglevel','error','-i','seg5/'+n,'-an',*vf,'-c:v','libx264','-preset','slow','-tune','animation','-crf',crf,'-maxrate','1200k','-bufsize','6000k','-g','150','-threads','4','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',f'{out}/{n}'],creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS).returncode
    print(n,r,os.path.getsize(f'{out}/{n}'),round(time.time()-t0),flush=True); return r
assert not any(ThreadPoolExecutor(7).map(run,sorted(L,key=lambda n:-os.path.getsize('seg5/'+n))))
open(out+'/list.txt','w').write(''.join(f"file '{n}'\n" for n in L))
subprocess.run([F,'-y','-loglevel','error','-f','concat','-safe','0','-i',out+'/list.txt','-i','narration2.wav','-map','0:v','-map','1:a','-c:v','copy','-af','loudnorm=I=-16:TP=-1.5:LRA=11','-ar','32000','-ac','1','-c:a','aac','-b:a','40k','-movflags','+faststart',f'film_{out}.mp4'],check=True)
print('total',os.path.getsize(f'film_{out}.mp4'),sum(os.path.getsize(f'{out}/{n}') for n in L),round(time.time()-t0),flush=True)
