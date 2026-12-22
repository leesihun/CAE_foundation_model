# enc.py crf outdir [join] : encode the segments with four parallel workers (below-normal priority), then join them with the narration
import subprocess,sys,os,time
from concurrent.futures import ThreadPoolExecutor
F=r"C:\Users\Lee\AppData\Local\Programs\Python\Python310\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
crf,out=sys.argv[1],sys.argv[2]; os.makedirs(out,exist_ok=True); L=[l.split("'")[1] for l in open('seg2/list.txt')]; t0=time.time()
def run(n):
    if len(sys.argv)>3 and sys.argv[3]=='join': return 0   # 'join' = reuse the encoded segments
    r=subprocess.run([F,'-y','-loglevel','error','-i','seg2/'+n,'-an','-c:v','libx264','-preset','slow','-tune','animation','-crf',crf,'-maxrate','1200k','-bufsize','6000k','-g','150','-threads','5','-pix_fmt','yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',f'{out}/{n}'],creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS).returncode
    print(n,r,os.path.getsize(f'{out}/{n}'),round(time.time()-t0),flush=True); return r
assert not any(ThreadPoolExecutor(4).map(run,sorted(L,key=lambda n:-os.path.getsize('seg2/'+n))))
open(out+'/list.txt','w').write(''.join(f"file '{n}'\n" for n in L))
subprocess.run([F,'-y','-loglevel','error','-f','concat','-safe','0','-i',out+'/list.txt','-i','narration2.wav','-map','0:v','-map','1:a','-c:v','copy','-af','loudnorm=I=-16:TP=-1.5:LRA=11','-ar','32000','-ac','1','-c:a','aac','-b:a','40k','-movflags','+faststart',f'film_{out}.mp4'],check=True)
print('total',os.path.getsize(f'film_{out}.mp4'),round(time.time()-t0),flush=True)
