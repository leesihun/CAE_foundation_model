# render5.py name a b : frames [a,b) of the film -> seg5/<name>.mp4 ; a frame is captured only when its state changes
import sys,json,os,subprocess,time
import imageio_ffmpeg
from playwright.sync_api import sync_playwright
name,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); FPS=30
ff=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','image2pipe','-c:v','mjpeg','-framerate',str(FPS),'-i','-',
 '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','veryfast','-tune','animation','-crf','20','-g','60','-threads','2',
 '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',f'seg5/{name}.tmp.mp4'],stdin=subprocess.PIPE)
err=0
def onerr(e):
    global err; err+=1; print('ERR',e,flush=True)
with sync_playwright() as p:
    br=p.chromium.launch(); g=br.new_page(viewport={'width':1280,'height':720},device_scale_factor=1.5)
    g.on('pageerror',onerr)
    g.goto('file:///'+os.getcwd().replace('\\','/')+'/film2.html'); g.evaluate('ready'); g.evaluate('window.SIG=1')
    old=img=None; shots=0; t0=time.time()
    for f in range(a,b):
        sig=g.evaluate(f'seek({f/FPS})')
        if sig!=old: img=g.screenshot(type='jpeg',quality=95); old=sig; shots+=1
        ff.stdin.write(img)
        if (f-a)%300==0: print(name,f-a,b-a,shots,round(time.time()-t0),flush=True)
    br.close()
ff.stdin.close(); r=ff.wait()
if r==0 and err==0: os.replace(f'seg5/{name}.tmp.mp4',f'seg5/{name}.mp4')
print('done',name,r,err,shots,b-a,round(time.time()-t0),flush=True); sys.exit(1 if r or err else 0)
