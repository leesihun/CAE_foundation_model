# render.py worker n : frames of part `worker` of n -> seg/<worker>.mp4 ; a frame is captured only when its state changes
import sys,json,os,subprocess,time
import imageio_ffmpeg
from playwright.sync_api import sync_playwright
w,n=int(sys.argv[1]),int(sys.argv[2]); FPS=30
TL=json.loads(open('timeline2.js',encoding='utf8').read()[10:-1]); N=int(round(TL[-1]['e']*FPS))
a,b=N*w//n,N*(w+1)//n
ff=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','image2pipe','-c:v','mjpeg','-framerate',str(FPS),'-i','-',
 '-vf','scale=out_color_matrix=bt709:out_range=tv,format=yuv420p','-c:v','libx264','-preset','medium','-tune','animation','-crf','20','-g','60','-threads','2',
 '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',f'seg2/{w}.mp4'],stdin=subprocess.PIPE)
with sync_playwright() as p:
    br=p.chromium.launch(); g=br.new_page(viewport={'width':1280,'height':720},device_scale_factor=1.5)
    g.on('pageerror',lambda e:print('ERR',e,flush=True))
    g.goto('file:///'+os.getcwd().replace('\\','/')+'/film2.html'); g.evaluate('ready')
    old=img=None; shots=0; t0=time.time()
    for f in range(a,b):
        sig=g.evaluate(f'seek({f/FPS})')
        if sig!=old: img=g.screenshot(type='jpeg',quality=95); old=sig; shots+=1
        ff.stdin.write(img)
        if (f-a)%200==0: print(w,f-a,b-a,shots,round(time.time()-t0),flush=True)
    br.close()
ff.stdin.close(); print('done',w,ff.wait(),shots,round(time.time()-t0),flush=True)
