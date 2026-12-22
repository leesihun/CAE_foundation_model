# grab5.py out scene+sec ... : frames of the rendered film (seg5) at scene start + seconds -> still/<out>.png contact sheet
import sys,json,subprocess,os
from concurrent.futures import ThreadPoolExecutor
from PIL import Image,ImageDraw
F=r"C:\Users\Lee\AppData\Local\Programs\Python\Python310\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
T={s['id']:s for s in json.loads(open('timeline2.js',encoding='utf8').read()[10:-1])}
out,*want=sys.argv[1:]; os.makedirs('still/g',exist_ok=True)
def run(w):
    s,d=w.split('+'); t=round(T[s]['s']+float(d),3); f=f'still/g/{s}_{d}.png'
    subprocess.run([F,'-y','-loglevel','error','-f','concat','-safe','0','-ss',str(t),'-i','seg5/list.txt','-frames:v','1','-vf','scale=960:-1',f],check=True,creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    return w,f
R=list(ThreadPoolExecutor(8).map(run,want))
W=Image.new('RGB',(2*970,-(-len(R)//2)*550),'#888')
for i,(w,f) in enumerate(R):
    W.paste(Image.open(f).convert('RGB'),((i%2)*970,(i//2)*550)); ImageDraw.Draw(W).text(((i%2)*970+6,(i//2)*550+4),w,fill='#f0f')
W.save(f'still/{out}.png'); print(out,len(R))
