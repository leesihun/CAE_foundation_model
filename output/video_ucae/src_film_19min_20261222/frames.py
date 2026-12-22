# frames.py film.mp4 out k n : contact sheets (part k of n) of the encoded film, one frame every 9 s
import sys,subprocess,io,json
from PIL import Image
F=r"C:\Users\Lee\AppData\Local\Programs\Python\Python310\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
f,out,k,n=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4])
T=[4+9*i for i in range(104)]; T=T[len(T)*k//n:len(T)*(k+1)//n]; I=[]
for t in T:
    b=subprocess.run([F,'-loglevel','error','-ss',str(t),'-i',f,'-frames:v','1','-vf','scale=640:-1','-f','image2pipe','-c:v','png','-'],capture_output=True).stdout; I.append(Image.open(io.BytesIO(b)))
W=Image.new('RGB',(3*646,-(-len(I)//3)*366),'#888')
for i,x in enumerate(I): W.paste(x,(i%3*646,i//3*366))
W.save(f'still/{out}{k}.png'); print(k,T[0],T[-1])
