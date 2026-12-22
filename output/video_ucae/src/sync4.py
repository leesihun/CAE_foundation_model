import json,subprocess,sys,difflib,re
from faster_whisper import WhisperModel
from script2 import *
TL=json.loads(open('timeline2.js',encoding='utf8').read()[10:-1]); m=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=4)
F=r"C:\Users\Lee\AppData\Local\Programs\Python\Python310\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
SRC={s[0]:s[2] for s in SCENES} if 'SCENES' in globals() else None
n=lambda s:re.sub(r'[^가-힣0-9]','',s)
for sid in sys.argv[2:]:
    q=next(s for s in TL if s['id']==sid)
    for k,c in enumerate(q['cues']):
        w=f'tmp_{sys.argv[1]}.wav'
        subprocess.run([F,'-y','-loglevel','error','-ss',str(max(0,c['t']-.1)),'-t',str(c['e']-c['t']+.2),'-i','narration2.wav','-ar','16000',w])
        h=' '.join(x.text for x in m.transcribe(w,language='ko')[0]); sp=spoken(*SRC[sid][k])
        print(sid,k,round(difflib.SequenceMatcher(None,n(sp),n(h)).ratio(),2),'|',sp,'->',h,flush=True)
