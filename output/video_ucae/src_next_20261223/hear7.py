import json,subprocess,sys,difflib,re,ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
from faster_whisper import WhisperModel
from script2 import *
TL=json.loads(open('timeline2.js',encoding='utf8').read()[10:-1]); m=WhisperModel("small",device="cpu",compute_type="int8",cpu_threads=2)
F=r"C:\Users\Lee\AppData\Local\Programs\Python\Python310\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
SRC={s[0]:s[2] for s in SCENES}
n=lambda s:re.sub(r'[^가-힣0-9]','',s)
PR='구조해석 설명입니다. 노드, 토큰, 벡터, 쿼리, 내적, 어텐션, 소프트맥스, 마스크, 가중합, 변위, 응력, 브래킷, 사인, 코사인, 푸리에 피처, 포지셔널 인코딩, 로프, 엠엘피, 블록, 레이어 노멀라이제이션, 크로스 어텐션, 태그, 디코더.'
for a in sys.argv[1:]:
    sid,k=a.split(':'); k=int(k); q=next(s for s in TL if s['id']==sid); c=q['cues'][k]; w=f'tmp_h5_{sid}{k}.wav'
    subprocess.run([F,'-y','-loglevel','error','-ss',str(max(0,c['t']-.1)),'-t',str(c['e']-c['t']+.2),'-i','narration2.wav','-ar','16000',w])
    sp=spoken(*SRC[sid][k][:2])
    for name,kw in (('primed',{'initial_prompt':PR,'beam_size':5}),):
        h=' '.join(x.text for x in m.transcribe(w,language='ko',**kw)[0])
        print(sid,k,name,round(difflib.SequenceMatcher(None,n(sp),n(h)).ratio(),2),'|',sp,'->',h,flush=True)
