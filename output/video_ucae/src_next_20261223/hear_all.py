# Listens to every cue of narration2.wav (or only the cues named as sid:k) and compares with the script.
# Full results -> hear_all.json ; one compact line per cue that differs -> hear_all.txt (utf-8)
import json, subprocess, sys, difflib, re, ctypes, io
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)      # idle priority
from faster_whisper import WhisperModel
from script2 import *
TL = json.loads(open('timeline2.js', encoding='utf8').read()[10:-1])
m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2)
F = r"C:\Users\Lee\AppData\Local\Programs\Python\Python310\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe"
SRC = {s[0]: s[2] for s in SCENES}
n = lambda s: re.sub(r'[^가-힣0-9]', '', s)
PR = '구조해석 설명입니다. 노드, 토큰, 벡터, 쿼리, 내적, 어텐션, 소프트맥스, 마스크, 가중합, 변위, 응력, 브래킷, 사인, 코사인, 푸리에 피처, 포지셔널 인코딩, 로프, 엠엘피, 블록, 레이어 노멀라이제이션, 크로스 어텐션, 태그, 디코더.'
want = set(sys.argv[1:])
try: R = json.load(open('hear_all.json', encoding='utf8'))
except Exception: R = {}
out = io.open('hear_all.txt', 'a' if want else 'w', encoding='utf8')
for q in TL:
    for k, c in enumerate(q['cues']):
        key = f"{q['id']}:{k}"
        if want and key not in want: continue
        w = 'tmp_ha.wav'
        subprocess.run([F, '-y', '-loglevel', 'error', '-ss', str(max(0, c['t'] - .1)), '-t', str(c['e'] - c['t'] + .2), '-i', 'narration2.wav', '-ar', '16000', w])
        sp = spoken(*SRC[q['id']][k][:2])
        h = ' '.join(x.text for x in m.transcribe(w, language='ko', initial_prompt=PR, beam_size=5)[0])
        a, b = n(sp), n(h); sm = difflib.SequenceMatcher(None, a, b, autojunk=False); r = round(sm.ratio(), 2)
        d = [f"{a[i1:i2]}>{b[j1:j2]}" for t, i1, i2, j1, j2 in sm.get_opcodes() if t != 'equal']
        R[key] = {'r': r, 'sp': sp, 'h': h, 'dur': round(c['e'] - c['t'], 2), 'cps': round(len(a) / (c['e'] - c['t']), 2)}
        out.write(f"{key} {r} cps={R[key]['cps']} | " + ' ; '.join(d) + "\n"); out.flush()
        json.dump(R, open('hear_all.json', 'w', encoding='utf8'), ensure_ascii=False, indent=0)
print('done', len(R))
