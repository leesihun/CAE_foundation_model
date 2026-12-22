# redo.py sid:k [n]  -> draws the cue's narration n times (the TTS is random per draw), listens to each draw,
# keeps the best one as the cached clip (the old clip is kept as <name>.wav.old). Run speak2.py afterwards.
import hashlib, json, pathlib, sys, difflib, re, ctypes, io, shutil
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x40)
import numpy as np, soundfile as sf
from script2 import SCENES, spoken
from speak2_cfg import VOICE, SPEED, STEPS
from faster_whisper import WhisperModel
from supertonic import TTS
C = pathlib.Path("clips"); SRC = {s[0]: s[2] for s in SCENES}
n = lambda s: re.sub(r'[^가-힣0-9]', '', s.replace('MLP', '엠엘피'))
PR = '구조해석 설명입니다. 노드, 토큰, 벡터, 쿼리, 내적, 어텐션, 소프트맥스, 마스크, 가중합, 변위, 응력, 브래킷, 사인, 코사인, 푸리에 피처, 포지셔널 인코딩, 로프, 엠엘피, 블록, 레이어 노멀라이제이션, 크로스 어텐션, 태그, 디코더.'
m = WhisperModel("small", device="cpu", compute_type="int8", cpu_threads=2)
tts = TTS(intra_op_num_threads=2); style = tts.get_voice_style(VOICE)
out = io.open('redo.txt', 'a', encoding='utf8')
N = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 4
import os; CH = int(os.environ.get('CHUNK', '400'))
for a in [x for x in sys.argv[1:] if ':' in x]:
    sid, k = a.split(':'); k = int(k); txt = spoken(*SRC[sid][k][:2])
    f = C / (hashlib.md5(f"{VOICE}{SPEED}{STEPS}{txt}".encode()).hexdigest()[:14] + ".wav")
    best = None
    for i in range(N):
        w, _ = tts.synthesize(txt, voice_style=style, lang="ko", total_steps=STEPS, speed=SPEED, max_chunk_length=(100 if len(txt) > 150 else 400) if CH == 400 else CH, silence_duration=0.34)
        w = w[0]; sf.write('tmp_redo.wav', w, tts.sample_rate)
        h = ' '.join(x.text for x in m.transcribe('tmp_redo.wav', language='ko', initial_prompt=PR, beam_size=5)[0])
        A, B = n(txt), n(h); sm = difflib.SequenceMatcher(None, A, B, autojunk=False); r = sm.ratio()
        d = [f"{A[i1:i2]}>{B[j1:j2]}" for t, i1, i2, j1, j2 in sm.get_opcodes() if t != 'equal']
        out.write(f"{a} draw{i} {r:.3f} {len(w)/tts.sample_rate:.1f}s | " + ' ; '.join(d) + "\n"); out.flush()
        if best is None or r > best[0]: best = (r, w, i)
        if r > 0.985: break
    if f.exists(): shutil.copy(f, str(f) + '.old')
    sf.write(f, best[1], tts.sample_rate)
    out.write(f"{a} kept draw{best[2]} {best[0]:.3f}\n"); out.flush()
print('done')
