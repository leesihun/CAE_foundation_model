# After speak2.py: replaces the sentence of cue dec/5 in narration2.wav by a clearer one ("212 MPa" instead of "212였습니다"),
# squeezed to the old length so that timeline2.js and the frames stay valid.
import re, subprocess, numpy as np, soundfile as sf
src = open('speak2.py', encoding='utf8').read(); ns = {}; exec(src[:src.index('\nt, parts, out')], ns)
S0, SR = 456.513, 44100
old, _ = ns['clip']('읽어 온 벡터에서 눌린 값 일점육구가 나옵니다. 누르기를 거꾸로 하고 크기를 곱하면, 이백십삼 메가파스칼입니다. 넣은 값은 이백십이였습니다.')
new, _ = ns['clip']('읽어 온 벡터에서 눌린 값 일점육구가 나옵니다. 누르기를 거꾸로 하고 크기를 곱하면, 이백십삼 메가파스칼입니다. 넣은 값은 이백십이 메가파스칼입니다.')
r = len(new) / len(old); print('tempo', r)
sf.write('tmp_a.wav', new, SR); subprocess.run([r'C:\Users\Lee\AppData\Local\Programs\Python\Python310\lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe', '-y', '-loglevel', 'error', '-i', 'tmp_a.wav', '-af', f'atempo={r}', 'tmp_b.wav'], check=True)
w, _ = sf.read('tmp_b.wav', dtype='float32'); w = w * (0.09 / np.sqrt(np.mean(w[np.abs(w) > .01] ** 2)))
n, _ = sf.read('narration2.wav', dtype='float32'); a = int(S0 * SR) - 400; L = len(old) + 4000
n[a:a + L] = 0; n[a + 400:a + 400 + min(len(w), L)] = w[:L]
sf.write('narration2.wav', np.clip(n, -.98, .98), SR)
