# Synthesises every sentence (cached by text), builds narration.wav and timeline.js (cue times, caption times).
import hashlib, json, pathlib, sys
import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # below-normal priority
import numpy as np, soundfile as sf
from script2 import SCENES, spoken

VOICE, SPEED, STEPS = "F3", 1.04, 16
LEAD, GAP, TAIL = 0.8, 0.62, 0.9          # silence before a scene's first sentence, between sentences, after the last
C = pathlib.Path("clips"); C.mkdir(exist_ok=True)
tts = style = None


def clip(text):
    global tts, style
    f = C / (hashlib.md5(f"{VOICE}{SPEED}{STEPS}{text}".encode()).hexdigest()[:14] + ".wav")
    if not f.exists():
        if tts is None:
            from supertonic import TTS
            import os; tts = TTS(intra_op_num_threads=int(os.environ.get('TTS_THREADS', '2'))); style = tts.get_voice_style(VOICE)
        # one piece gives at most about 29 s of sound: a longer text is squeezed into that time and words get lost (seen at 276 characters),
        # so a long text is spoken in pieces of one or two sentences
        w, _ = tts.synthesize(text, voice_style=style, lang="ko", total_steps=STEPS, speed=SPEED, max_chunk_length=100 if len(text) > 150 else 400, silence_duration=0.34)
        sf.write(f, w[0], tts.sample_rate)
    w, sr = sf.read(f, dtype="float32")
    on = np.flatnonzero(np.abs(w) > 0.006)                       # trim silence, keep 40 ms
    return w[max(0, on[0] - int(.04 * sr)):on[-1] + int(.12 * sr)], sr


t, parts, out, clips = 0.0, [], [], []
for sid, chap, sents in SCENES:
    s0, cues = t, []
    parts.append(np.zeros(int(LEAD * 44100), "float32")); t += LEAD
    for j, (cap, sp, *key) in enumerate(sents):
        txt = spoken(cap, sp); w, sr = clip(txt); assert sr == 44100
        rms = np.sqrt(np.mean(w[np.abs(w) > .01] ** 2)); w = w * (0.09 / rms)
        d = len(w) / sr
        segs = [s.strip() for s in cap.split("|")]; L = [len(s.replace(" ", "")) for s in segs]; a = t; caps = []
        for s, l in zip(segs, L):
            b = a + d * l / sum(L); caps.append([s, round(a, 3), round(b, 3)]); a = b
        caps[-1][2] = round(t + d + GAP * .7, 3)
        cues.append({"t": round(t, 3), "e": round(t + d, 3), "caps": caps, **({"x": key[0]} if key else {})}); clips.append((sid, j, txt, round(d, 2)))
        gap = GAP if j < len(sents) - 1 else TAIL + (1.6 if sid == "end" else 0)
        parts += [w, np.zeros(int(gap * sr), "float32")]; t += d + gap
    out.append({"id": sid, "chap": chap, "s": round(s0, 3), "e": round(t, 3), "cues": cues})
wav = np.concatenate(parts); wav = np.clip(wav, -.98, .98)
print("peak", np.abs(np.concatenate(parts)).max(), "length", round(len(wav) / 44100, 1), "s; timeline", round(t, 1))
sf.write("narration2.wav", wav, 44100)
open("timeline2.js", "w", encoding="utf8").write("window.TL=" + json.dumps(out, ensure_ascii=False) + ";")
json.dump(clips, open("clips2.json", "w", encoding="utf8"), ensure_ascii=False)
for s in out: print(s["id"], s["s"], round(s["e"] - s["s"], 1))
