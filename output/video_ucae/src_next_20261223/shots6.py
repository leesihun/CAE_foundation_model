# shots6.py out spec ... : stills straight from film2.html (no render). spec = scene:cue+frac or scene:cardkey+frac (e.g. wave:why_cos+.9, rope:3+.5)
# Writes still6/<out>_NN.jpg (1280x720) and a contact sheet still6/<out>.jpg (two columns, 640 px each). One browser, below-normal priority.
import sys, json, os, ctypes
ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
from playwright.sync_api import sync_playwright
from PIL import Image, ImageDraw, ImageFont
out, *specs = sys.argv[1:]
TL = json.loads(open('timeline2.js', encoding='utf8').read()[10:-1]); T = {s['id']: s for s in TL}
def when(spec):
    sid, r = spec.split(':'); k, f = r.rsplit('+', 1) if '+' in r else (r, '0'); s = T[sid]
    if k.lstrip('-').isdigit():
        M = [c for c in s['cues'] if 'x' not in c]; c = M[int(k)]
    else:
        c = next(c for c in s['cues'] if c.get('x') == k)
    return c['t'] + float(f) * (c['e'] - c['t'])
os.makedirs('still6', exist_ok=True); errs = []
with sync_playwright() as p:
    br = p.chromium.launch(); g = br.new_page(viewport={'width': 1280, 'height': 720}, device_scale_factor=1)
    g.on('pageerror', lambda e: errs.append(str(e)))
    g.goto('file:///' + os.getcwd().replace('\\', '/') + '/film2.html'); g.evaluate('ready')
    files = []
    for i, sp in enumerate(specs):
        t = when(sp); g.evaluate(f'seek({t})'); f = f'still6/{out}_{i:02d}.jpg'; g.screenshot(path=f, type='jpeg', quality=88); files.append((sp, t, f))
    br.close()
font = ImageFont.truetype(r'C:\Windows\Fonts\malgun.ttf', 15)
W = Image.new('RGB', (2 * 644, -(-len(files) // 2) * 382), '#555'); d = ImageDraw.Draw(W)
for i, (sp, t, f) in enumerate(files):
    x, y = (i % 2) * 644, (i // 2) * 382; W.paste(Image.open(f).convert('RGB').resize((640, 360), Image.LANCZOS), (x, y + 20)); d.text((x + 4, y + 1), f'{i:02d} {sp} t={t:.1f}', fill='#ff0', font=font)
W.save(f'still6/{out}.jpg', quality=86); print(out, len(files), 'errors', len(errs)); [print('ERR', e) for e in errs[:8]]
