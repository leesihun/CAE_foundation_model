# tpage7.py : checks of the built lesson page (output/artifact_ucae/site) at phone and desktop widths.
# For every view: no sideways scroll, no formula error, no text below 13 px, every picture loaded. Then a few behaviour checks.
import srv, http.server, threading, sys, json
srv.R = r'C:\Users\Lee\Desktop\Huni\Foundation_model\output\artifact_ucae\site'
threading.Thread(target=http.server.ThreadingHTTPServer(('127.0.0.1', 8797), srv.H).serve_forever, daemon=True).start()
from playwright.sync_api import sync_playwright
from PIL import Image
U = 'http://127.0.0.1:8797/index.html'
CHECK = """() => { const v = document.querySelector('.view.on'), bad = [], small = [];
  for (const e of v.querySelectorAll('*')) { const r = e.getBoundingClientRect(); if (!r.width || !r.height) continue;
    if (r.right > innerWidth + 1 && !e.closest('.deck,.z,table,.katex,.chaps,.stills,svg,video') && getComputedStyle(e).position !== 'fixed') bad.push(e.tagName + '.' + e.className + ':' + Math.round(r.right));
    if ([...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim()) && !e.closest('.katex,svg,sup,sub') && parseFloat(getComputedStyle(e).fontSize) < 13) small.push(e.tagName + '.' + e.className + ':' + getComputedStyle(e).fontSize) }
  const wide = [...v.querySelectorAll('table,.katex-display')].filter(e => e.scrollWidth > e.clientWidth + 1 && getComputedStyle(e).overflowX === 'visible').map(e => e.tagName + ':' + e.scrollWidth + '>' + e.clientWidth);
  return { id: v.id, sw: document.documentElement.scrollWidth, iw: innerWidth, kerr: v.querySelectorAll('.katex-error').length, raw: (v.innerText.match(/\\\\\\(|\\\\\\[|\\{\\{/g) || []).length,
    bad: bad.slice(0, 4), small: [...new Set(small)].slice(0, 4), wide: wide.slice(0, 4), imgs: [...v.querySelectorAll('img')].filter(i => i.complete && !i.naturalWidth).length } }"""
fails = 0
with sync_playwright() as p:
    b = p.chromium.launch(channel='msedge', args=['--mute-audio'])
    shots = []
    for w, h, th in ((360, 740, 'dark'), (390, 844, 'light'), (1366, 800, 'light')):
        g = b.new_page(viewport={'width': w, 'height': h}, color_scheme=th); errs = []
        g.on('pageerror', lambda e: errs.append(str(e))); g.on('response', lambda r: errs.append('404 ' + r.url[-50:]) if r.status == 404 else None); g.goto(U); g.wait_for_timeout(1500)
        ids = g.evaluate("[...document.querySelectorAll('.view')].map(v => v.id)")
        for i in ids:
            g.evaluate(f"location.hash = '{i}'"); g.wait_for_timeout(350)
            g.evaluate("document.querySelectorAll('.view.on img[loading=lazy]').forEach(i => i.loading = 'eager')"); g.wait_for_timeout(250 if i not in ('rope', 'home') else 1200)
            r = g.evaluate(CHECK); ok = r['sw'] <= r['iw'] and not r['kerr'] and not r['raw'] and not r['bad'] and not r['small'] and not r['wide'] and not r['imgs']
            if not ok: fails += 1; print('FAIL', w, json.dumps(r, ensure_ascii=False))
            if (i, w) in (('rope', 390), ('rope', 1366)):
                f = f'still6/pg_{i}_{w}.png'; g.screenshot(path=f, full_page=True); shots.append(f)
        print(w, th, 'views', len(ids), 'page errors', len(errs), errs[:2])
        fails += len(errs)
        if w == 390:
            # behaviour: home lists 16 lessons, the lesson without a clip has no video; a lesson with a clip plays from a transcript button
            g.evaluate("location.hash = 'home'"); g.wait_for_timeout(300)
            print('home', g.evaluate("[document.querySelectorAll('#home .list.wide li').length, [...document.querySelectorAll('#home .list li small')].map(s => s.textContent).filter(s => s.includes('준비')).length, document.querySelector('#home .note')?.textContent.slice(0, 60)]"))
            g.evaluate("location.hash = 'rope'"); g.wait_for_timeout(400)
            print('rope', g.evaluate("[document.querySelector('#rope h2').textContent, document.querySelectorAll('#rope video').length, document.querySelectorAll('#rope .stills img').length, document.querySelector('#where').textContent, document.querySelector('#bp').getAttribute('href'), document.querySelector('#bn').getAttribute('href'), document.querySelectorAll('#rope .katex').length]"))
            g.evaluate("location.hash = 'pos'"); g.wait_for_timeout(400)
            g.evaluate("document.querySelector('#pos .script').open = true"); g.click('#pos .script button:nth-of-type(3)'); g.wait_for_timeout(3500)
            print('pos play', g.evaluate("(() => { const v = document.querySelector('#pos video'); return [Math.round(v.currentTime * 10) / 10, v.paused, v.getAttribute('src'), document.querySelector('#where').textContent] })()"))
            g.evaluate("location.hash = 'variant'"); g.wait_for_timeout(400); g.click('#variant .jmp'); g.wait_for_timeout(2500)
            print('variant jump', g.evaluate("(() => { const v = document.querySelector('#variant video'); return [Math.round(v.currentTime * 10) / 10, v.paused] })()"))
        g.close()
    b.close()
# one sheet of the new lesson and two changed lessons: phone (top 2600 px) and desktop (top 1500 px)
I = [Image.open(f).convert('RGB') for f in shots]; I = [I[0].crop((0, 0, 390, 1700)), I[0].crop((0, I[0].height - 1700, 390, I[0].height)), I[1].crop((0, 0, 1366, 1750))]
I = [i.resize((i.width // 2, i.height // 2)) if i.width > 500 else i for i in I]
W = Image.new('RGB', (sum(i.width + 8 for i in I), max(i.height for i in I)), '#888'); x = 0
for i in I: W.paste(i, (x, 0)); x += i.width + 8
W.save('still6/pg_sheet.jpg', quality=80); print('sheet', W.size, 'fails', fails)
