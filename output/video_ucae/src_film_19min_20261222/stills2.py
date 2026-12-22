import sys,json,re
from playwright.sync_api import sync_playwright
TL=json.loads(open('timeline2.js',encoding='utf8').read()[10:-1])
want=sys.argv[1:]            # scene:cue.frac
with sync_playwright() as p:
    b=p.chromium.launch(); g=b.new_page(viewport={'width':1280,'height':720})
    g.on('pageerror',lambda e:print('ERR',e)); g.on('console',lambda m:print('LOG',m.text) if m.type=='error' else None)
    g.goto('file:///'+__import__('os').getcwd().replace('\\','/')+'/film2.html'); g.evaluate('ready')
    for w in want:
        s,c=w.split(':'); sc=next(x for x in TL if x['id']==s); k=int(float(c)); q=sc['cues'][k]; t=q['t']+(float(c)-k)*(q['e']-q['t'])
        g.evaluate(f'seek({t})'); g.screenshot(path=f'still/{s}_{c}.png')
    b.close()
