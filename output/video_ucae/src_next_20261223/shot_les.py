import srv, http.server, threading, sys
from playwright.sync_api import sync_playwright
from PIL import Image
srv.R = r'C:\Users\Lee\Desktop\Huni\Foundation_model\output\artifact_ucae\site'
threading.Thread(target=http.server.ThreadingHTTPServer(('127.0.0.1', 8796), srv.H).serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(channel='msedge')
    for v in sys.argv[1:]:
        g = b.new_page(viewport={'width': 390, 'height': 800})
        g.goto('http://127.0.0.1:8796/index.html#' + v); g.wait_for_timeout(3000)
        h = g.evaluate('document.documentElement.scrollHeight'); print(v, 'h', h, g.evaluate('location.hash')); g.set_viewport_size({'width': 390, 'height': h}); g.wait_for_timeout(1500)
        g.screenshot(path=f'still6/les_{v}.png'); g.close()
        im = Image.open(f'still6/les_{v}.png').convert('RGB'); H = 1750; n = -(-im.height // H); W = Image.new('RGB', (n * 394, H), '#888')
        for i in range(n): W.paste(im.crop((0, i * H, 390, min(im.height, (i + 1) * H))), (i * 394, 0))
        W.save(f'still6/les_{v}.jpg', quality=80); print(v, im.size, W.size)
    b.close()
