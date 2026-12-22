# Adds the three flow diagrams and the mobile layout fixes to site/index.html (run once)
import re, sys, pathlib
P = pathlib.Path(__file__).parent / "site" / "index.html"
h = P.read_text(encoding="utf8")
def rep(a, b):
    global h
    assert h.count(a) == 1, (h.count(a), a[:70]); h = h.replace(a, b)

def T(x, y, s, anchor="middle", size=14, w=400, op=1):
    out = ""
    for i, seg in enumerate(re.split(r"_\{(.+?)\}", s)):
        if i % 2: out += f'<tspan dy="4" font-size="{size-3}">{seg}</tspan><tspan dy="-4" font-size="{size}">&#8203;</tspan>'
        else: out += seg
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{w}" opacity="{op}">{out}</text>'
MW, SX, SW, BH, ST = 204, 236, 118, 54, 92
def box(x, y, w, a, b="", fill=False, dash=False):
    f = 'fill="#0b4f8a" stroke="#0b4f8a"' if fill else 'fill="none" stroke="currentColor"'
    s = f'<rect x="{x+1}" y="{y}" width="{w-2}" height="{BH}" rx="5" {f} stroke-width="1.3"{" stroke-dasharray=&quot;4 3&quot;".replace("&quot;", chr(34)) if dash else ""}/>'
    t = T(x+w/2, y+(23 if b else 32), a, w=600) + (T(x+w/2, y+42, b, size=12.5) if b else "")
    return s + (f'<g fill="#fff">{t}</g>' if fill else t)
def flow(id_, main, side, extra="", H=None, W=360):
    m = f'url(#{id_})'; o = f'<defs><marker id="{id_}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L8 4L0 8Z" fill="currentColor"/></marker></defs>'
    line = lambda d: f'<path d="{d}" fill="none" stroke="currentColor" stroke-width="1.3" marker-end="{m}"/>'
    for i, (a, b, lab, fill) in enumerate(main):
        y = 4 + i*ST; o += box(0, y, MW, a, b, fill)
        if i < len(main)-1: o += line(f"M{MW/2} {y+BH}V{y+ST-2}") + T(MW/2+10, y+BH+24, lab, "start", 12.5)
    for r, a, b, fill, arrow in side:
        y = 4 + r*ST; o += box(SX, y, SW, a, b, fill, not fill)
        if arrow: o += line(f"M{SX} {y+BH/2}H{MW+1}")
    H = H or 4 + (len(main)-1)*ST + BH + 4
    return o + extra(line), W, H
def fig(id_, main, side, title, cap, aria, extra=lambda l: "", W=360):
    o, W, H = flow(id_, main, side, extra, None, W)
    return f'<figure><h3>{title}</h3><svg viewBox="0 0 {W} {H}" role="img" aria-label="{aria}" fill="currentColor">{o}</svg><figcaption>{cap}</figcaption></figure>'

enc = fig("ae", [("값 Y, mask B", "5,002 × 6", "asinh(y / s_{k}), 특징 19개", 0), ("값 토큰 MLP_{v}", "5,002 × 6 × 128", "합", 0), ("채널 self-attention", "5,002 × 7 × 128", "있는 채널만", 0), ("Pooling, W_{o}", "5,002 × 128", "합", 0), ("node token H", "5,002 × 128", "", 1)],
  [(1, "식별 벡터 e_{k}", "6 × 128", 0, 1), (2, "빈 token", "1 × 128", 0, 1), (3, "위치 MLP_{p}", "x̂, L → 128", 0, 1)],
  "인코더", "node마다 따로 계산해 채널 6개를 토큰 하나로 줄입니다.", "인코더 흐름: 값이 값 토큰, 채널 self-attention, pooling을 거쳐 node token H가 된다")
dec = fig("ad", [("query", "x̂ 특징 51 + e_{k} 128", "Q × 179", 0), ("Query MLP_{q}", "Q × 128", "", 0), ("Cross-attention 2개", "Q × 128", "", 0), ("값 MLP_{o}", "v̂ : Q × 1", "v̂", 0), ("ŷ = ŝ_{k} · sinh(v̂)", "단위가 있는 값", "", 0)],
  [(2, "H", "5,002 × 128", 1, 1), (3, "크기 head", "ŝ_{k} : 6 × 1", 0, 0)],
  "디코더", "값은 node token을 읽어 얻고, 크기는 <i>H</i>의 평균과 <i>e<sub>k</sub></i>에서 따로 얻습니다.", "디코더 흐름: query가 H를 읽어 v̂를 내고 크기 head의 ŝ와 곱해 값이 된다",
  lambda l: l(f"M{SX+SW/2} {4+2*ST+BH}V{4+3*ST-2}") + T(SX+SW/2+8, 4+2*ST+BH+24, "평균", "start", 12.5) + l(f"M{SX+SW/2} {4+3*ST+BH}V{4+4*ST+BH/2}H{MW+1}") + T(SX+SW/2+8, 4+3*ST+BH+24, "ŝ_{k}", "start", 12.5))
tr = fig("at", [("표본 16개", "7개 데이터셋에서 균등하게", "", 0), ("node 뽑기", "입력 ≤ 2,048, query 512", "s_{k}, v 계산", 0), ("인코더", "모든 채널을 넣음", "H", 1), ("디코더", "넣은 값을 다시 물음", "v̂, ŝ", 1), ("loss", "v̂와 v, log ŝ와 log s", "gradient", 0), ("AdamW 갱신", "warm-up 500, cosine", "", 0)],
  [(2, "이름, 새 tag", "10 %는 ⟨unk⟩", 0, 1), (3, "이름, 같은 tag", "이름은 그대로", 0, 1), (4, "정답 v, s", "입력에서 계산", 0, 1)],
  "학습 흐름", "따로 만든 정답은 없습니다. 넣은 값이 곧 정답입니다.", "학습 흐름: 표본과 node를 뽑아 인코더와 디코더를 지나 loss로 갱신하고 100,000번 반복한다",
  lambda l: l(f"M{MW} {4+5*ST+BH/2}H372V{4+BH/2}H{MW+1}") + T(362, 4+BH/2-8, "100,000번 반복", "end", 12.5), 380)

rep('<div class="two"><div><h3>인코더 354,184개</h3>', f'<div class="two flows">{enc}{dec}</div>\n<h3 style="font-size:23px;margin:40px 0 6px">파라미터가 있는 곳</h3><p>막대 길이가 파라미터 수입니다.</p>\n<div class="two"><div><h3>인코더 354,184개</h3>')
rep('<p>막대는 파라미터 수입니다. 크기는 브래킷 표본 기준이고', '<p>크기는 브래킷 표본 기준이고')
rep('<div class="two"><div><h3>학습 한 step</h3>', f'<div class="flows" style="margin-bottom:34px">{tr}</div>\n<div class="two"><div><h3>학습 한 step의 알고리즘</h3>')
# layout
rep('</style>', '''figure{margin:0}figure svg{display:block;width:100%;max-width:400px;height:auto;font-family:"IBM Plex Sans KR","Apple SD Gothic Neo","Malgun Gothic",sans-serif}figure h3{margin-bottom:10px}figcaption{font-size:14px;color:var(--soft);margin-top:10px;max-width:400px}
.hero>.g{grid-template-areas:"t" "v" "p"}.ttl{grid-area:t}.view{grid-area:v}.pick{grid-area:p;margin:0}
#presets{display:grid;grid-template-columns:repeat(4,auto)}#presets button{padding-inline:4px;white-space:nowrap}
@media(max-width:819px){canvas{height:min(68vw,400px)}.hero{padding-top:20px}.hero>.g{gap:12px}h1{font-size:clamp(27px,7.4vw,40px)}.step{gap:22px}#views button{padding-inline:9px}#views{gap:6px}#leg{margin-bottom:6px}}
@media(min-width:820px){.hero>.g{grid-template-areas:"t v" "p v";grid-template-rows:auto 1fr;align-items:start}h1{font-size:clamp(32px,3.3vw,42px)}#presets{justify-content:start}#presets button{padding-inline:13px}}
@media(max-width:374px){#presets button{font-size:14px}}
</style>''')
rep('<div class="g">\n<div>\n<h1>', '<div class="g">\n<div class="ttl">\n<h1>')
rep('<p style="margin-top:14px">UCAE', '<p style="margin:12px 0 0">UCAE')
rep('모두 바뀝니다.</p>\n<div class="pick">', '모두 바뀝니다.</p></div>\n<div class="pick">')
rep('<button id="pre-any" data-n="any">아무 node</button></div></div>\n</div>', '<button id="pre-any" data-n="any">무작위</button></div></div>')
rep('.view{order:2}', '')
rep('.deck img{display:block;width:100%;', '.deck img{display:block;width:100%;height:auto;')
rep('dialog button{', 'dialog span{flex:1;font-size:14px;line-height:1.35;overflow:hidden;max-height:2.7em}dialog form{gap:12px}dialog button{flex:none;')
rep('흴수록 큰 가중치', '밝을수록 큰 가중치')
rep('평가했습니다.</p>', '평가했습니다. * ex9는 held-out이 아닌 숫자입니다(아래 참고).</p>')
rep('<b>가장 큰 메쉬가 가장 어렵습니다.</b>', '<b>메쉬가 커지면 응답 채널의 오차가 커집니다.</b>')
P.write_text(h, encoding="utf8", newline="\n")
