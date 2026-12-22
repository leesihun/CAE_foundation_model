# Builds site/index.html (seven lessons, each with its part of the film, plus example, symbols, whole film, slides) from page.src.html.
# <!--P id|title|question--> starts a lesson and <!--L id|title|question--> a section of its text; <!--FIG:name--> is a figure drawn here; {{...}} is filled from the film in
# ../video_ucae (site/ucae.mp4, site/poster.jpg, site/clips/ from src/lessons.py, src/timeline2.js) and from the page itself.
import math, pathlib, re

HERE = pathlib.Path(__file__).parent
MW, SX, SW, BH, ST = 204, 236, 118, 54, 92          # main box width, side box x and width, box height, row step


def T(x, y, s, anchor="middle", size=14, w=400):
    out = ""
    for i, seg in enumerate(re.split(r"_\{(.+?)\}", s)):
        out += (f'<tspan dy="4" font-size="{size - 3}">{seg}</tspan><tspan dy="-4" font-size="{size}">&#8203;</tspan>' if i % 2 else seg)
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{w}">{out}</text>'


def box(x, y, w, a, b="", fill=False, dash=False):
    f = 'fill="#0b4f8a" stroke="#0b4f8a"' if fill else 'fill="none" stroke="currentColor"'
    d = ' stroke-dasharray="4 3"' if dash else ""
    s = f'<rect x="{x + 1}" y="{y}" width="{w - 2}" height="{BH}" rx="5" {f} stroke-width="1.3"{d}/>'
    t = T(x + w / 2, y + (23 if b else 32), a, w=600) + (T(x + w / 2, y + 42, b, size=12.5) if b else "")
    return s + (f'<g fill="#fff">{t}</g>' if fill else t)


def flow(id_, main, side, aria, extra=lambda line: "", W=360):
    """main: (title, sub, label on the arrow below, filled); side: (row, title, sub, filled, arrow into the main box)"""
    o = (f'<defs><marker id="{id_}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto">'
         f'<path d="M0 0L8 4L0 8Z" fill="currentColor"/></marker></defs>')
    line = lambda d: f'<path d="{d}" fill="none" stroke="currentColor" stroke-width="1.3" marker-end="url(#{id_})"/>'
    for i, (a, b, lab, fill) in enumerate(main):
        y = 4 + i * ST
        o += box(0, y, MW, a, b, fill)
        if i < len(main) - 1:
            o += line(f"M{MW / 2} {y + BH}V{y + ST - 2}") + T(MW / 2 + 10, y + BH + 24, lab, "start", 12.5)
    for r, a, b, fill, arrow in side:
        y = 4 + r * ST
        o += box(SX, y, SW, a, b, fill, not fill)
        if arrow:
            o += line(f"M{SX} {y + BH / 2}H{MW + 1}")
    H = 4 + (len(main) - 1) * ST + BH + 4
    return f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{aria}" fill="currentColor">{o}{extra(line)}</svg>'


def asinh_plot():
    W, H, x0, x1, y0, y1 = 340, 196, 8, 332, 8, 188
    X = lambda x: x0 + (x + 10) / 20 * (x1 - x0)
    Y = lambda v: y1 - (v + 3.6) / 7.2 * (y1 - y0)
    pts = " ".join(f"{X(i / 4):.1f},{Y(math.asinh(i / 4)):.1f}" for i in range(-40, 41))
    dash = 'stroke="currentColor" stroke-width="1.3" stroke-dasharray="4 3" opacity=".7"'
    o = (f'<line x1="{x0}" x2="{x1}" y1="{Y(0)}" y2="{Y(0)}" stroke="currentColor" opacity=".35"/>'
         f'<line x1="{X(0)}" x2="{X(0)}" y1="{y0}" y2="{y1}" stroke="currentColor" opacity=".35"/>'
         f'<line x1="{X(-3.4)}" y1="{Y(-3.4)}" x2="{X(3.4)}" y2="{Y(3.4)}" {dash}/>'
         f'<polyline points="{pts}" fill="none" style="stroke:var(--blue)" stroke-width="2.4"/>'
         f'<circle cx="{X(8.3):.1f}" cy="{Y(math.asinh(8.3)):.1f}" r="5" style="fill:var(--red);stroke:var(--bg)" stroke-width="2"/>')
    o += T(X(8.3) + 4, Y(math.asinh(8.3)) + 24, "8.3 → 2.8", "end", 12.5, 600)
    # legend in the empty upper-left quarter
    o += (f'<line x1="14" x2="40" y1="22" y2="22" style="stroke:var(--blue)" stroke-width="2.4"/>' + T(46, 26, "v = asinh(y / s_{k})", "start", 12.5)
          + f'<line x1="14" x2="40" y1="44" y2="44" {dash}/>' + T(46, 48, "누르지 않은 값 y / s_{k}", "start", 12.5))
    for x in (-10, -5, 5, 10):
        o += T(X(x) + (8 if x == -10 else -8 if x == 10 else 0), Y(0) + 16, str(x).replace("-", "−"), "middle", 12)
    for v in (-3, 3):
        o += T(X(0) - 7, Y(v) + 4, str(v).replace("-", "−"), "end", 12)
    o += T(x1, Y(0) - 8, "y / s_{k}", "end", 12.5) + T(X(0) + 8, y0 + 10, "v", "start", 12.5)
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="asinh 곡선: 0 근처에서는 직선과 같고 큰 값은 눌린다. 8.3은 2.8이 된다" '
            f'fill="currentColor">{o}</svg>')


def attn_plot():
    """The small made-up example of the lesson on attention: three tokens and a query as arrows, the plain mean and the result."""
    W, H, S, X0, Y0 = 340, 232, 74, 150, 166
    X, Y = (lambda x: X0 + S * x), (lambda y: Y0 - S * y)
    z, q = [(-1.4, 1.5), (.5, 1.8), (1.6, 1.0)], (1.5, .5)
    e = [math.exp(q[0] * a + q[1] * b) for a, b in z]
    w = [v / sum(e) for v in e]
    res = [sum(w[i] * z[i][c] for i in range(3)) for c in (0, 1)]
    mean = [sum(p[c] for p in z) / 3 for c in (0, 1)]
    # the page text states these numbers
    assert [round(100 * v) for v in w] == [1, 22, 77] and [round(v, 1) for v in res] == [1.3, 1.2] and [round(v, 1) for v in mean] == [.2, 1.4], (w, res, mean)
    mk = lambda i, c: (f'<marker id="{i}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" markerHeight="5" orient="auto">'
                       f'<path d="M0 0L8 4L0 8Z" {c}/></marker>')
    o = "<defs>" + mk("aq1", 'fill="currentColor"') + mk("aq2", 'style="fill:var(--red)"') + "</defs>"
    ax = 'stroke="currentColor" opacity=".35"'
    o += f'<line x1="{X(-1.95):.1f}" x2="{X(2.45):.1f}" y1="{Y0}" y2="{Y0}" {ax}/><line x1="{X0}" x2="{X0}" y1="{Y(-.12):.1f}" y2="{Y(2.12):.1f}" {ax}/>'
    for v in (-1, 1, 2):
        o += f'<line x1="{X(v)}" x2="{X(v)}" y1="{Y0 - 3}" y2="{Y0 + 3}" {ax}/>' + T(X(v), Y0 + 18, str(v).replace("-", "−"), "middle", 14)
    for v in (1, 2):
        o += f'<line x1="{X0 - 3}" x2="{X0 + 3}" y1="{Y(v)}" y2="{Y(v)}" {ax}/>' + T(X0 - 8, Y(v) + 5, str(v), "end", 14)
    o += ('<polygon points="' + " ".join(f"{X(a):.1f},{Y(b):.1f}" for a, b in z) + '" fill="none" stroke="currentColor" stroke-width="1.2" stroke-dasharray="4 3" opacity=".5"/>')
    for a, b in z:
        o += f'<line x1="{X0}" y1="{Y0}" x2="{X(a):.1f}" y2="{Y(b):.1f}" stroke="currentColor" stroke-width="2" marker-end="url(#aq1)"/>'
    o += f'<line x1="{X0}" y1="{Y0}" x2="{X(q[0]):.1f}" y2="{Y(q[1]):.1f}" style="stroke:var(--red)" stroke-width="2.4" marker-end="url(#aq2)"/>'
    o += (T(X(z[0][0]) - 7, Y(z[0][1]) - 3, "z_{1}", "end", 15, 600) + T(X(z[1][0]) + 2, Y(z[1][1]) - 9, "z_{2}", "middle", 15, 600)
          + T(X(z[2][0]) + 8, Y(z[2][1]) + 3, "z_{3}", "start", 15, 600) + T(X(q[0]) + 8, Y(q[1]) + 10, "q", "start", 15, 600))
    hollow = lambda x, y: f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" style="fill:var(--bg)" stroke="currentColor" stroke-width="2"/>'
    full = lambda x, y: f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" style="fill:var(--blue);stroke:var(--bg)" stroke-width="2"/>'
    o += hollow(X(mean[0]), Y(mean[1])) + full(X(res[0]), Y(res[1]))
    # legend under the plot: the two dots lie too close to the arrows and the triangle for labels of their own
    o += hollow(14, Y0 + 39) + T(28, Y0 + 44, "그냥 평균 (0.2, 1.4)", "start", 14) + full(14, Y0 + 59) + T(28, Y0 + 64, "attention의 결과 (1.3, 1.2)", "start", 14)
    return (f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="토큰 세 개와 query를 화살표로 그린 평면. 그냥 평균 (0.2, 1.4)는 세 화살표 끝의 한가운데에, '
            f'attention의 결과 (1.3, 1.2)는 z3의 끝 가까이에 놓인다" fill="currentColor">{o}</svg>')


FIGS = {
    "overview": flow("ao", [
        ("해석 결과 하나", "좌표, 값, mask, 이름과 상태", "node N개, 채널 K개", 0),
        ("인코더", "node마다 따로 계산", "", 0),
        ("node token H", "N개, 각각 숫자 d개", "", 1),
        ("디코더", "query마다 값 하나", "", 0),
        ("복원값 ŷ", "y와 같아지도록 학습", "", 0)],
        [(3, "query", "위치와 채널", 0, 1), (4, "넣은 값 y", "정답으로 씀", 0, 1)],
        "전체 흐름: 해석 결과가 인코더를 지나 node token H가 되고, 디코더가 query를 받아 값을 복원한다"),
    "encoder": flow("ae", [
        ("값 Y, mask B", "N × K", "크기를 떼고 누름, MLP_{v}", 0),
        ("값 토큰 z_{ik}", "N × K × d", "한 node의 토큰을 나란히", 0),
        ("채널 self-attention", "N × (K+1) × d", "query 2개로 모음", 0),
        ("모은 벡터 a_{i}", "N × d", "", 0),
        ("node token H", "N × d", "", 1)],
        [(1, "식별 벡터 e_{k}", "K × d", 0, 1), (2, "빈 토큰 e_{∅}", "1 × d", 0, 1), (4, "위치 MLP_{p}", "x̂, L → d", 0, 1)],
        "인코더 흐름: 값이 값 토큰, 채널 self-attention, pooling을 거치고 위치가 더해져 node token H가 된다"),
    "decoder": flow("ad", [
        ("query", "위치 x̂, 채널 e_{k}", "", 0),
        ("Query MLP_{q}", "Q × d", "", 0),
        ("Cross-attention 2개", "Q × d", "", 0),
        ("값 MLP_{o}", "v̂ : query마다 1개", "v̂", 0),
        ("ŷ = ŝ_{k} · sinh(v̂)", "단위가 있는 값", "", 0)],
        [(2, "H", "N × d", 1, 1), (3, "크기 head", "채널마다 ŝ_{k}", 0, 0)],
        "디코더 흐름: query가 node token H를 읽어 눌린 값을 내고, 크기 head가 낸 채널 크기와 합쳐 값이 된다",
        lambda l: (l(f"M{SX + SW / 2} {4 + 2 * ST + BH}V{4 + 3 * ST - 2}") + T(SX + SW / 2 + 8, 4 + 2 * ST + BH + 24, "평균, e_{k}", "start", 12.5)
                   + l(f"M{SX + SW / 2} {4 + 3 * ST + BH}V{4 + 4 * ST + BH / 2}H{MW + 1}") + T(SX + SW / 2 + 8, 4 + 3 * ST + BH + 24, "ŝ_{k}", "start", 12.5))),
    "train": flow("at", [
        ("표본 16개", "데이터셋을 같은 확률로", "", 0),
        ("node 뽑기", "입력 ≤ 2,048, query 512", "s_{k}, v 계산", 0),
        ("인코더", "모든 채널을 넣음", "H", 1),
        ("디코더", "넣은 값을 다시 물음", "v̂, ŝ", 1),
        ("loss", "v̂와 v, log ŝ와 log s", "gradient", 0),
        ("AdamW 갱신", "warm-up 500, cosine", "", 0)],
        [(2, "이름, 새 tag", "10 %는 ⟨unk⟩", 0, 1), (3, "이름, 같은 tag", "이름은 그대로", 0, 1), (4, "정답 v, s", "입력에서 계산", 0, 1)],
        "학습 흐름: 표본과 node를 뽑아 인코더와 디코더를 지나 loss로 갱신하고 100,000번 반복한다",
        lambda l: l(f"M{MW} {4 + 5 * ST + BH / 2}H372V{4 + BH / 2}H{MW + 1}") + T(362, 4 + BH / 2 - 8, "100,000번 반복", "end", 12.5), 380),
    "asinh": asinh_plot(),
    "attn": attn_plot(),
}

src = (HERE / "page.src.html").read_text(encoding="utf8")
# values of the bracket example, written by export_nodes.py
import json
M = json.load(open(HERE / "site" / "meta.json", encoding="utf8"))
js = lambda v, nd: "[" + ",".join(f"{x:.{nd}g}" for x in v) + "]"
VAL = {"s": js(M["s"], 9), "shat": js(M["shat"], 9), "rel": js([M["rel"][n] for n in M["names"]], 3), "rel_in": js([M["rel_in"][n] for n in M["names"]], 3),
       "c": js(M["c"], 8), "qn": str(M["query_node"] - 1), "qnode": str(M["query_node"]), "top10": str(round(100 * M["top10"])), "top100": str(round(100 * M["top100"]))}
for k, v in VAL.items():
    assert "@@" + k + "@@" in src, k
    src = src.replace("@@" + k + "@@", v)
assert "@@" not in src
# the film and its clips
import html, importlib.util, shutil
VID = HERE.parent / "video_ucae"
spec = importlib.util.spec_from_file_location("lessons", VID / "src/lessons.py")
CUT = importlib.util.module_from_spec(spec)
spec.loader.exec_module(CUT)
(HERE / "site/clips").mkdir(exist_ok=True)
for f in ["ucae.mp4", "poster.jpg"] + [f"clips/{k}{e}" for k in CUT.L for e in (".mp4", ".jpg", "_t.jpg")]:
    a, b = VID / "site" / f, HERE / "site" / f
    if not b.exists() or (a.stat().st_size, int(a.stat().st_mtime)) != (b.stat().st_size, int(b.stat().st_mtime)):
        shutil.copy2(a, b)
for f in (HERE / "site/clips").iterdir():                                     # clips of an earlier cut
    if f.name.rsplit(".", 1)[0].removesuffix("_t") not in CUT.L:
        f.unlink()
mmss = lambda t: f"{int(t) // 60}:{int(t) % 60:02d}"
line = lambda s: re.sub(r"([a-z])_([a-z]+)", r"<i>\1</i><sub>\2</sub>", html.escape(s))
SC = {k: [CUT.T[x] for x in v[0].split()] for k, v in CUT.L.items()}          # lesson: its scenes
SUBSC = {k: [CUT.T[x] for x in v.split()] for k, v in CUT.SUB.items()}       # section of a lesson: its scenes
PART = {s: k for k, v in CUT.L.items() for s in CUT.SUB if set(CUT.SUB[s].split()) <= set(v[0].split())}


def screen(f, poster, label, text, chaps="", fin=""):
    mb = (HERE / "site" / f).stat().st_size / 1e6
    return (f'<div class="screen"><div class="film"><video controls playsinline preload="none" src="{f}" data-poster="{poster}" data-mb="{mb:.1f}" '
            f'aria-label="{label}"></video><p class="msg" role="status"></p>{fin}{chaps}</div>\n'
            f'<details class="script"><summary>대본 보기</summary><div class="text" tabindex="-1">{text}</div></details></div>')


# lessons: <!--P id|title|question--> opens a lesson (one clip), <!--L id|title|question--> a section of its text.
# Seven lessons since 2026-12-23; the sections are the 18 short lessons of before, and their ids still work as addresses (#rope).
i, j = src.index("<!--P "), src.index("<!--END-->")
chunks = re.split(r"<!--P (\w+)\|(.+?)\|(.+?)-->\n", src[i:j])[1:]
PARTS = []                                                                   # id, title, question, [section: id, title, question, body]
for q in range(0, len(chunks), 4):
    sub = re.split(r"<!--L (\w+)\|(.+?)\|(.+?)-->\n", chunks[q + 3])
    assert not sub[0].strip(), sub[0][:80]
    PARTS.append((*chunks[q:q + 3], [sub[w:w + 4] for w in range(1, len(sub), 4)]))
assert [p[0] for p in PARTS] == list(CUT.L), [p[0] for p in PARTS]
assert [(x[0], p[0]) for p in PARTS for x in p[3]] == [(k, PART[k]) for k in CUT.SUB]
NO = {p[0]: q + 1 for q, p in enumerate(PARTS)}
TITLE = {x[0]: x[1] for p in PARTS for x in p[3]}
cue = lambda t, x: f'<button data-t="{t:.2f}"><small>{mmss(t)}</small><span>{line(x)}</span></button>'


def say(k, a, heads=True):
    """The narration of lesson k as buttons that move its film to that sentence; a = where the film on screen starts."""
    out = []
    for sid in [x for x in CUT.SUB if PART[x] == k]:
        out += [f"<h3>{TITLE[sid]}</h3>"] * heads + [cue(c["t"] - a, " ".join(x[0] for x in c["caps"])) for sc in SUBSC[sid] for c in sc["cues"]]
    return "\n".join(out)


body, home, note, seen = [], [], [], set()
R = {"NL": str(len(PARTS))} | {"L:" + x[0]: f'<a href="#{x[0]}">{NO[p[0]]}강 ‘{x[1]}’</a>' for p in PARTS for x in p[3]}
for q, (pid, title, ask, subs) in enumerate(PARTS):
    a, e, last = SC[pid][0]["s"], SC[pid][-1]["e"], q + 1 == len(PARTS)
    nx, nt = ("example", "예시: 브래킷 해석 하나") if last else (PARTS[q + 1][0], f"{q + 2}강 {PARTS[q + 1][1]}")
    film = screen(f"clips/{pid}.mp4", f"clips/{pid}.jpg", f"{q + 1}강 영상: {title}", say(pid, a),
                  fin=f'<p class="fin" hidden>영상이 끝났습니다. 이어서 아래 글을 읽으세요. {"다음" if last else "다음 강의"}: <a href="#{nx}">{"브래킷 예시" if last else nt}</a></p>')
    toc, text = "", ""
    for w, (sid, st, sq, sb) in enumerate(subs):
        t0 = SUBSC[sid][0]["s"] - a
        for n, c in enumerate(c for sc in SUBSC[sid] for c in sc["cues"]):
            R[f"Q:{sid}:{n}"] = f'<button class="jmp" data-t="{c["t"] - a:.2f}">영상에서 보기 {mmss(c["t"] - a)}</button>'
        toc += f'<li><a href="#{sid}">{st}</a><span>{sq}</span><button class="jmp" data-t="{t0:.2f}" aria-label="영상에서 {st} 부분 보기">영상 {mmss(t0)}</button></li>'
        assert "<h3 " not in sb and "<h4 class" not in sb
        text += (f'<div class="subh" id="{sid}"><p class="no">{q + 1}강 · {w + 1} / {len(subs)}</p><h3 class="subt">{st}</h3><p class="goal">{sq}</p></div>\n'
                 + sb.strip().replace("<h3>", '<h4 class="h3">').replace("</h3>", "</h4>") + "\n")
        # table of symbols: every <dl class="sym"> of the section, a symbol only where it comes first
        new = [(d, t) for dl in re.findall(r'<dl class="sym">(.*?)</dl>', sb, re.S) for d, t in re.findall(r"<dt>(.*?)</dt>\s*<dd>(.*?)</dd>", dl, re.S)
               if d not in seen and not seen.add(d)]
        if new:
            note.append(f'<h3><a href="#{sid}">{q + 1}강 {st}</a></h3>\n<dl class="sym">' + "\n".join(f"<dt>{d}</dt><dd>{t}</dd>" for d, t in new) + "</dl>")
    nav = (f'<a href="#{PARTS[q - 1][0]}"><small>이전</small>{q}강 {PARTS[q - 1][1]}</a>' if q else "") + f'<a href="#{nx}"{"" if q else " class=one"}><small>다음</small>{nt}</a>'
    body.append(f'<section class="view lesson" id="{pid}"><p class="no">{q + 1}강</p><h2 tabindex="-1">{title}</h2><p class="goal">{ask}</p>\n'
                f'{film}\n<ol class="toc" aria-label="이 강의의 차례">{toc}</ol>\n{text}<nav class="pn" aria-label="이전 강의와 다음 강의">{nav}</nav></section>')
    home.append(f'<li><a href="#{pid}"><img src="clips/{pid}_t.jpg" width="400" height="225" loading="lazy" alt=""><span><b>{q + 1}강 {title}</b><span>{ask}</span>'
                f'<small>영상 {mmss(e - a)} · {" · ".join(x[1] for x in subs)}</small></span></a></li>')
src = src[:i] + "\n\n".join(body) + "\n\n" + src[j + len("<!--END-->"):]
end = int(CUT.T["end"]["e"])
R |= {"HOME": '<ul class="list wide">\n' + "\n".join(home) + "</ul>", "NOTATION": "\n".join(note), "LEN": f"{end // 60}분 {end % 60}초",
      "P10": (HERE / "site/nodes.csv").read_text(encoding="utf8").split("\n")[10].strip(),
      "WHOLE": screen("ucae.mp4", "poster.jpg", "전체 영상", "\n".join(f"<h3>{NO[k]}강 {t}</h3>\n" + say(k, 0, False) for k, t, _, _ in PARTS),
                      '<nav class="chaps" aria-label="영상의 장">' + "".join(f'<button data-t="{SC[k][0]["s"]}">{NO[k]}강 {t}<small>{mmss(SC[k][0]["s"])}</small></button>' for k, t, _, _ in PARTS) + "</nav>"),
      "NCLIP": str(len(CUT.L))}
for _ in range(2):      # {{NOTATION}} itself holds {{L:...}}
    src = re.sub(r"\{\{([\w:]+)\}\}", lambda m: R[m.group(1)], src)
assert "{{" not in re.sub(r"\\[\[(].*?\\[\])]", "", src, flags=re.S)
n = len(re.search(r'claude:search" content="(.*?)"', src).group(1))
assert n < 600, n

used = set()
def put(m):
    used.add(m.group(1))
    return FIGS[m.group(1)]
out = re.sub(r"<!--FIG:(\w+)-->", put, src)
assert used == set(FIGS), set(FIGS) - used
(HERE / "site" / "index.html").write_text(out, encoding="utf8", newline="\n")
print("index.html", len(out.encode("utf8")), "bytes;", M["checkpoint"], VAL)
