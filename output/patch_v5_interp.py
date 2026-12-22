"""UCAE_encoder_KO_v5.pptx, pass of 2026-12-23: (1) numbers and pictures of recon_h5_v3 (ex9 without copies) instead of recon_h5_v2,
(2) five new slides on the interpolating decoder. Reads the 34-slide deck and never writes it: the result goes to the -o file.

  python patch_v5_interp.py <add_slide.py of the pptx skill> <34-slide deck> <output deck>

New slide order (39): 1-21 as before | 22 one hidden node followed | 23 training and use | 24-29 as 22-27 | 30 seven datasets, hidden nodes |
31 the bracket | 32-36 as 28-32 | 37 hidden nodes against Ariadne | 38 fairness table | 39 next steps.
Numbers: paper/encoder_method/{results.json, interp_results.tex, olbc_interp_results.tex}, interp_head/r_local, runs/recon_h5_v3/log.txt.
"""
import copy, os, re, json, statistics as st, subprocess, sys
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.text import MSO_ANCHOR
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER, EXP = os.path.join(HERE, "..", "paper", "encoder_method"), os.path.join(HERE, "..", "experiments", "ucae_v1")
FIG = os.path.join(EXP, "figs")
ADD, SRC, OUT = sys.argv[1:4]
assert os.path.abspath(SRC) != os.path.abspath(OUT)
assert len(Presentation(SRC).slides) == 34, "already patched?"

# ---------------------------------------------------------------- numbers
R = json.load(open(os.path.join(PAPER, "results.json"), encoding="utf8"))
OK = {s: {c: v for c, v in d.items() if v["rel_l2"] is not None and v["rel_l2_oracle_scale"] is not None} for s, d in R["R"].items()}
ALL = {(s, c): v for s, d in OK.items() for c, v in d.items()}
assert len(ALL) == R["n_channels"] == 57
given, dec = [v["rel_l2_oracle_scale"] for v in ALL.values()], [v["rel_l2"] for v in ALL.values()]
macro = lambda f: dict(re.findall(r"\\def\\(\w+)\{([^{}\n]*)\}", open(os.path.join(PAPER, f), encoding="utf8").read()))
O = macro("olbc_interp_results.tex")
_a = json.load(open(os.path.join(EXP, "research_20261222", "asinh_olbc_test_seed1.json")))                                    # model-free references on the same halves
REF = [tuple(f"{sum(_a[s][k]['l1']) / 5:.2f}" for k in ("raw_tri", "nearest")) for s in ("olbc_lin", "olbc_rub")]; print("linear / nearest", REF)
sys.path.insert(0, os.path.join(EXP, "interp_head"))
import rules_table as rt
D = rt.load()
M = {k: rt.means(D, f, body) for k, f, body in (("direct", "direct", False), ("deg2", "deg2_k24", False), ("deg2r", "snap_deg2_k24", True), ("new", "snap_mix", True), ("node", "snap_node", False))}
NF = {k: rt.means(D, f, True, lambda c: not rt.lab(c))[0] for k, f in (("deg2r", "snap_deg2_k24"), ("new", "snap_mix"))}
print({k: round(v[0], 3) for k, v in M.items()}, {k: round(v, 3) for k, v in NF.items()})
assert [f"{M[k][0]:.2f}" for k in ("direct", "deg2", "deg2r", "new", "node")] == ["12.46", "6.20", "3.03", "2.64", "0.92"]   # paper, Table 9

# ---------------------------------------------------------------- structure first
tmp = [OUT + f".tmp{i}.pptx" for i in range(5)]
src = SRC
for t, (what, after) in zip(tmp, (("slide31.xml", "slide21.xml"), ("slide31.xml", None), ("slide31.xml", "slide27.xml"), ("slide31.xml", None), ("slide30.xml", "slide32.xml"))):
    r = subprocess.run([sys.executable, ADD, src, what, "--after", after or last, "-o", t], capture_output=True, text=True, encoding="utf8")
    assert r.returncode == 0, r.stderr + r.stdout
    last = re.search(r"Created ppt/slides/(slide\d+\.xml)", r.stdout).group(1); print(r.stdout.strip().splitlines()[0]); src = t
p = Presentation(tmp[-1])
S = list(p.slides); assert len(S) == 39


def shape(slide, name):
    return next(s for s in slide.shapes if s.name == name)


def set_text(tf, text):
    """Replace the text of a text frame, keeping the format of its first run. A list gives one paragraph per entry."""
    lines = [text] if isinstance(text, str) else text
    para = tf.paragraphs[0]
    para.runs[0].text = lines[0]
    for r in para.runs[1:]:
        r._r.getparent().remove(r._r)
    for q in tf.paragraphs[1:]:
        q._p.getparent().remove(q._p)
    for line in lines[1:]:
        q = copy.deepcopy(para._p); tf._txBody.append(q); tf.paragraphs[-1].runs[0].text = line


def set_lines(tf, lines):
    """One text per existing paragraph (their formats differ)."""
    assert len(tf.paragraphs) == len(lines), (len(tf.paragraphs), lines)
    for q, line in zip(tf.paragraphs, lines):
        q.runs[0].text = line
        for r in q.runs[1:]:
            r._r.getparent().remove(r._r)


def set_rows(table, rows, template=(1, 2)):
    """Table body := rows; the rows are copies of the template rows in turn, so the banding stays."""
    tbl = table._tbl; trs = tbl.tr_lst
    tm = [copy.deepcopy(trs[i]) for i in template]
    for tr in trs[1:]:
        tbl.remove(tr)
    for i, cells in enumerate(rows):
        tbl.append(copy.deepcopy(tm[i % len(tm)]))
        for c, text in zip(table.rows[len(table.rows) - 1].cells, cells):
            set_text(c.text_frame, text)


def columns(table, widths):
    """Set the number and the widths of the columns: missing ones are copies of the last one."""
    tbl = table._tbl; grid = tbl.tblGrid
    while len(grid.gridCol_lst) < len(widths):
        grid.append(copy.deepcopy(grid.gridCol_lst[-1]))
        for tr in tbl.tr_lst:
            tr.tc_lst[-1].addnext(copy.deepcopy(tr.tc_lst[-1]))
    while len(grid.gridCol_lst) > len(widths):
        grid.remove(grid.gridCol_lst[-1])
        for tr in tbl.tr_lst:
            tr.remove(tr.tc_lst[-1])
    for col, w in zip(table.columns, widths):
        col.width = Inches(w)


def move(s, x=None, y=None, w=None, h=None):
    for a, v in (("left", x), ("top", y), ("width", w), ("height", h)):
        if v is not None:
            setattr(s, a, Inches(v))


def picture(slide, path, box, crop=(0.0, 0.0), alt=""):
    """Replace 'Image 0' by path (top and bottom fractions cut off), centred in box (x, y, w, h)."""
    old = shape(slide, "Image 0"); rid = old._element.blipFill.blip.rEmbed; old._element.getparent().remove(old._element); slide.part.drop_rel(rid)
    pic = slide.shapes.add_picture(path, 0, 0); pw, ph = pic.image.size
    pic.crop_top, pic.crop_bottom = crop; r = pw / (ph * (1 - sum(crop)))
    x, y, w, h = box; ww = min(w, h * r); hh = ww / r
    move(pic, x + (w - ww) / 2, y, ww, hh); pic.name = "Image 0"; pic._element.nvPicPr.cNvPr.set("descr", alt)
    return y + hh


def note(slide, text, y, h, size=14):
    """A text box like the note under the results table."""
    el = copy.deepcopy(NOTE); slide.shapes._spTree.append(el); s = slide.shapes[-1]; s.name = "Text 2"
    move(s, 0.6, y, 12.1, h); s.text_frame.word_wrap = True; set_text(s.text_frame, text)
    for q in s.text_frame.paragraphs:
        for r in q.runs:
            r.font.size = Pt(size)
    return s


NOTE = copy.deepcopy(shape(S[33], "Text 1")._element)                      # slide 34 = old 30
assert shape(S[33], "Text 0").text_frame.text.startswith("결과: 평균 상대 L1")

# ---------------------------------------------------------------- 1 title, 4 datasets
q = next(s for s in S[0].shapes if s.has_text_frame and "2026-12-22" in s.text_frame.text)
set_text(q.text_frame, q.text_frame.text.replace("2026-12-22", "2026-12-23"))
t = shape(S[3], "Table 0").table
row = next(r for r in t.rows if r.cells[0].text.startswith("ex9")); set_text(row.cells[1].text_frame, "15,219 / 1,653 *")
q = shape(S[3], "Text 2").text_frame; a, b = q.text.split("|"); assert b.strip().startswith("* ex9")
set_text(q, a + "|  * ex9: 원본 학습 파일의 뒤쪽 99개 궤적은 앞쪽 99개의 복사본이고 검증 궤적 87개가 모두 그 안에 있어, 복사본을 학습에서 뺐다 (17,100 → 15,219쌍)")

# ---------------------------------------------------------------- pictures drawn with the new weights (same pixel size, bytes swapped)
from PIL import Image
import io
for n, k in ((7, "arch_2_ko"), (11, "encdec_1_ko"), (17, "encdec_2_ko"), (20, "encdec_3_ko")):
    path = os.path.join(FIG, k + ".png"); new = Image.open(path).size
    part = [S[n - 1].part.related_part(e._element.blipFill.blip.rEmbed) for e in S[n - 1].shapes if e.shape_type == 13]
    part = [x for x in part if Image.open(io.BytesIO(x.blob)).size == new]
    assert len(part) == 1, (n, k, new, [Image.open(io.BytesIO(x.blob)).size for x in part])
    part[0]._blob = open(path, "rb").read()

# ---------------------------------------------------------------- 22, 23 the second decoder
s = S[21]
set_text(shape(s, "Text 0").text_frame, "인코딩하지 않은 위치: 가까운 node의 값으로 보간해서 읽는다")
set_text(shape(s, "Text 1").text_frame, "브래킷 응력 σ_vm · node 5,002개 중 절반만 인코딩 · 숨긴 node 3441 하나를 따라간다 · 스케일 s = 78.3 MPa")
end = picture(s, os.path.join(FIG, "interp_1_ko.png"), (0.45, 1.72, 12.43, 5.0), (105 / 1394, 1 - 848 / 1394), "숨긴 node 하나의 값을 이웃 24개에서 계산하는 다섯 단계")
note(s, "앞의 node 디코더는 인코딩한 node에서만 정확하다. 그래서 그 정확한 값만 쓰고, node 사이는 보간 식 다섯 개와 이를 섞는 작은 네트워크가 맡는다.", end + 0.18, 0.6, 15)
s = S[22]
set_text(shape(s, "Text 0").text_frame, "새 디코더의 학습과 사용")
set_text(shape(s, "Text 1").text_frame, "인코더와 node 디코더의 가중치는 고정 · 새 디코더 219k 파라미터만 학습 · 채널 이름은 넣지 않는다")
picture(s, os.path.join(FIG, "interp_2_ko.png"), (0.45, 1.85, 12.43, 4.9), (70 / 812, 0), "새 디코더의 학습 순서도와 사용 순서도")

# ---------------------------------------------------------------- 27 learning curve (old 25)
s = S[26]; ch = shape(s, "Chart 0").chart; names = [x.name for x in ch.plots[0].series]
L = {int(a): (float(b), float(c)) for a, b, c in re.findall(r"step (\d+) loss_v ([\d.]+) loss_logs ([\d.]+)", open(os.path.join(EXP, "runs", "recon_h5_v3", "log.txt"), encoding="utf8").read())}
steps = sorted(L); assert steps[-1] == 100000 and len(steps) == 500
marks = range(1000, 100001, 1000); cd = CategoryChartData(); cd.categories = ["0"] + [f"{x:,}" for x in marks]      # first point empty: labels 0, 10,000, ...
for i, n in enumerate(("값 손실 (asinh 공간)", "크기 손실 (log s)")):
    w = [st.mean(L[y][i] for y in steps if x - 2000 < y <= x) for x in marks]; cd.add_series(n, [None] + [float(f"{x:.3g}") for x in w]); print(n, w[-1])
ch.replace_data(cd)
C = "{http://schemas.openxmlformats.org/drawingml/2006/chart}"; ax = ch._chartSpace.find(".//" + C + "catAx")
for k in ("tickLblSkip", "tickMarkSkip"):
    for e in ax.findall(C + k):
        ax.remove(e)
    e = ax.makeelement(C + k, {"val": "10"}); ax.find(C + "noMultiLvlLbl").addprevious(e)

# ---------------------------------------------------------------- 28 all channels (old 26)
s = S[27]; ch = shape(s, "Chart 0").chart; names = [x.name for x in ch.plots[0].series]; cats = list(ch.plots[0].categories)
short = lambda c: c.replace("von_mises", "σvm").replace("die_profile", "die")
new = [f"{a} {short(b)}" for a, b in ALL]; assert new == cats, [x for x in zip(new, cats) if x[0] != x[1]]
cd = CategoryChartData(); cd.categories = cats
for n, k in zip(names, ("rel_l2", "rel_l2_oracle_scale", "baseline_rel_l2")):
    cd.add_series(n, [round(v[k], 3) for v in ALL.values()])
ch.replace_data(cd)
set_text(shape(s, "Text 1").text_frame, f"100,000 step 학습 후 · 검증 파일 · 채널 57개의 중앙값: 입력 크기 s 사용 시 {st.median(given):.3f}, 디코더 크기 ŝ 사용 시 {st.median(dec):.3f} · 축은 1에서 자름 (ex6 ū_z는 {ALL['ex6', 'ubar_z(next)']['rel_l2']:.2f})")

# ---------------------------------------------------------------- 29 per dataset (old 27)
s = S[28]
set_text(shape(s, "Text 0").text_frame, "데이터셋별 복원 오차: 크기를 알면 대부분 5% 이내")
t = shape(s, "Table 0").table; assert t.rows[0].cells[2].text == "평가 채널"; set_text(t.rows[0].cells[2].text_frame, "채널 수")
for r in list(t.rows)[1:]:
    d = OK[r.cells[0].text.split()[0]]; g, h = [v["rel_l2_oracle_scale"] for v in d.values()], [v["rel_l2"] for v in d.values()]
    assert r.cells[2].text == str(len(d))
    for c, v in zip(list(r.cells)[3:], (st.median(g), max(g), st.median(h), max(h))):
        set_text(c.text_frame, f"{v:.3f}")
sl = {k: st.median(v["abs_log10_scale_err"] for v in d.values()) for k, d in OK.items()}; m = st.median(v["abs_log10_scale_err"] for v in ALL.values()); print("scale error per set", sl)
assert sorted(sl, key=sl.get)[-2:] == ["ex5", "ex6"]
set_lines(shape(s, "Text 3").text_frame, ["크기를 알면", f"채널 57개 중 {sum(x <= 0.05 for x in given)}개가 5% 이내"])
set_lines(shape(s, "Text 5").text_frame, ["ŝ 오차의 대부분은 크기 예측", f"|Δlog₁₀ s| 중앙값 {m:.3f} ≈ {100 * (10 ** m - 1):.0f}%", "ex5·ex6에서 가장 큼"])
worst = max(ALL, key=lambda k: ALL[k]["rel_l2"]); assert worst == ("ex6", "ubar_z(next)")
set_lines(shape(s, "Text 7").text_frame, [f"가장 나쁜 채널: ex6 ū_z ({ALL[worst]['rel_l2']:.2f})", "두 node에만 값이 있는", "강제 변위 채널"])
resp = [v["rel_l2_oracle_scale"] for c, v in OK["ex2"].items() if c.split("(")[0] in ("u_x", "u_y", "u_z", "von_mises")]
print("ex2 response channels", min(resp), max(resp))
set_text(shape(s, "Text 8").text_frame, f"ex2(최대 21만 node)의 응답 채널은 s 기준 {min(resp):.2f}–{max(resp):.2f}이다. 큰 쪽은 다른 데이터셋의 중앙값(모두 0.03 이하)을 크게 넘는다 · ex9는 복사본을 뺀 뒤의 수치 (슬라이드 4)")

# ---------------------------------------------------------------- 30 seven datasets, hidden nodes (new)
s = S[29]; old = shape(s, "Image 0"); rid = old._element.blipFill.blip.rEmbed; old._element.getparent().remove(old._element); s.part.drop_rel(rid)
set_text(shape(s, "Text 0").text_frame, "인코딩하지 않은 node의 오차: 평균 12.5% → 2.6%")
set_text(shape(s, "Text 1").text_frame, "node 절반을 숨기고 숨긴 node에서 잰 상대 L1 (%) · 데이터셋마다 채널 평균 · 크기 s는 저장한 값")
SETS = [("ex1", "ex1 열탄성"), ("ex2", "ex2 접촉"), ("ex5", "ex5 변형 판"), ("ex6", "ex6 깃발"), ("ex8", "ex8 탄성"), ("ex9", "ex9 소성"), ("ex10", "ex10 브래킷")]
cd = CategoryChartData(number_format="0.0"); cd.categories = [n for _, n in SETS] + ["7개 평균"]
for n, k in (("이전: node 디코더를 바로 읽기", "direct"), ("새 디코더 + 규칙 2개", "new"), ("참고: 인코딩한 node", "node")):
    cd.add_series(n, [round(M[k][1][x], 2) for x, _ in SETS] + [round(M[k][0], 2)])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.75), Inches(12.1), Inches(2.75), cd); gf.name = "Chart 0"; ch = gf.chart
ch.font.size = Pt(12); ch.font.name = "Arial"; ch.has_title = False
ch.has_legend = True; ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.include_in_layout = False
va = ch.value_axis; va.visible = False; va.has_major_gridlines = False; va.minimum_scale = 0; ch.category_axis.format.line.color.rgb = RGBColor(0xC9, 0xD1, 0xD8)
pl = ch.plots[0]; pl.gap_width = 60; pl.overlap = -5; pl.has_data_labels = True
dl = pl.data_labels; dl.number_format = "0.0"; dl.number_format_is_linked = False; dl.position = XL_LABEL_POSITION.OUTSIDE_END; dl.font.size = Pt(12)
for x, c in zip(pl.series, ("C55A11", "00756B", "C9D1D8")):
    x.format.fill.solid(); x.format.fill.fore_color.rgb = RGBColor.from_string(c); x.invert_if_negative = False
g = copy.deepcopy(shape(S[33], "Table 0")._element); s.shapes._spTree.append(g); gf = s.shapes[-1]; t = gf.table
columns(t, [2.42] * 5); move(gf, 0.6, 4.6, 12.1)
for c, x in zip(t.rows[0].cells, ("이전: 바로 읽기", "2차 다항식 (학습 없음)", "+ 규칙 2개 (학습 없음)", "새 디코더 + 규칙 2개", "참고: 인코딩한 node")):
    set_text(c.text_frame, x)
set_rows(t, [[f"{M[k][0]:.2f} %" for k in ("direct", "deg2", "deg2r", "new", "node")]], (1,))
note(s, ["규칙 ① 값이 8가지 이하인 채널(지지 표시, 재료 번호)은 결과를 그 값들 중 가장 가까운 것으로 옮긴다. ② 이웃은 같은 물체에서만 찾는다.",
         f"개선의 대부분은 학습이 필요 없는 식과 규칙에서 나온다. 지지 표시 채널을 빼면 네트워크의 몫은 작다 ({NF['deg2r']:.2f} → {NF['new']:.2f} %).",
         "검증 표본은 데이터셋마다 최대 40개다. 규칙은 같은 표본을 보며 정했고, 학습은 seed 하나로 했다."], 5.92, 1.0)

# ---------------------------------------------------------------- 31 the bracket (new)
s = S[30]
set_text(shape(s, "Text 0").text_frame, "브래킷 하나에서 보면: 숨긴 node 2,501개의 응력")
set_text(shape(s, "Text 1").text_frame, "von Mises 응력 · 정답과 세 가지 읽기 방법 · 규칙 2개를 쓰지 않은 값")
old = shape(s, "Image 0"); rid = old._element.blipFill.blip.rEmbed; old._element.getparent().remove(old._element); s.part.drop_rel(rid)
INFO = json.load(open(os.path.join(FIG, "assets", "ip_info.json"), encoding="utf8"))["rel_l1"]; e3 = [f"{INFO[k]:.1f}" for k in ("direct", "deg2", "head")]; assert e3 == ["21.2", "7.9", "7.7"], e3
for i, (head, a, b) in enumerate((("정답", "ip_true", None), (f"이전: 바로 읽기 · 오차 {e3[0]} %", "ip_direct", "ip_err_direct"),
                                  (f"2차 다항식만 · 오차 {e3[1]} %", "ip_deg2", "ip_err_deg2"), (f"새 디코더 · 오차 {e3[2]} %", "ip_head", "ip_err_head"))):
    x = 0.6 + 3.025 * i; h = note(s, head, 1.85, 0.35, 15); move(h, x, 1.85, 3.0, 0.35); h.name = f"Head {i}"
    for q in h.text_frame.paragraphs:
        for r in q.runs:
            r.font.bold = True
    for f, y in ((a, 2.25), (b, 4.0)):
        if f:
            pic = s.shapes.add_picture(os.path.join(FIG, "assets", f + ".png"), Inches(x), Inches(y), height=Inches(1.68)); pic.name = f
            pic._element.nvPicPr.cNvPr.set("descr", head + (": 값" if y < 3 else ": 오차"))
h = note(s, ["위: 값 (색 눈금은 모두 같음)", "아래: |읽은 값 − 정답|", "진할수록 오차가 크다"], 4.35, 1.0, 14); move(h, 0.6, 4.35, 2.7, 1.0); h.name = "Legend"
note(s, [f"오차 {e3[0]} → {e3[1]} → {e3[2]} %: 이 표본에서도 큰 개선은 다항식이 만들고, 네트워크는 조금 더 줄인다.",
         "한계: 응력이 가장 큰 숨긴 node는 정답이 s의 8.48배인데, 이웃 값이 모두 4.36배 이하라서 새 디코더도 4.32배까지만 읽는다 (이전 방식 3.54배). 인코딩한 node 간격보다 좁은 응력 봉우리는 보간으로 되살릴 수 없다."], 5.9, 1.05, 14)

# ---------------------------------------------------------------- 36 what changed (old 32)
s = S[35]; t = shape(s, "Table 0").table
rows = [[c.text for c in r.cells] for r in t.rows][1:]; assert len(rows) == 6 and rows[3][0].startswith("③")
rows.insert(3, ["대조: 인코더를 무작위 초기값에 고정, 디코더만 학습", "같은 짧은 실험", "1.71 → 90.7", "3.09 → 87.8"])
ref = rows.pop(); assert ref[0].strip().startswith("· 참고")
rows.append(["숨긴 node를 새 디코더로 읽기 (③에 추가, 12k step)", "숨긴 절반을 새로 뽑아 잼", f"{O['OiBothDirectL']} → {O['OiBothMixL']}", f"{O['OiBothDirectR']} → {O['OiBothMixR']}"])
rows.append(["  · 참고: 정답 값의 선형 보간 / 가장 가까운 node 값", "모델 없이, 같은 숨긴 절반"] + [f"{tri} / {near}" for tri, near in REF])
set_rows(t, rows)
for r in t.rows:
    r.height = Inches(0.42)
q = shape(s, "Text 1"); move(q, 0.6, 5.4, 12.1, 1.45); x = q.text_frame.text; i = x.index("② scale head"); assert x.startswith("남은 것 ①")
set_text(q.text_frame, [f"node 사이 위치는 새 디코더로 줄였다: 두 세트 모두 정답 값을 선형 보간한 것({REF[0][0]} / {REF[1][0]})보다 낮다. 인코더가 무작위면 복원이 안 되므로, token의 내용은 학습으로 생긴 것이다.",
                        "남은 것은 scale head다. " + x[i + 2:].replace("scale head: ", "", 1)])

# ---------------------------------------------------------------- 37 hidden nodes against Ariadne (new)
s = S[36]; gf = shape(s, "Table 0"); t = gf.table
set_text(shape(s, "Text 0").text_frame, "node 절반을 숨기고 Ariadne와 비교: 숨긴 node의 오차")
columns(t, [4.9, 1.8, 1.8, 1.8, 1.8])
for c, x in zip(t.rows[0].cells, ("표본 24개, 같은 node, 상대 L1 (%)", "선형: 전체", "선형: 중앙값", "rubber: 전체", "rubber: 중앙값")):
    set_text(c.text_frame, x)
set_rows(t, [
    ["Ariadne 사전학습 (공개 가중치)", O["OiAriOffL"], O["OiAriMedL"], O["OiAriOffR"], O["OiAriMedR"]],
    ["이 연구 ③, 이전 방식 (바로 읽기)", O["OiBothDirectLSub"], "–", O["OiBothDirectRSub"], "–"],
    ["이 연구 ③ + asinh 공간의 2차 다항식 (학습 없음)", O["OiBothPolyAsLSub"], "–", O["OiBothPolyAsRSub"], "–"],
    ["이 연구 ③ + 새 디코더", O["OiBothMixLSub"], O["OiBothMedL"], O["OiBothMixRSub"], O["OiBothMedR"]],
    ["참고: 정답 값의 선형 보간", "1.60", "–", "10.76", "–"],
    ["(표본, 채널) 쌍 중 새 디코더가 Ariadne보다 낮은 수", f"{O['OiBothWinL']} / {O['OiPairsL']}", "", f"{O['OiBothWinR']} / {O['OiPairsR']}", ""],
])
q = shape(s, "Text 1"); move(q, 0.6, 5.1, 12.1, 1.85)
set_text(q.text_frame, ["전체 = 채널마다 표본을 모두 합쳐 잰 오차의 평균, 중앙값 = 표본별 오차의 중앙값. rubber의 전체 값은 표본 하나가 σ_xx·σ_yy 오차의 70% 넘게 차지하므로 중앙값도 함께 봐야 한다.",
                        f"Ariadne에 불리한 조건이다: 불규칙하게 절반만 남은 node 배치는 학습하지 않았고, token도 채널마다 1,145개가 아니라 약 {O['OiAriTokL']}개만 쓴다. 또 Ariadne는 압축하지만 우리는 node마다 숫자 128개를 쓴다.",
                        f"전체 test set(선형 512개, rubber 251개)에서 새 디코더는 {O['OiBothMixL']} / {O['OiBothMixR']}이다 (이전 방식 {O['OiBothDirectL']} / {O['OiBothDirectR']})."])

# ---------------------------------------------------------------- 39 next steps (old 34)
s = S[38]; assert shape(s, "Text 3").text_frame.text.startswith("ex9 중복")
set_text(shape(s, "Text 3").text_frame, "③ 변형을 7개 구조 데이터셋에 적용")
set_text(shape(s, "Text 4").text_frame, "가까운 8개 token 읽기 + 상대 L1 손실 + 평균 절댓값 scale을 한 모델로 48k step 학습 중 → 그 위에 새 디코더를 다시 학습해 비교")
set_text(shape(s, "Text 11").text_frame, "지금 모델의 한계 (recon_h5_v3, 데이터셋별 중앙값의 범위, 논문 표 7)")
T7 = dict(named=(.021, .028, .023, .020, .004, .029, .010), enc=(.057, .122, .424, .504, .006, .464, .064), both=(.839, .953, .984, .619, .335, .726, .648))
rg = lambda k: f"{min(T7[k]):.3f}–{max(T7[k]):.3f}"
set_text(shape(s, "Text 12").text_frame, f"이름을 주면 {rg('named')} · 인코더에서 이름을 가리면 {rg('enc')} · query 이름까지 가리면 {rg('both')} → 이름 없는 채널은 ⟨unk⟩ query로도 학습해야 함 · 숨긴 node는 새 디코더로 줄임")

# ---------------------------------------------------------------- sections, slide numbers, titles
for i, s in enumerate(S, 1):
    for f in s._element.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}fld"):
        if f.get("type") == "slidenum":
            f.find("{http://schemas.openxmlformats.org/drawingml/2006/main}t").text = str(i)
P14 = "{http://schemas.microsoft.com/office/powerpoint/2010/main}"
ids = [x.get("id") for x in p.part._element.sldIdLst]; secs = list(p.part._element.iter(P14 + "section")); have = {}
for sec in secs:
    for x in list(sec.iter(P14 + "sldId")):
        have[x.get("id")] = sec
cur = None
for sec in secs:                                                           # every slide goes to the section of the slide before it
    lst = sec.find(P14 + "sldIdLst")
    for x in list(lst):
        lst.remove(x)
order = {}
for i in ids:
    known = [k for k in ids[:ids.index(i) + 1] if k in have and int(k) <= 288]
    lst = have[known[-1]].find(P14 + "sldIdLst"); e = lst.makeelement(P14 + "sldId", {"id": i}); lst.append(e)
print([(sec.get("name"), len(sec.find(P14 + "sldIdLst"))) for sec in secs])
p.save(OUT)
for t in tmp:
    os.remove(t)
print("saved", OUT, len(p.slides), "slides")
