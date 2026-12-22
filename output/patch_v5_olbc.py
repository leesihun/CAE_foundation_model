"""UCAE_encoder_KO_v5.pptx: put the results of the Ariadne comparison into slides 30-33 and add one slide after 31.
Run ONCE on the 33-slide deck (it refuses a deck that already has 34 slides). A dated backup is made by hand before.

  python patch_v5_olbc.py <add_slide.py of the pptx skill>

Numbers: paper/encoder_method/olbc_results.json (make_olbc_results.py), olbc_interp.json (olbc_interp_baseline.py)
and the 6,000-step runs of 2026-12-22 (written out below).
"""
import copy, json, os, subprocess, sys
from pptx import Presentation
from pptx.util import Inches

HERE = os.path.dirname(os.path.abspath(__file__))
DECK = os.path.join(HERE, "UCAE_encoder_KO_v5.pptx")
FIG = os.path.join(HERE, "..", "experiments", "ucae_v1", "figs", "olbc_recon_ko.png")
R = json.load(open(os.path.join(HERE, "..", "paper", "encoder_method", "olbc_results.json"), encoding="utf8"))
full, r4, k8 = [v for k, v in R.items() if k not in ("ariadne", "interpolation")]
ib = R["interpolation"]

assert len(Presentation(DECK).slides) == 33, "already patched?"
TMP = os.path.join(HERE, "_v5_tmp.pptx")
subprocess.check_call([sys.executable, sys.argv[1], DECK, "slide30.xml", "--after", "slide31.xml", "-o", TMP])
p = Presentation(TMP)
S = list(p.slides)
assert len(S) == 34


def shape(slide, name):
    return next(s for s in slide.shapes if s.name == name)


def set_text(tf, text):
    """Replace the text of a text frame, keeping the format of its first run."""
    para = tf.paragraphs[0]
    para.runs[0].text = text
    for r in para.runs[1:]:
        r._r.getparent().remove(r._r)
    for q in tf.paragraphs[1:]:
        q._p.getparent().remove(q._p)


def set_rows(table, rows, template=1):
    """Table body := rows (lists of cell texts); every row is a copy of the template row, so the format stays."""
    tbl = table._tbl
    trs = tbl.tr_lst
    tmpl = copy.deepcopy(trs[template])
    for tr in trs[1:]:
        tbl.remove(tr)
    for cells in rows:
        tbl.append(copy.deepcopy(tmpl))
        for c, text in zip(table.rows[len(table.rows) - 1].cells, cells):
            set_text(c.text_frame, text)


def f(x, n=2):
    return f"{x:.{n}f}"


# ---------------------------------------------------------------- slide 30: results table
s = S[29]
set_text(shape(s, "Text 0").text_frame, "결과: 평균 상대 L1 (%), 전체 test set")
t = shape(s, "Table 0").table
set_rows(t, [
    ["Ariadne, 22개 데이터셋 사전학습 (논문)", "필드마다 1,145 token × 23 bit", "14.3 M", "1.24", "3.82"],
    ["  · 같은 가중치로 재현", "위와 같음", "14.3 M", "1.239", "3.817"],
    ["  · 양자화하기 전의 연속 latent (논문)", "token 수는 같고 연속 실수", "14.3 M", "1.07", "3.66"],
    ["Ariadne, 이 데이터로 10k step 미세조정 (논문, 선형은 시험 32개 표본)", "필드마다 1,145 token × 23 bit", "14.3 M", "0.971", "3.11"],
    ["Supernode Perceiver (Ariadne 논문)", "", "", "1.85", "4.57"],
    ["이 연구 ① 전체 token 읽기, 40k step", "node마다 숫자 128개 + scale 5개", "0.84 M", f(full["linear"]), f(full["rubber"])],
    ["이 연구 ② 병목 r = 4, 40k step", "node마다 숫자 4개 + scale 5개", "0.84 M", f(r4["linear"]), f(r4["rubber"], 1)],
    ["이 연구 ③ 가까운 8개 token 읽기 (변형), 30k step", "node마다 숫자 128개 + scale 5개", "0.87 M", f(k8["linear"]), f(k8["rubber"])],
])
note = shape(s, "Text 1")
note.top, note.height = Inches(5.95), Inches(0.85)
note.text_frame.word_wrap = True
set_text(note.text_frame, "③은 이 벤치마크에서만 시험한 변형: 가까운 8개 token 읽기 + 상대 L1 손실 + 평균 절댓값 scale. "
                          "입력 node에서 Ariadne보다 낮지만, node token은 데이터보다 크므로(128 > 5) 압축 비교는 아니다. "
                          "우리 모델은 이 벤치마크의 학습 데이터만으로 처음부터 학습했다.")

# ---------------------------------------------------------------- slide 31: reconstruction picture
s = S[30]
set_text(shape(s, "Text 0").text_frame, "복원 그림: 정답, Ariadne, 이 연구 ③")
set_text(shape(s, "Text 1").text_frame, "Ariadne의 u_x 오차에 patch 모양이 보인다 (patch마다 token 하나) · ③은 node마다 token 하나")
old = shape(s, "Image 0")
old._element.getparent().remove(old._element)
h = 5.05
w = h * 1845 / 945                                             # the picture's pixel ratio
pic = s.shapes.add_picture(FIG, Inches((13.333 - w) / 2), Inches(1.78), Inches(w), Inches(h))
pic.name = "Image 0"

# ---------------------------------------------------------------- slide 32 (new): what changed, and what is left
s = S[31]
set_text(shape(s, "Text 0").text_frame, "무엇을 바꿔서 좋아졌고, 무엇이 남았나")
gf = shape(s, "Table 0")
t = gf.table
tbl = t._tbl
for tr in tbl.tr_lst:                                          # 5 columns -> 4: drop the third
    tr.remove(tr.tc_lst[2])
grid = tbl.tblGrid
grid.remove(grid.gridCol_lst[2])
for col, wi in zip(t.columns, (5.0, 4.3, 1.4, 1.4)):
    col.width = Inches(wi)
set_text(t.rows[0].cells[0].text_frame, "바꾼 것")
set_text(t.rows[0].cells[1].text_frame, "확인한 실험")
set_text(t.rows[0].cells[2].text_frame, "선형")
set_text(t.rows[0].cells[3].text_frame, "rubber")
set_rows(t, [
    ["학습 길이 10k → 40k step (① 전체 token 읽기)", "본 학습, 입력 node", f"9.16 → {f(full['linear'])}", f"15.6 → {f(full['rubber'])}"],
    ["손실에 상대 L1 항 추가", "짧은 실험: 6k step, 자기 token만 읽기", "2.70 → 1.88", "8.23 → 5.56"],
    ["채널 scale: RMS → 평균 절댓값", "같은 짧은 실험", "1.88 → 1.71", "5.56 → 3.09"],
    ["③ 가까운 8개 token 읽기 + 위 두 가지, 30k step", "본 학습, 입력 node", f(k8["linear"]), f(k8["rubber"])],
    ["입력에서 뺀 node (절반을 빼고 물음): ① → ③", "본 학습, 전체 test set", f"{f(full['linear_offnode50'])} → {f(k8['linear_offnode50'])}",
     f"{f(full['rubber_offnode50'], 1)} → {f(k8['rubber_offnode50'])}"],
    ["  · 참고: 남은 절반으로 선형 보간 / 가장 가까운 node 값", "모델 없이 계산", f"{f(ib['olbc_lin']['linear']['mean'])} / {f(ib['olbc_lin']['nearest']['mean'])}",
     f"{f(ib['olbc_rub']['linear']['mean'])} / {f(ib['olbc_rub']['nearest']['mean'])}"],
])
note = shape(s, "Text 1")
note.top, note.height = Inches(5.05), Inches(1.7)
note.text_frame.word_wrap = True
set_text(note.text_frame, "남은 것 ① node 사이 위치: 가장 가까운 node 값보다는 낫지만, 매끈한 변위에서는 선형 보간(0.1 % 미만)보다 나쁘다(약 1 %). "
                          "② scale head: 저장한 scale 5개 없이 복원하면 오차가 "
                          f"{f(k8['linear_decoded_scale'], 0)} % / {f(k8['rubber_decoded_scale'], 0)} % (①은 {f(full['linear_decoded_scale'], 1)} / {f(full['rubber_decoded_scale'], 1)}). "
                          "효과가 없던 것: identity로 값 token을 gating, float32 추론. 짧은 실험의 숫자는 본 학습과 직접 비교할 수 없다.")

# ---------------------------------------------------------------- slide 33: fairness table, scale row
t = shape(S[32], "Table 0").table
row = next(r for r in t.rows if r.cells[0].text.startswith("크기"))
set_text(row.cells[2].text_frame, "채널마다 scale 5개를 함께 저장 (표본당 숫자 5개; ①② RMS, ③ 평균 절댓값)")

# ---------------------------------------------------------------- slide 34: next steps, item 2
s = S[33]
set_text(shape(s, "Text 7").text_frame, "Ariadne 비교: 더 긴 학습")
set_text(shape(s, "Text 8").text_frame, "③ 변형을 100k step으로, 입력에서 뺀 query가 있는 것과 없는 것 두 개 (aarl GPU0, 12-22 15:05 시작) · scale head 가중치 조정")

p.save(DECK)
os.remove(TMP)
print("saved", DECK, len(p.slides), "slides")
