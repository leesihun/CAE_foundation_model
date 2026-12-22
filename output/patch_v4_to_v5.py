"""UCAE_encoder_KO_v4.pptx -> UCAE_encoder_KO_v5.pptx (review of 2026-12-22).

v4 is not rebuilt: its pictures are replaced by the figures regenerated from the final model (runs/recon_h5_v2) and
its texts are corrected in place. Every replacement must match exactly once, otherwise the script stops.
  python output/patch_v4_to_v5.py            (run from the Foundation_model folder)
"""
import os
from pptx import Presentation
from pptx.util import Inches
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS = os.path.join(ROOT, "experiments", "ucae_v1", "figs")
SRC = os.path.join(ROOT, "output", "UCAE_encoder_KO_v4.pptx")
DST = os.path.join(ROOT, "output", "UCAE_encoder_KO_v5.pptx")

prs = Presentation(SRC)
S = list(prs.slides)


# ------------------------------------------------------------------ pictures
def pictures(slide):
    return [sh for sh in slide.shapes if sh.shape_type == 13]


def swap(n, k, path, box=None, grow=False):
    """Picture k of slide n <- file. The new picture is fitted into `box` (left, top, right, bottom in inches;
    default = the old frame) with its own aspect ratio; grow=False keeps the old width as the upper bound."""
    slide = S[n - 1]
    pic = pictures(slide)[k]
    path = os.path.join(FIGS, path)
    _, rid = slide.part.get_or_add_image_part(path)
    pic._element.blipFill.blip.rEmbed = rid
    w, h = Image.open(path).size
    l0, t0 = pic.left / 914400, pic.top / 914400
    w0, h0 = pic.width / 914400, pic.height / 914400
    L, T, R, B = box if box else (l0, t0, l0 + w0, t0 + h0)
    sc = min((R - L) / w, (B - T) / h)
    nw, nh = w * sc, h * sc
    pic.left, pic.top = Inches(L + (R - L - nw) / 2), Inches(T if not grow else T + (B - T - nh) / 2)
    pic.width, pic.height = Inches(nw), Inches(nh)
    print(f"slide {n} picture {k}: {os.path.basename(path)} {w0:.2f}x{h0:.2f} -> {nw:.2f}x{nh:.2f} in")


FULL = (0.45, 1.2, 12.88, 6.95)         # free area of a slide that holds one figure under the title
swap(6, 0, "arch_1_ko.png", FULL, True)
swap(7, 0, "arch_2_ko.png", FULL, True)
swap(8, 0, "arch_3_ko.png", FULL, True)
swap(10, 0, "arch_4_ko.png", FULL, True)
swap(11, 0, "encdec_1_ko.png", FULL, True)
swap(17, 0, "encdec_2_ko.png", FULL, True)
swap(20, 0, "encdec_3_ko.png", FULL, True)
swap(23, 0, "arch_5_ko.png", FULL, True)
swap(12, 0, "assets/tf_asinh.png")
swap(13, 0, "assets/tf_periodic.png")
swap(15, 0, "assets/att_channels.png", (0.6, 1.25, 12.69, 4.6))     # room for the caption under the tick labels
swap(16, 0, "assets/tf_gamma_0.png")
swap(16, 1, "assets/tf_gamma_2.png")
swap(16, 2, "assets/tf_gamma_3.png")


# ------------------------------------------------------------------ texts
def paragraphs(shapes):
    for sh in shapes:
        if sh.shape_type == 6:                                   # group
            yield from paragraphs(sh.shapes)
        if sh.has_text_frame:
            yield from sh.text_frame.paragraphs
        if getattr(sh, "has_table", False) and sh.has_table:
            for row in sh.table.rows:
                for cell in row.cells:
                    yield from cell.text_frame.paragraphs


def fix(n, old, new, whole=False):
    """Replace `old` by `new` in the one paragraph of slide n that contains it (whole=True: that consists of it);
    run formats are kept."""
    txt = lambda p: "".join(r.text for r in p.runs)
    hits = [p for p in paragraphs(S[n - 1].shapes) if (txt(p) == old if whole else old in txt(p))]
    assert len(hits) == 1, (n, old, len(hits))
    runs = hits[0].runs
    full = "".join(r.text for r in runs)
    assert full.count(old) == 1, (n, old, "twice in a paragraph")
    a = full.index(old)
    b = a + len(old)
    pos, done = 0, False
    for r in runs:
        r0, r1 = pos, pos + len(r.text)
        pos = r1
        if r1 <= a or r0 >= b:
            continue
        head = r.text[:max(a - r0, 0)]
        tail = r.text[min(b, r1) - r0:] if r1 > b else ""
        r.text = head + ("" if done else new) + tail
        done = True
    assert done


# 1-4 scope and data
fix(1, "v4 · 2026-12-22", "v5 · 2026-12-22")
fix(2, "인코더–디코더가 입력을 잃지 않고 담는가", "인코더–디코더가 모든 채널을 담고 다시 꺼내는가")
fix(2, "node 972–211,588개", "node 727–211,588개")
fix(3, "ex9 · 소성 2D, 20 증분", "ex9 · 소성 2D, 상태 20개")
fix(4, "17,100 / 1,653", "17,100 / 1,653 *")
fix(4, "σ_vm (next)", "σ_vm (next) · 파일의 스칼라 응력을 이 이름으로 넣음", whole=True)
fix(4, "일부 node에만 있는 채널은 Boolean 마스크 B로",
    "일부 node에만 있는 채널은 Boolean 마스크 B로  |  * ex9: 검증 궤적 87개가 학습 파일에도 들어 있음 (원본 파일의 중복) → "
    "이 발표의 ex9 수치는 held-out이 아님. 중복을 뺀 재학습(recon_h5_v3) 진행 중")
# 12-16 encoder
fix(12, "0으로 알려진 채널(초기조건)과 빈 칸을 구분", "0으로 알려진 채널(초기조건)과 missing value를 구분")
fix(13, "특징 19개 → 토큰 128개", "특징 19개 → 128차원 토큰 1개")
fix(13, "학습된 주파수 c (0.17 … 9.4)", "학습된 주파수 c (0.12 … 8.8)")
fix(14, "학습 중 10 %는 ⟨unk⟩로", "학습 중 인코더에서만 10 %를 ⟨unk⟩로")
fix(14, "매 pass 새로 뽑음", "매 pass 새로 뽑음 · 디코더 query도 같은 태그")
fix(15, "브래킷 node 하나의 채널 self-attention", "브래킷 표본 node 10의 채널 self-attention")
fix(15, "node i의 채널 토큰 |K_i|개 + e_∅ 하나가 서로 본다. 변위 성분끼리, 하중과 재료를 비교한 뒤 합친다.",
    "node i에서 값이 있는 채널 토큰과 e_∅ 하나가 서로 본다 (마스크 [1, B_i·]). 변위 성분끼리, 하중과 응답을 서로 견준 뒤 합친다.")
fix(15, "채널 순서·개수와 무관.", "채널 순서를 바꾸거나 빈 채널을 더해도 결과가 같다.")
fix(18, "s_k = RMS(y_·k),  ζ_k = [s_k = 0]", "s_k = RMS(y_·k);  전부 0이면 s_k ← 1, ζ_k = 1")
fix(18, "마스크 B_i·)", "마스크 [1, B_i·])")
# 19-21 decoder
fix(19, "질문 = (위치, 채널 이름, 상태).", "질문 = (위치, 채널 이름, 상태, 입력 채널의 태그).")
fix(21, "▹ 인코더와 공유", "▹ 표·태그 공유")
# 23-27 training and results
fix(23, "2,048 node를 넣고 512 node에서 묻는다", "최대 2,048 node를 넣고 512 node에서 묻는다")
fix(24, "I_in ← node 2,048개", "I_in ← node min(N, 2,048)개")
fix(24, "이름 → ⟨unk⟩ (확률 0.1)", "인코더 이름만 → ⟨unk⟩ (확률 0.1)")
fix(24, "query (x̂_i, n_k, c_k), i ∈ I_q, 최대 2,048", "query (x̂_i, n_k, c_k, t_k), i ∈ I_q, 최대 2,048")
fix(24, "약 0.12 s/step", "약 0.13 s/step (100,000 step에 3.6시간)")
fix(24, "모든 node(최대 2만)·모든 채널", "모든 node를 넣고, 값이 있는 node(최대 2만)·채널에 query")
fix(26, "채널 57개의 중앙값", "평가한 채널 57개(61개 중 값이 전부 0인 4개 제외)의 중앙값")
fix(27, "절점 수", "node 수")
fix(27, "몇 개 절점에만 값이 있는", "몇 개 node에만 값이 있는")
fix(27, "학습은 표본당 2,048 절점만 인코딩하지만, 21만 절점의 ex2도 오차가 커지지 않음",
    "ex2(최대 21만 node)의 응답 채널은 s 기준 0.07–0.09로 다른 데이터셋(0.01–0.03)보다 크다 · ex9는 held-out이 아님 (슬라이드 4)")
# 29-33 Ariadne (the slides of the comparison are updated by its own session when the runs finish)
fix(29, "(Ariadne와 같게)", "(Ariadne 공개 평가 코드와 같게)")
fix(30, "Ariadne, 이 데이터로 10k step 미세조정 (논문)", "Ariadne, 이 데이터로 10k step 미세조정 (논문, 선형은 시험 32개 표본)")
fix(31, "복원 그림: 정답, Ariadne, 이 연구 (오차는 같은 색 범위)", "복원 그림: 정답과 Ariadne (이 연구는 학습이 끝나면 추가)")
fix(33, "7개 데이터셋 복원 결과", "ex9 중복을 뺀 재학습")
fix(33, "학습 끝나면 표·그림 갱신 (논문 표 6, 이 발표 결과 슬라이드)",
    "검증 궤적 87개가 학습 파일에도 있음 → recon_h5_v3로 표·그림 갱신 (논문 표 8, 결과 슬라이드)")
fix(33, "학습 node 수", "지금 모델의 한계 2가지 (recon_h5_v2, 데이터셋별 중앙값, 논문 표 7)", whole=True)
fix(33, "학습 2,048 node vs 평가 전체 node 차이가 오차에 주는 영향 확인",
    "이름을 주고 입력 node에서 물으면 0.004–0.022 · 입력에서 뺀 node에 물으면 0.07–0.40 · 인코더에서 이름을 가리면 "
    "0.006–0.49 · query 이름까지 가리면 0.15–0.91 → 입력 밖 위치와 ⟨unk⟩ query로도 학습해야 함")

# slide 13: the closing line sat on the MLP_v box
for sh in S[12].shapes:
    if sh.has_text_frame and sh.text_frame.text.startswith("같은 MLP가 모든 채널"):
        sh.top = Inches(6.3)

prs.save(DST)
print("saved", DST)
