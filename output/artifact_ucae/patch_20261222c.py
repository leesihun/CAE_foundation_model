# One-off edit of page.src.html (2026-12-22): names for the requirement numbers, which analysis the bracket example is,
# how each step works, the lesson "Attention 기본", tables behind names and states, real scores of the pooling query.
import pathlib
P = pathlib.Path(__file__).parent / "page.src.html"
s = P.read_text(encoding="utf8")


def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a[:80])
    s = s.replace(a, b)


# ---------------------------------------------------------------- style
rep(""".terms{margin-block:0}""",
    """.rq{display:inline-flex;align-items:center;gap:6px;border:1px solid var(--line);border-radius:999px;padding:2px 11px 2px 3px;font-size:14px;line-height:1.5;white-space:nowrap;margin:3px 3px 3px 0;vertical-align:middle;font-weight:400}
.rq b{display:inline-grid;place-items:center;width:21px;height:21px;border-radius:50%;background:var(--blue);color:var(--bg);font-size:13px;font-weight:600}
.steps{list-style:none;padding:0;margin-block:14px 0;counter-reset:st}.steps>li{counter-increment:st;display:grid;grid-template-columns:26px minmax(0,1fr);gap:3px 8px;padding:14px 0;border-top:1px solid var(--line);margin:0}
.steps>li::before{content:counter(st);grid-row:1/6;font:600 18px/1.55 "IBM Plex Sans KR",sans-serif;color:var(--blue)}.steps>li>*{grid-column:2;margin:0}
.steps .h{font-weight:600;font-size:17px}.steps .n10{font-size:15px;color:var(--soft);font-variant-numeric:tabular-nums;border-left:3px solid var(--line);padding-left:10px;margin-block:4px 2px}
.kv td:first-child{white-space:nowrap;color:var(--soft);padding-right:14px}
.terms{margin-block:0}""")

# ---------------------------------------------------------------- home
rep("""<span>14개 강의의 영상을 끊지 않고 이어서 봅니다.</span>""", """<span>{{NL}}개 강의의 영상을 끊지 않고 이어서 봅니다.</span>""")
rep("""영상과 글의 숫자, 벡터, 가중치는 학습된 모델에서 꺼낸 실제 값입니다. 목소리는 AI 합성 음성입니다.""",
    """영상과 글의 숫자, 벡터, 가중치는 학습된 모델에서 꺼낸 실제 값입니다. {{L:attn}}의 작은 예만 계산을 따라가려고 만든 숫자입니다. 목소리는 AI 합성 음성입니다.""")
rep("""<p class="goal">14개 강의의 영상을 이어서 봅니다.""", """<p class="goal">{{NL}}개 강의의 영상을 이어서 봅니다.""")
rep("""처음 보는 사람에게 짧은 강의 14개로 설명한다. 강의마다 1분 안팎의 영상과 대본, 말로 한 설명, 수식과 기호, 이유, 실제 숫자가 있다. 순서는 왜 필요한가, 필요조건, 전체 방식, 크기, 값 토큰, 식별 벡터, 모으기, 위치, 인코더, 디코더, 학습, 결과와 한계, 디코더 변형, 조건 확인이다. 부록은""",
    """처음 보는 사람에게 짧은 강의 15개로 설명한다. 강의마다 짧은 영상과 대본, 말로 한 설명, 수식과 기호, 이유, 실제 숫자가 있다. 순서는 왜 필요한가, 필요조건, 전체 방식, 크기, 값 토큰, 식별 벡터, attention 기본, 모으기, 위치, 인코더, 디코더, 학습, 결과와 한계, 디코더 변형, 조건 확인이다. 예시는 제트 엔진 브래킷의 정적 해석이다. 부록은""")

# ---------------------------------------------------------------- lesson 1: the first scene is the running example
rep("""<dt>채널</dt><dd>물리량 하나입니다. 변위의 한 성분, 응력, 하중, 재료 물성이 모두 채널입니다.</dd></dl>
<h3>표본마다 형식이 다르다</h3>""",
    """<dt>채널</dt><dd>물리량 하나입니다. 변위의 한 성분, 응력, 하중, 재료 물성이 모두 채널입니다.</dd></dl>
<p style="margin-top:14px">영상의 첫 장면이 그 예입니다. 제트 엔진 브래킷의 볼트 구멍을 고정하고 귀 부분에 수직 하중 35.6 kN을 준 정적 해석입니다. 이 표본 하나에 node가 5,002개, 채널이 6개(고정 여부, 하중, 변위 세 성분, 응력) 있고, 화면의 색은 응력입니다. 이 설명은 끝까지 이 해석을 예시로 씁니다({{L:overview}}).</p>
<h3>표본마다 형식이 다르다</h3>""")

# ---------------------------------------------------------------- lesson 2: numbers get names
rep("""<p class="sum"><b>정리</b>다음 강의부터 나오는 구조는 모두 이 일곱 조건 가운데 하나에 대한 답입니다.</p>""",
    """<h3>번호와 줄인 이름</h3>
<p>영상과 뒤의 강의에서는 조건을 번호와 줄인 이름으로 부릅니다. 어떤 단계 옆에 이 이름표가 있으면, 그 단계가 그 조건을 푼다는 뜻입니다.</p>
<p><span class="rq"><b>1</b>모델 하나</span> <span class="rq"><b>2</b>몇 개든</span> <span class="rq"><b>3</b>빠진 값</span> <span class="rq"><b>4</b>크기 차이</span> <span class="rq"><b>5</b>지금 · 다음</span> <span class="rq"><b>6</b>메쉬 무관</span> <span class="rq"><b>7</b>되찾기</span></p>
<p class="sum"><b>정리</b>다음 강의부터 나오는 구조는 모두 이 일곱 조건 가운데 하나에 대한 답입니다.</p>""")

# ---------------------------------------------------------------- lesson 3: which analysis, and how each step works
rep("""<!--L overview|문제와 조건|전체 방식|인코더, 디코더, 학습은 어떻게 이어질까요?-->""",
    """<!--L overview|문제와 조건|전체 방식|값 여섯 개는 어떤 단계를 거쳐 벡터 하나가 되고, 다시 값으로 돌아올까요?-->""")
rep("""<h3>어느 조건을 어디에서 푸나</h3>
<ul class="pairs">
<li><b><span>1</span>모델 하나</b><span>값을 토큰으로 바꾸는 MLP 하나를 모든 채널이 함께 쓴다. 무엇의 값인지는 벡터를 더해 알려 준다</span><small>{{L:token}}, {{L:ident}}</small></li>
<li><b><span>2</span>물리량의 종류와 개수</b><span>값 하나마다 토큰 하나를 만들고 attention으로 하나로 모은다</span><small>{{L:token}}, {{L:pool}}</small></li>
<li><b><span>3</span>빠진 값</b><span>0으로 채우지 않고 mask로 계산에서 뺀다</span><small>{{L:pool}}</small></li>
<li><b><span>4</span>값의 크기</b><span>채널마다 크기를 구해 나누고, 크기는 따로 알려 준다</span><small>{{L:scale}}</small></li>
<li><b><span>5</span>지금과 다음</b><span>채널의 상태를 나타내는 벡터를 더한다</span><small>{{L:ident}}</small></li>
<li><b><span>6</span>형상, 메쉬, 해석 방법</b><span>위치는 좌표로만 넣고, 요소의 연결 정보는 쓰지 않는다</span><small>{{L:pos}}</small></li>
<li><b><span>7</span>다시 꺼내기</b><span>위치와 채널을 물으면 값 하나를 내는 디코더를 두고, 넣은 값을 다시 맞히게 학습한다</span><small>{{L:decoder}}, {{L:train}}</small></li></ul>""",
    """<h3>이 설명이 따라가는 예시</h3>
<p>영상과 글은 해석 결과 하나를 끝까지 따라갑니다. 어떤 해석인지 먼저 적어 둡니다.</p>
<table class="kv"><tbody>
<tr><td>형상</td><td>제트 엔진 브래킷 (3D)</td></tr>
<tr><td>해석</td><td>정적 구조해석. 하중을 한 번 주고 평형 상태를 구함</td></tr>
<tr><td>고정</td><td>볼트 구멍의 node 131개</td></tr>
<tr><td>하중</td><td>귀 부분의 node 93개에 수직 방향으로 합 35.6 kN (node 하나에 383 N)</td></tr>
<tr><td>결과</td><td>변위 \\(u_x,\\ u_y,\\ u_z\\)와 von Mises 응력 (최대 664 MPa)</td></tr>
<tr><td>표본</td><td>공개 데이터셋 DeepJEB의 검증 표본 하나. node 5,002개, 채널 6개</td></tr>
<tr><td>따라가는 node</td><td>하중을 받는 10번 node. 응력은 212 MPa</td></tr></tbody></table>
<p style="margin-top:14px">채널 6개 가운데 고정 여부와 하중은 해석의 <b>조건</b>이고, 변위 세 성분과 응력은 해석의 <b>결과</b>입니다. 인코더는 둘을 가리지 않고 모두 채널로 받습니다. <a href="#example">예시</a>에서 이 브래킷을 돌려 보고 다른 node를 골라 볼 수 있습니다.</p>
<h3>값 여섯 개가 node token이 되기까지</h3>
<p>10번 node의 값 여섯 개가 벡터 하나가 되고, 다시 값으로 돌아오는 단계입니다. 이름표는 그 단계가 푸는 조건입니다({{L:req}}). 회색 줄은 10번 node의 응력을 따라간 숫자입니다.</p>
<ol class="steps">
<li><p class="h">크기를 맞춘다 <span class="rq"><b>4</b>크기 차이</span></p>
<p>값을 그 채널의 크기로 나누고 asinh로 누릅니다. 단위가 사라지고 1 안팎의 수가 됩니다.</p>
<p class="n10">212 MPa ÷ 80.5 MPa = 2.63, asinh(2.63) = 1.69</p>
<p><small>자세히: {{L:scale}}</small></p></li>
<li><p class="h">값을 벡터로 바꾼다 <span class="rq"><b>2</b>몇 개든</span> <span class="rq"><b>3</b>빠진 값</span></p>
<p>누른 값을 파동 8개 위에 올려 sin과 cos을 읽고, 값 자신과 채널의 크기를 붙여 숫자 19개를 만듭니다. MLP 하나가 이것을 숫자 128개로 바꿉니다. 이것이 <b>값 토큰</b>입니다. 값마다 토큰을 하나씩 만들므로 정해진 입력 자리가 없습니다.</p>
<p class="n10">1.69 → 숫자 19개 → MLP → 숫자 128개</p>
<p><small>자세히: {{L:token}}</small></p></li>
<li><p class="h">이름과 상태를 더한다 <span class="rq"><b>1</b>모델 하나</span> <span class="rq"><b>5</b>지금 · 다음</span></p>
<p>MLP가 하나뿐이라 값 토큰만으로는 무엇의 값인지 알 수 없습니다. 그래서 학습된 표 두 개에서 줄을 하나씩 꺼내 더합니다. 이름 표(22줄)에서는 그 물리량의 줄을, 상태 표(4줄)에서는 그 상태의 줄을 꺼냅니다. 계산은 없고, 꺼내서 더할 뿐입니다.</p>
<p class="n10">“응력”의 줄 + “다음”의 줄 + tag = 식별 벡터. 이것을 값 토큰에 더함</p>
<p><small>자세히: {{L:ident}}</small></p></li>
<li><p class="h">토큰들을 하나로 모은다 <span class="rq"><b>2</b>몇 개든</span> <span class="rq"><b>3</b>빠진 값</span></p>
<p>한 node의 토큰들을 attention으로 벡터 하나로 모읍니다. attention은 가중 평균입니다. 학습된 query가 토큰마다 점수를 매기고, 점수가 높은 토큰을 더 많이 읽습니다. 토큰이 몇 개든 결과는 벡터 하나이고, 값이 없는 채널은 mask로 뺍니다.</p>
<p class="n10">토큰 7개(빈 토큰과 채널 6개) → 벡터 하나. 첫째 query는 응력 토큰을 45 % 읽음</p>
<p><small>자세히: {{L:attn}}, {{L:pool}}</small></p></li>
<li><p class="h">위치를 더한다 <span class="rq"><b>6</b>메쉬 무관</span></p>
<p>좌표도 값과 같은 방법으로 파동으로 펼쳐 MLP에 넣고, 나온 위치 벡터를 더합니다. 요소의 연결 정보는 쓰지 않습니다. 이것으로 숫자 128개짜리 <b>node token</b>이 완성됩니다.</p>
<p class="n10">정규화한 좌표 (−0.30, −0.14, 0.20) → 위치 벡터</p>
<p><small>자세히: {{L:pos}}, {{L:encoder}}</small></p></li>
<li><p class="h">물어서 되찾는다 <span class="rq"><b>7</b>되찾기</span></p>
<p>디코더에 위치와 채널을 물으면 값 하나가 돌아옵니다. 넣은 값과 같으면 node token에 값이 담겼다는 뜻입니다.</p>
<p class="n10">“10번 node의 자리에서 응력은?” → 213 MPa (넣은 값 212 MPa)</p>
<p><small>자세히: {{L:decoder}}, {{L:train}}</small></p></li></ol>
<h3>어느 조건을 어디에서 푸나</h3>
<ul class="pairs">
<li><b><span>1</span>모델 하나</b><span>값을 토큰으로 바꾸는 MLP 하나를 모든 채널이 함께 쓴다. 무엇의 값인지는 벡터를 더해 알려 준다</span><small>{{L:token}}, {{L:ident}}</small></li>
<li><b><span>2</span>몇 개든</b><span>값 하나마다 토큰 하나를 만들고 attention으로 하나로 모은다</span><small>{{L:token}}, {{L:attn}}, {{L:pool}}</small></li>
<li><b><span>3</span>빠진 값</b><span>0으로 채우지 않고 mask로 계산에서 뺀다</span><small>{{L:attn}}, {{L:pool}}</small></li>
<li><b><span>4</span>크기 차이</b><span>채널마다 크기를 구해 나누고, 크기는 따로 알려 준다</span><small>{{L:scale}}</small></li>
<li><b><span>5</span>지금 · 다음</b><span>채널의 상태를 나타내는 벡터를 더한다</span><small>{{L:ident}}</small></li>
<li><b><span>6</span>메쉬 무관</b><span>위치는 좌표로만 넣고, 요소의 연결 정보는 쓰지 않는다</span><small>{{L:pos}}</small></li>
<li><b><span>7</span>되찾기</b><span>위치와 채널을 물으면 값 하나를 내는 디코더를 두고, 넣은 값을 다시 맞히게 학습한다</span><small>{{L:decoder}}, {{L:train}}</small></li></ul>""")

# ---------------------------------------------------------------- lesson 6: names and states are rows of tables
rep("""<li><b>tag</b>는 이름과 상태까지 같은 채널을 구분합니다. 이름을 모르는 채널이 둘이면 둘 다 \\(\\langle\\text{unk}\\rangle\\)이기 때문입니다.</li></ul>
<h3>먼저 알아 둘 것</h3>
<dl class="terms"><dt>Embedding</dt><dd>이름마다 벡터 하나를 적어 둔 표입니다. \\(W[n]\\)은 표에서 이름 \\(n\\)의 행을 꺼낸다는 뜻이고, 표의 숫자도 학습됩니다.</dd></dl>""",
    """<li><b>tag</b>는 이름과 상태까지 같은 채널을 구분합니다. 이름을 모르는 채널이 둘이면 둘 다 \\(\\langle\\text{unk}\\rangle\\)이기 때문입니다.</li></ul>
<p>이름과 상태의 벡터는 계산해서 만들지 않습니다. 학습된 표에서 해당하는 줄을 그대로 꺼냅니다. tag만 난수에 행렬을 곱해 만듭니다.</p>
<h3>먼저 알아 둘 것</h3>
<dl class="terms"><dt>Embedding</dt><dd>이름마다 벡터 하나를 한 줄씩 적어 둔 표입니다. \\(W[n]\\)은 표에서 이름 \\(n\\)의 줄(행)을 꺼낸다는 뜻이고, 표의 숫자도 학습됩니다. 언어 모델이 단어마다 벡터를 두는 것과 같습니다.</dd></dl>
<h3>어떻게 만드나</h3>
<ol>
<li><b>이름</b>: 이름 표에는 줄이 22개 있습니다. 정해 둔 이름 21개와 “이름 모름” 하나입니다. 채널의 이름이 \\(u_x\\)이면 \\(u_x\\)의 줄을 꺼냅니다.</li>
<li><b>상태</b>: 상태 표에는 줄이 4개 있습니다. 채널의 상태가 next이면 next의 줄을 꺼냅니다.</li>
<li><b>tag</b>: 채널마다 난수 64개를 새로 뽑고, 학습된 행렬 \\(W_t\\)를 곱해 숫자 128개로 만듭니다.</li>
<li>셋을 더하면 그 채널의 <b>식별 벡터</b>입니다. 이것을 그 채널의 모든 값 토큰에 더합니다.</li></ol>""")
rep("""<h3>상태 네 가지</h3>
<table><tbody>
<tr><td>cur</td><td>주어진 현재 상태</td></tr>
<tr><td>next</td><td>구하려는 다음 상태와 그때의 하중. 정적 해석의 응답도 next</td></tr>
<tr><td>prev</td><td>현재보다 이전 상태</td></tr>
<tr><td>none</td><td>재료 물성처럼 상태가 없는 채널</td></tr></tbody></table>""",
    """<h3>상태 네 가지</h3>
<p>영상에서는 지금, 다음, 이전, 없음으로 불렀습니다.</p>
<table><thead><tr><th>상태</th><th>뜻</th><th>예</th></tr></thead><tbody>
<tr><td style="white-space:nowrap">cur (지금)</td><td>이미 주어진 현재 상태</td><td>비선형 해석에서 지금 증분의 변위</td></tr>
<tr><td style="white-space:nowrap">next (다음)</td><td>구하려는 상태와 그때의 하중</td><td>다음 증분의 변위. 정적 해석의 하중과 결과도 여기에 넣음</td></tr>
<tr><td style="white-space:nowrap">prev (이전)</td><td>현재보다 앞선 상태</td><td>이전 증분의 변위</td></tr>
<tr><td style="white-space:nowrap">none (없음)</td><td>상태가 없는 값</td><td>재료 물성, 고정 여부</td></tr></tbody></table>""")
rep("""<div class="ex"><h3>실제 표본: 브래킷의 채널 여섯 개</h3>
<table><thead><tr><th>채널</th><th>뜻</th><th>상태</th></tr></thead><tbody>
<tr><td>fixed</td><td>고정한 node면 1, 아니면 0</td><td>none</td></tr>
<tr><td>\\(F_z\\)</td><td>수직 하중</td><td>next</td></tr>
<tr><td style="white-space:nowrap">\\(u_x,\\ u_y,\\ u_z\\)</td><td>변위의 세 성분</td><td>next</td></tr>
<tr><td>\\(\\sigma_{\\text{vm}}\\)</td><td>von Mises 응력</td><td>next</td></tr></tbody></table></div>""",
    """<div class="ex"><h3>실제 표본: 브래킷의 채널 여섯 개</h3>
<table><thead><tr><th>채널</th><th>뜻</th><th>상태</th></tr></thead><tbody>
<tr><td>fixed</td><td>고정한 node면 1, 아니면 0</td><td>none (없음)</td></tr>
<tr><td>\\(F_z\\)</td><td>수직 하중</td><td>next (다음)</td></tr>
<tr><td style="white-space:nowrap">\\(u_x,\\ u_y,\\ u_z\\)</td><td>변위의 세 성분</td><td>next (다음)</td></tr>
<tr><td>\\(\\sigma_{\\text{vm}}\\)</td><td>von Mises 응력</td><td>next (다음)</td></tr></tbody></table>
<p class="note" style="margin-top:8px">브래킷은 정적 해석이라 하중과 결과가 모두 next입니다. 고정 여부는 상태가 없는 값이라 none입니다.</p></div>
<div class="ex"><h3>실제 숫자: 변위 \\(u_x\\)의 식별 벡터</h3>
<p>브래킷의 \\(u_x\\) 채널이 받는 벡터입니다. 숫자 128개 가운데 앞의 4개만 적었습니다.</p>
<table><thead><tr><th>더하는 것</th><th class="n">앞의 숫자 4개</th></tr></thead><tbody>
<tr><td>이름 표에서 꺼낸 \\(u_x\\)의 줄</td><td class="n">−0.60, 0.69, −0.24, −0.25</td></tr>
<tr><td>상태 표에서 꺼낸 next의 줄</td><td class="n">1.51, −0.56, 0.74, −1.59</td></tr>
<tr><td>tag: 난수 64개에 \\(W_t\\)를 곱한 것</td><td class="n">0.17, −0.11, −0.25, 0.04</td></tr>
<tr><td><b>합: 식별 벡터 \\(\\mathbf{e}\\)</b></td><td class="n"><b>1.08, 0.02, 0.24, −1.81</b></td></tr></tbody></table>
<p class="note" style="margin-top:8px">자리마다 세 숫자를 더하면 맨 아래 줄이 됩니다. tag로 만든 벡터는 이름의 줄보다 작아서, 크기(RMS)가 5분의 1쯤입니다. tag는 표본을 넣을 때마다 새로 뽑으므로 셋째 줄의 숫자는 그때마다 달라집니다.</p></div>""")

# ---------------------------------------------------------------- new lesson: attention from the start
ATTN = r"""<!--L attn|인코더|Attention 기본|토큰 여러 개를 어떻게 벡터 하나로 읽어 올까요?-->
<h3>말로 하면</h3>
<p>attention은 벡터 여러 개를 하나로 읽어 오는 <b>가중 평균</b>입니다. 그냥 평균은 모두를 같은 비중으로 섞지만, attention은 읽을 때마다 가중치를 계산합니다.</p>
<ol>
<li>질문 벡터(<b>query</b>)와 토큰 하나하나의 내적을 구합니다. 이것이 그 토큰의 <b>점수</b>입니다.</li>
<li>점수에 <b>softmax</b>를 적용합니다. 모두 양수이고 더하면 1인 <b>가중치</b>가 됩니다.</li>
<li>가중치만큼 토큰을 더합니다. 점수가 높은 토큰을 더 많이 읽은 벡터 하나가 나옵니다.</li></ol>
<p>이 모델은 attention을 세 곳에서 씁니다. 한 node의 채널 토큰들이 서로를 읽을 때와 그 토큰들을 하나로 모을 때({{L:pool}}), 그리고 디코더가 node token을 읽을 때({{L:decoder}})입니다. 세 곳 모두 읽을 토큰의 수가 표본마다 다릅니다.</p>
<h3>작은 예로 따라가기</h3>
<p class="note">이 절의 숫자는 손으로 따라갈 수 있게 만든 것이고, 학습된 모델의 값이 아닙니다. 영상의 예와 같은 숫자입니다.</p>
<p>숫자 2개짜리 토큰 세 개와 query 하나가 있습니다.</p>
\[\begin{aligned}\mathbf{z}_1&=(-1.4,\ 1.5)&\mathbf{z}_2&=(0.5,\ 1.8)\\ \mathbf{z}_3&=(1.6,\ 1.0)&\mathbf{q}&=(1.5,\ 0.5)\end{aligned}\]
<figure><!--FIG:attn--><figcaption>화살표는 토큰 세 개와 query입니다. 그냥 평균은 세 화살표 끝의 한가운데에 놓이고, attention의 결과는 점수가 가장 높은 \(\mathbf{z}_3\)의 끝 가까이에 놓입니다.</figcaption></figure>
<p><b>점수를 구합니다.</b> 내적은 같은 자리의 숫자끼리 곱해서 더한 값입니다.</p>
\[\begin{aligned}\mathbf{q}\cdot\mathbf{z}_1&=1.5\times(-1.4)+0.5\times1.5=-1.35\\ \mathbf{q}\cdot\mathbf{z}_2&=1.5\times0.5+0.5\times1.8=1.65\\ \mathbf{q}\cdot\mathbf{z}_3&=1.5\times1.6+0.5\times1.0=2.90\end{aligned}\]
<p>세 토큰의 길이는 거의 같습니다(1.9에서 2.1). 그래서 점수의 차이는 query와 방향이 얼마나 비슷한지에서 나옵니다.</p>
<p><b>softmax로 가중치를 만듭니다.</b> 점수마다 지수 함수를 씌우고, 그 합으로 나눕니다.</p>
<table><thead><tr><th>토큰</th><th class="n">점수</th><th class="n">exp(점수)</th><th class="n">가중치</th></tr></thead><tbody>
<tr><td>\(\mathbf{z}_1\)</td><td class="n">−1.35</td><td class="n">0.26</td><td class="n">1 %</td></tr>
<tr><td>\(\mathbf{z}_2\)</td><td class="n">1.65</td><td class="n">5.21</td><td class="n">22 %</td></tr>
<tr><td>\(\mathbf{z}_3\)</td><td class="n">2.90</td><td class="n">18.17</td><td class="n">77 %</td></tr>
<tr><td>합</td><td class="n"></td><td class="n">23.64</td><td class="n">100 %</td></tr></tbody></table>
<p style="margin-top:14px"><b>가중치만큼 더합니다.</b></p>
\[0.01\,\mathbf{z}_1+0.22\,\mathbf{z}_2+0.77\,\mathbf{z}_3\approx(1.3,\ 1.2)\]
<p>그냥 평균은 \((0.2,\ 1.4)\)입니다. attention의 결과는 77 %를 읽은 \(\mathbf{z}_3=(1.6,\ 1.0)\) 쪽으로 끌려갑니다.</p>
<h3>수식으로</h3>
<p>실제 attention은 내적을 구하기 전에 query와 토큰에 학습되는 행렬을 곱합니다. 그래서 무엇을 많이 읽을지가 학습으로 정해집니다.</p>
\[\text{점수}_j=\frac{(W_Q\,\mathbf{q})\cdot(W_K\,\mathbf{z}_j)}{\sqrt{d_h}}\]
\[\alpha_j=\frac{\exp(\text{점수}_j)}{\sum_{l=1}^{m}\exp(\text{점수}_l)}\]
\[\operatorname{Attention}(\mathbf{q};\ \mathbf{z}_1,\dots,\mathbf{z}_m)=\sum_{j=1}^{m}\alpha_j\,W_V\,\mathbf{z}_j\]
<dl class="sym">
<dt>\(\mathbf{z}_1,\dots,\mathbf{z}_m\)</dt><dd>읽을 토큰 \(m\)개. \(m\)은 그때그때 다름</dd>
<dt>\(\mathbf{q}\)</dt><dd>query. 무엇을 읽을지 정하는 벡터</dd>
<dt>\(W_Q,\ W_K\)</dt><dd>점수를 구하기 전에 query와 토큰에 곱하는 학습되는 행렬</dd>
<dt>\(W_V\)</dt><dd>더하기 전에 토큰에 곱하는 학습되는 행렬</dd>
<dt>\(d_h\)</dt><dd>행렬을 곱한 뒤의 벡터 길이. 이 모델에서는 32</dd>
<dt>\(\text{점수}_j\)</dt><dd>토큰 \(j\)의 점수. 클수록 많이 읽음</dd>
<dt>\(\alpha_j\)</dt><dd>토큰 \(j\)의 가중치. 모두 양수이고 더하면 1</dd></dl>
<p style="margin-top:14px">작은 예는 세 행렬을 곱하지 않고 \(\sqrt{d_h}\)로 나누지도 않은, 가장 단순한 경우입니다.</p>
<h3>여러 벌로 한다: multi-head</h3>
<p>이 계산을 서로 다른 행렬로 여러 벌 나란히 하는 것이 multi-head attention입니다. 한 벌을 <b>head</b>라 부릅니다. head마다 행렬이 달라서, 같은 토큰들을 보고도 서로 다른 것을 읽습니다. 이 모델은 head가 4개이고, head 하나의 결과는 숫자 32개입니다. 네 결과를 이어 붙인 128개에 행렬을 한 번 더 곱합니다.</p>
\[\operatorname{MHA}(\mathbf{q},\ Z,\ M)=W_O\,\big[\,\text{head}_1,\ \text{head}_2,\ \text{head}_3,\ \text{head}_4\,\big]\]
<dl class="sym">
<dt>\(Z\)</dt><dd>읽을 토큰들을 쌓은 것</dd>
<dt>\(M\)</dt><dd>mask. 토큰마다 읽으면 1, 읽지 않으면 0</dd>
<dt>\(W_O\)</dt><dd>head 4개의 결과를 합치는 학습되는 행렬</dd>
<dt>\(\operatorname{MHA}\)</dt><dd>head 4개로 하는 attention. 결과는 숫자 \(d\)개</dd></dl>
<p class="note" style="margin-top:10px">실제 구현은 행렬을 곱할 때마다 학습되는 벡터(bias)도 하나씩 더합니다. 식에서는 생략했습니다.</p>
<h3>self-attention과 cross-attention</h3>
<ul>
<li><b>self-attention</b>은 토큰들이 서로를 읽는 것입니다. 토큰 하나하나가 차례로 query가 되어 모든 토큰을 읽습니다. 토큰마다 새 벡터가 하나씩 나오므로 토큰 수는 그대로입니다.</li>
<li><b>cross-attention</b>은 따로 둔 query가 토큰들을 읽는 것입니다. query 하나에 벡터 하나가 나옵니다.</li></ul>
<table><thead><tr><th>이 모델에서</th><th>읽는 쪽</th><th>읽히는 토큰</th></tr></thead><tbody>
<tr><td>채널끼리 읽기 ({{L:pool}})</td><td>한 node의 토큰 각각</td><td>같은 node의 토큰들 (self)</td></tr>
<tr><td>하나로 모으기 ({{L:pool}})</td><td>학습된 query 2개</td><td>한 node의 토큰들 (cross)</td></tr>
<tr><td>디코더 ({{L:decoder}})</td><td>위치와 채널로 만든 query</td><td>모든 node token (cross)</td></tr></tbody></table>
<h3>mask: 읽지 말아야 할 토큰</h3>
<p>값이 없는 채널의 토큰은 읽으면 안 됩니다. 그런 토큰은 softmax 전에 점수를 \(-\infty\)로 둡니다. \(\exp(-\infty)=0\)이므로 가중치가 정확히 0이 되고, 나머지 토큰의 가중치는 합이 다시 1이 됩니다.</p>
<p>작은 예에서 \(\mathbf{z}_2\)를 가리면 가중치는 1 %, 0, 99 %가 됩니다. 토큰 자리에 0을 넣는 것과는 다릅니다. 0을 넣으면 그 0도 가중치를 받아 결과에 섞이지만, mask로 가린 토큰은 결과에 아무 영향도 주지 않습니다.</p>
<div class="why"><h4>왜 attention인가</h4><ul>
<li>토큰이 몇 개든 결과는 벡터 하나입니다. 채널이 1개인 표본과 15개인 표본을 같은 계산으로 다룹니다.</li>
<li>토큰의 순서에 기대지 않습니다. 순서를 바꿔도 결과가 같습니다.</li>
<li>무엇을 더 읽을지를 학습합니다. 그냥 평균은 모든 토큰을 언제나 같은 비중으로 섞습니다.</li>
<li>빠진 값을 mask로 정확히 뺄 수 있습니다.</li></ul></div>
<div class="ex"><h3>실제 숫자: 브래킷의 10번 node, head마다 다른 가중치</h3>
<p>토큰을 모으는 첫째 query가 토큰 7개에 준 가중치입니다. 단위는 %입니다.</p>
<table><thead><tr><th>토큰</th><th class="n">head 1</th><th class="n">head 2</th><th class="n">head 3</th><th class="n">head 4</th><th class="n">평균</th></tr></thead><tbody>
<tr><td>빈 토큰</td><td class="n">3.3</td><td class="n">8.1</td><td class="n">0.4</td><td class="n">4.8</td><td class="n">4.2</td></tr>
<tr><td>고정</td><td class="n">0.1</td><td class="n">8.7</td><td class="n">0.0</td><td class="n">8.4</td><td class="n">4.3</td></tr>
<tr><td>하중 \(F_z\)</td><td class="n">10.1</td><td class="n">13.9</td><td class="n">5.8</td><td class="n">6.4</td><td class="n">9.0</td></tr>
<tr><td>변위 \(u_x\)</td><td class="n">0.4</td><td class="n">19.8</td><td class="n">11.6</td><td class="n">21.8</td><td class="n">13.4</td></tr>
<tr><td>변위 \(u_y\)</td><td class="n">0.6</td><td class="n">20.1</td><td class="n">0.3</td><td class="n">5.7</td><td class="n">6.7</td></tr>
<tr><td>변위 \(u_z\)</td><td class="n">0.6</td><td class="n">16.0</td><td class="n">7.1</td><td class="n">47.1</td><td class="n">17.7</td></tr>
<tr><td>응력 \(\sigma_{\text{vm}}\)</td><td class="n"><b>84.8</b></td><td class="n">13.6</td><td class="n"><b>74.8</b></td><td class="n">5.8</td><td class="n"><b>44.7</b></td></tr></tbody></table>
<p class="note" style="margin-top:8px">head 1과 3은 응력을, head 4는 변위 \(u_z\)를 주로 읽고, head 2는 고르게 읽습니다. 넷을 평균하면 응력이 45 %로 가장 큽니다. 점수에서 이 가중치가 나오는 계산은 {{L:pool}}에 있습니다.</p></div>
<p class="sum"><b>정리</b>attention은 점수로 가중치를 정하는 가중 평균입니다. 토큰이 몇 개든 벡터 하나를 내고, 무엇을 많이 읽을지는 학습됩니다.</p>

"""
rep("""<!--L pool|인코더|하나로 모으기|채널이 몇 개든 어떻게 벡터 하나로 모을까요?-->""",
    ATTN + """<!--L pool|인코더|하나로 모으기|채널이 몇 개든 어떻게 벡터 하나로 모을까요?-->""")

# ---------------------------------------------------------------- pooling: attention is explained one lesson earlier; real scores
rep("""<dt>Attention</dt><dd>토큰 \\(\\mathbf{z}_1,\\dots,\\mathbf{z}_m\\)을 질문 벡터 \\(\\mathbf{q}\\)와의 관련도로 가중 평균하는 연산입니다. 가중치 \\(\\alpha_j\\)는 모두 더하면 1입니다.
\\[\\alpha_j=\\frac{\\exp(\\mathbf{q}\\cdot\\mathbf{z}_j/\\sqrt{d})}{\\sum_{l=1}^{m}\\exp(\\mathbf{q}\\cdot\\mathbf{z}_l/\\sqrt{d})}\\]
\\[\\operatorname{Attention}(\\mathbf{q};\\ \\mathbf{z}_1,\\dots,\\mathbf{z}_m)=\\sum_{j=1}^{m}\\alpha_j\\,\\mathbf{z}_j\\]
실제로는 \\(\\mathbf{q}\\)와 \\(\\mathbf{z}\\)에 학습되는 행렬을 곱하고 이 계산을 4벌(head) 나란히 합니다. 이것을 \\(\\operatorname{MHA}(\\mathbf{q},Z,M)\\)으로 적습니다. \\(Z\\)는 읽을 토큰들이고 \\(M\\)은 mask입니다.</dd>""",
    """<dt>Attention</dt><dd>query가 토큰마다 점수를 매겨 가중 평균하는 연산입니다. 계산 방법은 {{L:attn}}에 있습니다. head 4개로 하는 attention을 \\(\\operatorname{MHA}(\\mathbf{q},Z,M)\\)으로 적습니다. \\(Z\\)는 읽을 토큰들이고 \\(M\\)은 mask입니다.</dd>""")
rep("""<div class="ex"><h3>실제 숫자: <span class="nn">node 10</span>의 토큰 7개와 가중치</h3>""",
    """<div class="ex"><h3>실제 숫자: 10번 node, 점수에서 가중치까지</h3>
<p>첫째 query의 첫 번째 head가 토큰 7개에 매긴 점수와, softmax를 거친 가중치입니다.</p>
<table><thead><tr><th>토큰</th><th class="n">점수</th><th class="n">exp(점수)</th><th class="n">가중치</th></tr></thead><tbody>
<tr><td>빈 토큰</td><td class="n">0.58</td><td class="n">1.80</td><td class="n">3.3 %</td></tr>
<tr><td>고정</td><td class="n">−2.83</td><td class="n">0.06</td><td class="n">0.1 %</td></tr>
<tr><td>하중 \\(F_z\\)</td><td class="n">1.69</td><td class="n">5.44</td><td class="n">10.1 %</td></tr>
<tr><td>변위 \\(u_x\\)</td><td class="n">−1.65</td><td class="n">0.19</td><td class="n">0.4 %</td></tr>
<tr><td>변위 \\(u_y\\)</td><td class="n">−1.11</td><td class="n">0.33</td><td class="n">0.6 %</td></tr>
<tr><td>변위 \\(u_z\\)</td><td class="n">−1.10</td><td class="n">0.33</td><td class="n">0.6 %</td></tr>
<tr><td>응력 \\(\\sigma_{\\text{vm}}\\)</td><td class="n"><b>3.82</b></td><td class="n">45.60</td><td class="n"><b>84.8 %</b></td></tr>
<tr><td>합</td><td class="n"></td><td class="n">53.76</td><td class="n">100 %</td></tr></tbody></table>
<p class="note" style="margin-top:8px">가중치는 exp(점수)를 합 53.76으로 나눈 값입니다. 점수는 소수 둘째 자리까지만 적었습니다. 응력 토큰의 점수가 가장 높아 이 head는 가중치의 85 %를 응력에 줍니다. 다른 head는 다른 토큰을 읽고({{L:attn}}의 표), head 4개를 평균하면 응력 45 %, 변위 \\(u_z\\) 18 %, 변위 \\(u_x\\) 13 % 순입니다.</p></div>
<div class="ex"><h3>실제 숫자: <span class="nn">node 10</span>의 토큰 7개와 가중치</h3>""")

# ---------------------------------------------------------------- decoder, example, notation
rep("""<p>block 두 개를 차례로 지납니다.</p>""", """<p>query가 node token들을 cross-attention으로 읽습니다({{L:attn}}). block 두 개를 차례로 지납니다.</p>""")
rep("""<p class="goal">공개 데이터셋 ex10의 검증 표본 하나입니다. \\(N=5{,}002\\), \\(K=6\\)입니다. 볼트 구멍을 고정하고 귀 부분에 수직 하중을 준 정적 해석입니다.</p>""",
    """<p class="goal">제트 엔진 브래킷의 정적 구조해석입니다. 볼트 구멍의 node 131개를 고정하고, 귀 부분의 node 93개에 수직 하중 35.6 kN을 주었습니다. 결과는 변위 세 성분과 von Mises 응력입니다. 공개 데이터셋 DeepJEB(이 연구의 ex10)의 검증 표본 하나이고, \\(N=5{,}002\\), \\(K=6\\)입니다.</p>""")
rep("""<p>신경망 용어는 토큰과 MLP가 {{L:token}}, Embedding이 {{L:ident}}, Attention과 Block이 {{L:pool}}에 있습니다.</p>""",
    """<p>신경망 용어는 토큰과 MLP가 {{L:token}}, Embedding이 {{L:ident}}, Attention이 {{L:attn}}, Block이 {{L:pool}}에 있습니다.</p>""")

# ---------------------------------------------------------------- last lesson: the same short names
for a, b in (("<li><b><span>2</span>물리량의 종류와 개수</b><span>값마다 토큰 하나를 만들어,", "<li><b><span>2</span>몇 개든</b><span>값마다 토큰 하나를 만들어,"),
             ("<li><b><span>4</span>값의 크기</b><span>채널 크기", "<li><b><span>4</span>크기 차이</b><span>채널 크기"),
             ("<li><b><span>5</span>지금과 다음</b><span>상태 벡터를", "<li><b><span>5</span>지금 · 다음</b><span>상태 벡터를"),
             ("<li><b><span>6</span>형상, 메쉬, 해석 방법</b><span>좌표와 값만", "<li><b><span>6</span>메쉬 무관</b><span>좌표와 값만"),
             ("<li><b><span>7</span>다시 꺼내기</b><span>디코더에 물어", "<li><b><span>7</span>되찾기</b><span>디코더에 물어")):
    rep(a, b)

P.write_text(s, encoding="utf8", newline="\n")
print("ok", len(s))
