# adds the lesson "interp" (interpolating decoder, paper Sec. 2.6 of 2026-12-23) to output/artifact_ucae/page.src.html and links it
import io, sys
P = r'c:/Users/Lee/Desktop/Huni/Foundation_model/output/artifact_ucae/page.src.html'
s = io.open(P, encoding='utf8').read()
assert '<!--L interp|' not in s
LES = r'''<!--L interp|결과|보간 디코더|인코더에 넣지 않은 자리의 값은 어떻게 읽을까요?-->
<h3>말로 하면</h3>
<p>{{L:limits}}에서 본 약점이 있습니다. node의 절반만 인코더에 넣고 나머지 자리를 물으면 오차가 큽니다. 디코더는 넣은 node의 자리에서만 묻는 연습을 했습니다. 그 밖의 자리에서는 node token 사이를 보간해야 하는데, 이것을 잘하지 못합니다.</p>
<p>그래서 넣지 않은 자리를 읽는 디코더를 하나 더 둡니다. <b>보간 디코더(interpolating decoder)</b>입니다. token을 보간하지 않고, <b>되찾은 값을 보간합니다.</b></p>
<ol>
<li>묻는 자리에서 가까운, 인코더에 넣은 node 24개를 찾습니다.</li>
<li>지금까지의 디코더로 그 node들의 값을 되찾습니다. 넣은 node의 자리에서는 이 디코더가 정확합니다.</li>
<li>그 값들에 다항식을 맞춰 묻는 자리의 값을 읽습니다. 맞추는 방법을 바꿔 가며 후보를 다섯 개 만듭니다.</li>
<li>작은 attention network가 후보마다 비중을 정하고, 작은 보정값을 더합니다.</li></ol>
<p>지금까지의 디코더는 바꾸지 않습니다. 넣은 node의 자리는 계속 그 디코더가 읽습니다. 아래에서는 둘을 구별하려고 지금까지의 디코더를 <b>node 디코더</b>라고 부릅니다.</p>
<h3>먼저 알아 둘 것</h3>
<dl class="terms">
<dt>보간</dt><dd>값을 아는 자리들 사이에 있는 자리의 값을 정하는 것입니다.</dd>
<dt>가중 최소제곱 다항식</dt><dd>점 여러 개를 가장 가깝게 지나가는 1차식이나 2차식을 구하는 방법입니다. 점마다 가중치를 주어, 가중치가 큰 점일수록 더 가깝게 지나가게 합니다. 가중치를 묻는 자리에서의 거리로 정하는 것을 moving least squares라고 부릅니다.</dd>
<dt>잔차</dt><dd>이웃의 값에서, 다항식이 그 이웃의 자리에서 주는 값을 뺀 것입니다. 다항식이 그 이웃에서 얼마나 빗나갔는지를 나타냅니다.</dd></dl>
<h3>1. 이웃과 가중치</h3>
<p>묻는 것은 위치 \(\hat{\mathbf{x}}\)와 채널 \(k\)입니다. 이웃은 인코더에 넣은 node 가운데 채널 \(k\)의 값이 있고 \(\hat{\mathbf{x}}\)에 가장 가까운 24개입니다. 일부 node에만 있는 채널은 그 node들 사이에서만 보간하게 됩니다.</p>
\[g_i=\sinh\hat v_k(\hat{\mathbf{x}}_i),\qquad \boldsymbol{\xi}_i=\frac{\hat{\mathbf{x}}_i-\hat{\mathbf{x}}}{\rho_q}\]
\[\omega_i=\frac{1}{Z}\,\frac{\exp(-4|\boldsymbol{\xi}_i|^2)}{|\boldsymbol{\xi}_i|^2+\varepsilon}\]
<dl class="sym">
<dt>\(g_i\)</dt><dd>이웃 \(i\)의 자리에서 node 디코더가 되찾은 값. 크기 \(s_k\)로 나눈 단위 ({{L:decoder}})</dd>
<dt>\(\hat v_k\)</dt><dd>node 디코더가 내는 눌린 값. \(\sinh\)로 누르기를 되돌림</dd>
<dt>\(\rho_q\)</dt><dd>가장 먼 이웃까지의 거리</dd>
<dt>\(\boldsymbol{\xi}_i\)</dt><dd>묻는 자리에서 본 이웃의 상대 위치. \(\rho_q\)로 나누어 길이가 1 이하</dd>
<dt>\(\omega_i\)</dt><dd>이웃 \(i\)의 가중치. \(Z\)는 가중치의 합을 1로 만드는 수, \(\varepsilon=10^{-6}\)</dd></dl>
<p style="margin-top:14px">가까운 이웃일수록 가중치가 큽니다. 묻는 자리가 이웃 하나에 다가가면 그 이웃의 가중치가 1에 가까워지고, 맞춘 식은 그 이웃의 값을 지나갑니다. 크기는 디코더가 맞힌 \(\hat s_k\)가 아니라, 넣은 node에서 구해 저장해 둔 \(s_k\)를 씁니다.</p>
<h3>2. 후보 다섯 개</h3>
\[p=c^\star_1,\qquad \mathbf{c}^\star=\arg\min_{\mathbf{c}}\sum_i\omega_i\big(g_i-\mathbf{c}^{\top}\mathbf{m}_D(\boldsymbol{\xi}_i)\big)^2\]
<dl class="sym">
<dt>\(\mathbf{m}_D\)</dt><dd>차수 \(D\)인 다항식의 항. 1차는 \((1,x,y,z)\), 2차는 여기에 \(x^2,y^2,z^2,xy,yz,zx\)를 더함. \(x,y,z\)는 \(\boldsymbol{\xi}\)의 성분</dd>
<dt>\(\mathbf{c}^\star\)</dt><dd>이웃의 값을 가중치만큼 가깝게 지나가는 다항식의 계수</dd>
<dt>\(p\)</dt><dd>그 다항식을 묻는 자리(\(\boldsymbol{\xi}=0\))에서 읽은 값. 상수항 \(c^\star_1\)과 같음</dd></dl>
<table style="margin-top:14px"><thead><tr><th>후보</th><th>만드는 방법</th><th>두는 이유</th></tr></thead><tbody>
<tr><td>\(p_1\)</td><td>1차식. 가까운 이웃 16개</td><td>값이 급하게 바뀌는 곳에서 덜 넘침</td></tr>
<tr><td>\(p_2\)</td><td>값을 \(\operatorname{asinh}(g/3)\)로 눌러 놓고 맞춘 1차식. \(3\sinh\)로 되돌림</td><td>유난히 큰 이웃 몇 개에 덜 끌려감</td></tr>
<tr><td>\(p_3\)</td><td>2차식. 이웃 24개</td><td>매끄러운 채널에서 정확함</td></tr>
<tr><td>\(p_4\)</td><td>눌러 놓고 맞춘 2차식</td><td>\(p_2\)와 같음</td></tr>
<tr><td>\(p_5\)</td><td>node 디코더에 묻는 자리를 그대로 물은 값</td><td>이웃 없이 얻는 값. 빼고 학습해도 평균 오차는 3.7 %로 거의 같았음</td></tr></tbody></table>
<p style="margin-top:14px">다항식을 맞추는 데에는 학습되는 것이 없습니다. \(\sinh\)는 넘친 값을 더 크게 키우므로, 눌러서 맞춘 결과는 이웃의 값 범위를 위아래로 절반씩 넓힌 구간 안에 둡니다. 이웃이 12개보다 적으면 2차 항을, 5개보다 적으면 1차 항도 뺍니다.</p>
<h3>3. 비중과 보정</h3>
\[\frac{\hat y_k(\hat{\mathbf{x}})}{s_k}=\sum_{m=1}^{5}\pi_m\,p_m+\tau\,(1-\lambda)\Big(\sum_i\alpha_i\,\eta_i+\beta\Big)\]
\[\tau^2=\sum_i\omega_i\,r_i^2,\qquad \lambda=\max_i\omega_i,\qquad \eta_i=\frac{r_i}{\tau}\]
<dl class="sym">
<dt>\(\pi_m\)</dt><dd>후보 \(m\)의 비중. 양수이고 다섯 개의 합이 1</dd>
<dt>\(r_i\)</dt><dd>1차식 \(p_1\)의 잔차. 이웃 \(i\)에서 \(p_1\)의 식이 빗나간 양</dd>
<dt>\(\tau\)</dt><dd>그 잔차의 크기. 이웃의 값이 1차식에 가까우면 작음</dd>
<dt>\(\lambda\)</dt><dd>가장 큰 가중치. 묻는 자리가 이웃 위에 오면 1에 가까워짐</dd>
<dt>\(\eta_i\)</dt><dd>\(\tau\)로 나눈 잔차. \(\pm10\)을 넘지 않게 자름</dd>
<dt>\(\alpha_i,\ \beta\)</dt><dd>network가 내는 보정의 계수</dd></dl>
<p style="margin-top:14px">\(\pi_m\), \(\alpha_i\), \(\beta\)는 작은 attention network가 냅니다. 보정은 \(\tau\)를 단위로 재므로, 이웃의 값이 위치의 1차식에 가까운 곳에서는 작고, 그렇지 않은 곳에서만 커질 수 있습니다. 묻는 자리가 넣은 node에 다가가면 \(\tau(1-\lambda)\)가 0이 되어 node 디코더의 값과 같아집니다.</p>
<p>network는 이웃마다 토큰 하나, 묻는 자리에 토큰 하나를 읽습니다.</p>
<ul>
<li><b>이웃 토큰.</b> 이웃의 상대 위치, 거리, 가중치를 넣은 MLP와, 잔차 세 가지와 눌린 값 \(\operatorname{asinh}(g_i/3)\)를 넣은 MLP의 합입니다.</li>
<li><b>query 토큰.</b> 후보들 사이의 차이 \(p_m-p_1\)과 잔차의 크기를 넣은 MLP입니다.</li>
<li><b>계산.</b> self-attention block({{L:attn}}) 두 개를 지납니다. 폭 96, head 4개입니다. query 토큰에서 \(\pi_1,\dots,\pi_5\)(softmax)와 \(\beta\)를, 이웃 \(i\)의 토큰에서 \(\alpha_i\)를 냅니다. 파라미터는 218,695개입니다.</li>
<li><b>넣지 않는 것.</b> 이름, 상태, tag는 넣지 않습니다. 채널이 무엇인지는 node 디코더가 되찾은 값을 통해서만 들어갑니다. 그래서 network 하나를 모든 채널과 데이터셋에 씁니다.</li></ul>
<h3>4. 학습 없이 쓰는 규칙 두 가지</h3>
<ul>
<li><b>값이 몇 가지뿐인 채널.</b> 고정 표시, 부품 번호, 재료 상수는 한 표본 안에서 값이 몇 가지뿐이고, 그 사이의 값은 뜻이 없습니다. 넣은 node에서 채널의 값이 8가지 이하이면 그 값들을 크기 \(s_k\)와 함께 저장해 둡니다. 이웃의 값 \(g_i\)를 가장 가까운 저장값으로 옮긴 뒤 계산하고, 결과도 이웃에 있는 값 가운데 가장 가까운 것으로 옮깁니다. 이름을 보지 않고 값만 보고 정하는 규칙입니다.</li>
<li><b>물체가 여러 개인 해석.</b> 두 물체가 가까이 있으면 변위와 응력이 물체 사이에서 끊기는데, 가까운 node는 양쪽 물체에 다 있습니다. 묻는 자리가 어느 물체에 있는지 알면, 이웃을 그 물체 안에서만 찾습니다. 그 물체에 채널의 값이 있는 node가 5개보다 적으면 제한하지 않습니다. 물체는 메쉬에서 서로 이어진 덩어리로 정하며, 이웃을 찾을 때만 쓰고 network에는 넣지 않습니다.</li></ul>
<p class="note">물체를 나누는 데에는 메쉬의 연결 정보를 씁니다. 인코더와 node 디코더는 여전히 좌표와 값만 씁니다.</p>
<h3>학습</h3>
<p>인코더와 node 디코더는 {{L:train}}대로 학습을 마친 뒤 고정합니다. 작은 network만 학습합니다.</p>
<ul>
<li>항목마다 node의 30 %에서 90 % 사이(최대 8,192개)를 골라 인코더에 넣습니다.</li>
<li>나머지 node 가운데 최대 128개의 자리에서, 채널을 합쳐 최대 320번 묻습니다.</li>
<li>loss는 정답과의 차이의 절댓값을 크기로 나눈 것입니다. 항목과 채널의 쌍마다 평균한 뒤 다시 평균하므로, 몇 개 node에만 있는 채널도 같은 무게로 셉니다.</li>
<li>network의 마지막 층은 0에서 시작합니다. 그래서 학습은 후보 다섯 개의 평균, 보정 없음에서 출발합니다.</li>
<li>12,000 step, 한 번에 8개 항목, AdamW, 학습률 \(10^{-3}\)입니다. 일곱 데이터셋에 network 하나를 학습합니다.</li>
<li>규칙 두 가지는 학습에는 쓰지 않고, 학습된 network로 값을 읽을 때만 씁니다.</li></ul>
\[\mathcal{L}_{\text{int}}=\operatorname*{mean}_{(j,k)}\ \operatorname*{mean}_{\hat{\mathbf{x}}}\ \frac{|\hat y_k(\hat{\mathbf{x}})-y_k(\hat{\mathbf{x}})|}{s_k}\]
<p>\((j,k)\)는 항목 \(j\)와 채널 \(k\)의 쌍이고, \(\hat{\mathbf{x}}\)는 그 쌍에서 물은 자리입니다.</p>
<h3>보간 디코더 전체를 순서대로</h3>
<div class="algo"><p class="cap">알고리즘 4 · 보간 디코더 (query 하나)</p>
<p><b>입력</b> 위치 \(\hat{\mathbf{x}}\), 채널 \(k\), 넣은 node의 token \(H\), 크기 \(s_k\), 저장값(값이 8가지 이하인 채널만)</p>
<p><b>출력</b> 값 \(\hat y_k(\hat{\mathbf{x}})\)</p>
<ol>
<li><b>if</b> \(\hat{\mathbf{x}}\)가 넣은 node의 자리 <b>then return</b> node 디코더의 값. 저장값이 있으면 가장 가까운 저장값으로 옮긴다 <em>알고리즘 2</em></li>
<li>이웃 \(i=1,\dots,24\): 채널 \(k\)가 있는, 넣은 node 가운데 가장 가까운 것</li>
<li>\(g_i=\sinh\hat v_k(\hat{\mathbf{x}}_i)\), \(p_5=\sinh\hat v_k(\hat{\mathbf{x}})\) <em>node 디코더</em></li>
<li><b>if</b> 저장값이 있음 <b>then</b> \(g_i\)를 가장 가까운 저장값으로 옮긴다</li>
<li>가중치 \(\omega_i\), 다항식 \(p_1,\dots,p_4\)와 그 잔차</li>
<li>\(\tau,\ \lambda,\ \eta_i\)</li>
<li>\(\pi_1,\dots,\pi_5,\ \beta,\ \alpha_1,\dots,\alpha_{24}\leftarrow\) attention network (토큰 25개)</li>
<li>\(\hat y=\sum_m\pi_mp_m+\tau(1-\lambda)\big(\sum_i\alpha_i\eta_i+\beta\big)\)</li>
<li><b>if</b> 저장값이 있음 <b>then</b> \(\hat y\)를 이웃에 있는 값 가운데 가장 가까운 것으로 옮긴다</li>
<li><b>return</b> \(s_k\,\hat y\)</li></ol></div>
<div class="why"><h4>왜 이렇게 했나</h4><ul>
<li><b>token이 아니라 값을 보간합니다.</b> 넣은 node의 자리에서는 node 디코더가 정확합니다. 그 값들 사이를 잇는 일은 token 사이를 잇는 일보다 쉽고, 매끄러운 채널에서는 학습 없이도 됩니다.</li>
<li><b>후보를 여러 개 둡니다.</b> 다항식 하나는 차수를 정해야 하고, 값이 끊기는 곳과 뾰족한 곳에서 서로 다른 차수가 맞습니다. 자리마다 network가 고르게 합니다.</li>
<li><b>network는 작고, 이름을 받지 않습니다.</b> 하는 일이 후보를 섞는 것뿐이므로 채널이 무엇인지 알 필요가 없습니다. 그래서 채널과 데이터셋이 달라도 하나로 씁니다.</li>
<li><b>인코더와 node 디코더는 고정합니다.</b> 넣은 node에서의 복원은 그대로 남습니다.</li>
<li><b>규칙은 학습하지 않습니다.</b> 값이 몇 가지뿐이라는 것과 물체가 나뉜다는 것은 정확히 알 수 있는 사실이라, network가 배우게 두지 않고 그대로 적용합니다.</li></ul></div>
<div class="ex"><h3>실제 숫자: 브래킷의 3441번 node</h3>
<p>영상의 브래킷에서 node 5,002개 가운데 2,501개만 인코더에 넣었습니다. 3441번은 넣지 않은 node이고, 묻는 채널은 응력입니다. 응력이 큰 곳에 있는, 넣지 않은 node 가운데 보간 디코더의 오차가 중간인 node를 골랐습니다. 넣은 절반에서 구한 크기는 \(s=78.3\) MPa입니다.</p>
<table><thead><tr><th>가까운 이웃</th><th class="n">가중치</th><th class="n">되찾은 값</th><th class="n">정답</th></tr></thead><tbody>
<tr><td>2.3 mm</td><td class="n">53 %</td><td class="n">391</td><td class="n">390</td></tr>
<tr><td>3.9 mm</td><td class="n">13 %</td><td class="n">182</td><td class="n">182</td></tr>
<tr><td>4.7 mm</td><td class="n">7 %</td><td class="n">415</td><td class="n">418</td></tr>
<tr><td>4.8 mm</td><td class="n">7 %</td><td class="n">576</td><td class="n">583</td></tr>
<tr><td>4.9 mm</td><td class="n">6 %</td><td class="n">201</td><td class="n">201</td></tr>
<tr><td>5.1 mm</td><td class="n">5 %</td><td class="n">297</td><td class="n">298</td></tr></tbody></table>
<p class="note" style="margin-top:10px">값은 MPa입니다. 이웃 24개 가운데 가까운 6개이고, 이 6개가 가중치의 91 %를 차지합니다. 가장 먼 이웃은 11.2 mm 떨어져 있습니다.</p>
<table style="margin-top:14px"><thead><tr><th>후보</th><th class="n">값 (MPa)</th><th class="n">비중</th></tr></thead><tbody>
<tr><td>\(p_1\) 1차식</td><td class="n">352</td><td class="n">2 %</td></tr>
<tr><td>\(p_2\) 1차식, 눌러서</td><td class="n">338</td><td class="n">1 %</td></tr>
<tr><td>\(p_3\) 2차식</td><td class="n">360</td><td class="n">85 %</td></tr>
<tr><td>\(p_4\) 2차식, 눌러서</td><td class="n">349</td><td class="n">10 %</td></tr>
<tr><td>\(p_5\) 그대로 물은 값</td><td class="n">262</td><td class="n">1 %</td></tr>
<tr><td><b>섞은 값</b></td><td class="n">357</td><td class="n"></td></tr>
<tr><td><b>보정을 더한 결과</b></td><td class="n"><b>356</b></td><td class="n"></td></tr>
<tr><td>정답</td><td class="n">414</td><td class="n"></td></tr></tbody></table>
<p style="margin-top:14px">node 디코더에 그대로 물으면 262 MPa로 정답보다 37 % 낮고, 보간 디코더는 356 MPa로 14 % 낮습니다. 넣지 않은 node 2,501개 전체에서 응력의 상대 \(L_1\) 오차는 다음과 같습니다.</p>
<table><thead><tr><th>읽는 방법</th><th class="n">오차</th></tr></thead><tbody>
<tr><td>node 디코더에 그대로 물음</td><td class="n">21.2 %</td></tr>
<tr><td>가장 가까운 이웃의 값을 그대로 씀</td><td class="n">15.3 %</td></tr>
<tr><td>2차식 \(p_3\) 하나</td><td class="n">7.9 %</td></tr>
<tr><td>보간 디코더</td><td class="n">7.7 %</td></tr>
<tr><td>참고: 넣은 node에서 node 디코더</td><td class="n">0.5 %</td></tr></tbody></table></div>
<h3>일곱 데이터셋의 결과</h3>
<p>검증 항목마다 node의 절반을 무작위로 골라 인코더에 넣고, 나머지 절반(최대 20,000개)에서 모든 채널을 물었습니다. 데이터셋마다 최대 40개 항목(ex1은 1개)이고, 값이 모두 0이거나 넣은 node 5개 미만에만 있는 채널을 빼면 채널은 54개입니다. 숫자는 상대 \(L_1\) 오차(%)를 데이터셋의 채널에 걸쳐 평균한 것입니다.</p>
\[\text{오차}_k=\frac{\sum|\hat y-y|}{\sum|y|}\]
<table><thead><tr><th>데이터셋<br>채널 수</th><th class="n">그대로<br>물음</th><th class="n">2차식<br>하나</th><th class="n">보간<br>디코더</th><th class="n">규칙<br>까지</th></tr></thead><tbody>
<tr><td>ex1 · 10</td><td class="n">2.76</td><td class="n">6.70</td><td class="n">1.76</td><td class="n">0.64</td></tr>
<tr><td>ex2 · 13</td><td class="n">7.61</td><td class="n">2.59</td><td class="n">1.58</td><td class="n">1.12</td></tr>
<tr><td>ex5 · 10</td><td class="n">22.45</td><td class="n">13.64</td><td class="n">7.74</td><td class="n">3.85</td></tr>
<tr><td>ex6 · 9</td><td class="n">5.13</td><td class="n">1.45</td><td class="n">1.44</td><td class="n">1.44</td></tr>
<tr><td>ex8 · 1</td><td class="n">20.60</td><td class="n">4.85</td><td class="n">4.85</td><td class="n">4.85</td></tr>
<tr><td>ex9 · 5</td><td class="n">8.10</td><td class="n">1.39</td><td class="n">1.39</td><td class="n">1.39</td></tr>
<tr><td>ex10 · 6</td><td class="n">20.59</td><td class="n">12.80</td><td class="n">6.07</td><td class="n">5.22</td></tr>
<tr><td><b>평균</b></td><td class="n"><b>12.46</b></td><td class="n"><b>6.20</b></td><td class="n"><b>3.55</b></td><td class="n"><b>2.64</b></td></tr></tbody></table>
<p class="note" style="margin-top:10px">“규칙까지”는 보간 디코더에 규칙 두 가지를 함께 쓴 값입니다. 2차식 하나에 규칙 두 가지를 쓰면 평균 3.03 %입니다. 넣은 node에서 node 디코더의 오차는 평균 1.25 %이고, 저장값 규칙을 쓰면 0.92 %입니다.</p>
<ul style="margin-top:14px">
<li><b>채널 54개 모두에서</b> 그대로 물은 것보다 나아졌습니다. 평균은 12.46 %에서 2.64 %가 됩니다.</li>
<li><b>이득의 대부분은 학습 없이 나옵니다.</b> 2차식 하나로 6.20 %, 규칙 두 가지를 더하면 3.03 %입니다. network는 규칙이 없을 때 가장 값어치가 있습니다(6.20 % → 3.55 %).</li>
<li><b>{{L:limits}}와 같은 지표로 보면</b> 상대 \(L_2\) 오차의 중앙값이 그대로 물으면 12.0 %, 보간 디코더로 3.3 %, 규칙까지 쓰면 2.9 %입니다. 넣은 node에서는 2.0 %입니다. 채널과 항목의 수가 {{L:limits}}의 표와 달라 숫자가 조금 다릅니다.</li>
<li><b>물체가 둘인 ex5</b>에서 이웃을 같은 물체 안에서만 찾으면, 같은 network로 변위 \(u_x\)의 오차가 8.46 %에서 2.60 %로, 응력이 11.16 %에서 6.48 %로 줄어듭니다.</li>
<li><b>Ariadne 벤치마크</b>({{L:variant}}의 변형 모델 위에 올림)에서는 넣지 않은 node의 오차가 선형 재료에서 3.32 %가 1.46 %로, 고무에서 6.30 %가 4.45 %로 줄었습니다. 이 표는 더 긴 학습이 끝나면 바뀔 수 있습니다.</li></ul>
<h3>한계</h3>
<ul>
<li><b>넣은 node 사이에 숨은 봉우리는 되찾지 못합니다.</b> 이 브래킷에서 응력이 가장 큰 4995번 node는 정답이 664 MPa인데, 이웃 24개에서 되찾은 값이 모두 341 MPa 이하라서 338 MPa로 읽습니다. 이웃의 값에 흔적이 없기 때문입니다.</li>
<li><b>넣은 node가 너무 성기면 다항식으로는 부족합니다.</b> ex8은 node가 972개뿐이라, 절반만으로는 정답 값에 2차식을 맞춰도 오차가 4.83 %입니다.</li>
<li><b>이웃이 바뀌는 자리에서 값이 조금 끊길 수 있습니다.</b> 묻는 자리가 움직이면 이웃 24개의 구성이 바뀌기 때문입니다.</li>
<li><b>숫자를 읽을 때.</b> 인코더-디코더 하나와 학습 한 번의 결과이고, 검증 항목에서 쟀습니다. 규칙 두 가지는 이 검증 항목의 오차를 보다가 찾은 것입니다. 그대로 물은 값은 약한 기준입니다. 그 모델은 넣지 않은 자리를 묻는 학습을 한 적이 없기 때문입니다.</li></ul>
<p class="sum"><b>정리</b>넣지 않은 자리는, 가까운 node 24개의 값을 먼저 되찾고 그 사이를 다항식 다섯 가지로 이은 뒤 작은 network가 섞어서 읽습니다. 일곱 데이터셋 평균 오차가 12.5 %에서 2.6 %가 됩니다.</p>
'''
a = '<!--L variant|'
assert s.count(a) == 1
s = s.replace(a, LES + '\n' + a)
R = [
 ('<li>디코더는 물은 node의 토큰을 읽을 뿐, node 사이를 보간하지 못합니다.</li>', '<li>디코더는 물은 node의 토큰을 읽을 뿐, node 사이를 보간하지 못합니다. 이 약점은 디코더를 하나 더 두어 고칩니다({{L:interp}}).</li>'),
 ('넣지 않은 node와 이름 없는 채널은 아직 못 풉니다.</p>', '넣지 않은 node는 다음 강의의 보간 디코더가 맡고, 이름 없는 채널은 아직 못 풉니다.</p>'),
]
for a, b in R:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
io.open(P, 'w', encoding='utf8').write(s)
print('ok', len(s))
