# edit_scenes6.py : small changes of 2026-12-23 in the existing scene files (labels, timings, formulas). Exact replacements, each old text once.
import io
E = {
 'sc4.js': [
  # hook: what the numbers at the nodes are; what UCAE stands for
  ("""  fade(ch, () => { txt('해석 결과를 벡터로, 다시 숫자로', 640, 200, { an: 'c', s: 50, f: 'serif', w: 600 }); txt('UCAE 인코더와 디코더', 640, 270, { an: 'c', s: 27, col: GY });""",
   """  txt('노란 점 옆의 숫자: 그 node의 응력 (MPa)', 48, 598, { s: 21, col: '#cfd6de', al: (1 - ch) * clamp((p.t - p.T(2.35)) / .5) * (1 - clamp((p.t - p.T(3.1) - .9) / .8)) });
  fade(ch, () => { txt('해석 결과를 벡터로, 다시 숫자로', 640, 200, { an: 'c', s: 50, f: 'serif', w: 600 }); txt('UCAE · 범용(Universal) CAE 인코더와 디코더', 640, 270, { an: 'c', s: 27, col: GY });"""),
  # ident: the row for a name that is not in the table
  ("""const [t, i, c] = r, on = k === 0 ? p.P(4.42, .5) : 0;""",
   """const [t, i, c] = r, on = k === 0 ? p.P(4.3, .5) * (1 - p.P(4.7, .4)) : k === 8 ? p.P(4.72, .5) : 0;"""),
  ("""txt('이름이 “변위 x” → 그 줄을 그대로 꺼낸다 (계산 없음)', 60, 532, { s: 21, col: YE, al: p.P(4.45) }) });""",
   """txt('이름이 “변위 x” → 그 줄을 그대로 꺼낸다 (계산 없음)', 60, 532, { s: 21, col: YE, al: p.P(4.32) }); txt('표에 없는 이름 → “이름 모름”의 줄을 쓴다', 60, 566, { s: 21, col: YE, al: p.P(4.74) }) });"""),
  ("""{ const f = p.E(4.52, 4.86);""", """{ const f = p.E(4.4, 4.64);"""),
  # pool: what the self-attention is for, why two queries
  ("""txt('행: 읽는 토큰\\n열: 읽히는 토큰', 1080, 300, { s: 23, col: GY }) });""",
   """txt('행: 읽는 토큰\\n열: 읽히는 토큰', 1080, 300, { s: 23, col: GY }); txt('self-attention\\nblock 한 층', 1080, 190, { s: 19, col: GY }); txt('다른 채널을 읽어\\n자기 벡터를 고친다', 1080, 420, { s: 22, col: YE, al: p.P(1.36) }) });"""),
  ("""    fade(p.P(6.52), () => { arrow(856, 312, 916, 312);""",
   """    fade(p.I(2.5, 3, .5), () => txt('query가 둘이면\\n서로 다른 것을\\n읽어 올 수 있다', 960, 312, { s: 23, col: '#cfd6de' }));
    fade(p.P(6.52), () => { arrow(856, 312, 916, 312);"""),
 ],
 'sc1.js': [
  # scale: what asinh is
  ("""tex('v=\\\\operatorname{asinh}\\\\!\\\\left(\\\\frac{y}{s}\\\\right)', 900, 330, { s: 40, an: 'c', al: p.P(4.15) * (1 - p.P(5, .5)) }) });""",
   """tex('v=\\\\operatorname{asinh}\\\\!\\\\left(\\\\frac{y}{s}\\\\right)', 900, 330, { s: 40, an: 'c', al: p.P(4.15) * (1 - p.P(5, .5)) }); tex('\\\\operatorname{asinh}(x)=\\\\ln\\\\!\\\\big(x+\\\\sqrt{x^2+1}\\\\,\\\\big)', 900, 408, { s: 24, an: 'c', col: GY, al: p.P(4.4) * (1 - p.P(5, .5)) }) });"""),
  # wave: the frequency of each wave and the axis
  ("""line(x0, Y(j), x1, Y(j), { col: '#2a313b', w: 1 });""",
   """line(x0, Y(j), x1, Y(j), { col: '#2a313b', w: 1 }); txt(c < 1 ? c.toFixed(3) : c.toFixed(2), x0 - 8, Y(j), { an: 'r', s: 17, f: 'num', col: GY, al: a });"""),
  ("""    line(vx(v), 122, vx(v), 586, { col: YE, w: 2.5 });""",
   """    for (let u = -3; u <= 3; u++) { line(vx(u), 589, vx(u), 596, { col: '#5d6672', w: 1.5 }); txt(f2(u, 0), vx(u), 611, { an: 'c', s: 17, f: 'num', col: GY }) } txt('v', x1 + 20, 611, { an: 'c', s: 20, f: 'num', col: GY }); txt('왼쪽 숫자: 주파수 = v가 1 늘 때 도는 바퀴 수 (학습된 값)', 736, 611, { s: 17, col: GY, al: p.P(2.6) });
    line(vx(v), 122, vx(v), 586, { col: YE, w: 2.5 });"""),
  # mlp: how the 3-D picture is made
  ("""txt('세 축에 담긴 변화: 98 %', 48, 596, { s: 22, col: GY })""", """txt('PCA로 고른 세 축 · 전체 변화의 98 %를 담는다', 48, 596, { s: 22, col: GY })"""),
 ],
 'sc2.js': [
  ("""txt('node token의 공간 · 세 축에 담긴 변화: 41 %', 48, 596, { s: 22, col: GY, al: mo })""", """txt('node token의 공간 · PCA로 고른 세 축 (전체 변화의 41 %)', 48, 596, { s: 22, col: GY, al: mo })"""),
  # dec: how the query is built
  ("""fade(p.P(1.4), () => { txt('채널', 790, 404, { s: 25, col: GY }); txt('응력', 790, 446, { s: 32, col: YE, w: 500 }); strip(958, 380, 32, 160, X.e[5], { col: YE }) });""",
   """fade(p.P(1.27), () => { txt('채널', 790, 404, { s: 25, col: GY }); txt('응력', 790, 446, { s: 32, col: YE, w: 500 }); strip(958, 380, 32, 160, X.e[5], { col: YE }) }); txt('sin, cos으로 펼친다', 790, 306, { s: 19, col: GY, al: p.P(1.42) }); fade(p.P(1.58), () => { txt('식별 벡터 e', 790, 490, { s: 19, col: GY }); txt('(인코더와 같은 것)', 790, 516, { s: 17, col: GY }) });"""),
  ("""const m = p.P(1.72, .8), k = 1 - l1;""", """const m = p.P(1.8, .8), k = 1 - l1;"""),
  ("""  fade(p.I(2.4, 3) * (1 - pl), () => { txt('첫 번째 층', 48, 552, { s: 28, w: 500 }); txt('가장 큰 가중치도 0.5 %', 48, 592, { s: 24, col: GY }) });""",
   """  fade(p.I(2.3, 2.64, .4) * (1 - pl), () => { txt('디코더: cross-attention block 두 층', 48, 552, { s: 26, w: 500 }); txt('block = attention + 더하기 + MLP', 48, 592, { s: 21, col: GY }) });
  fade(p.I(2.68, 3) * (1 - pl), () => { txt('첫 번째 층', 48, 552, { s: 28, w: 500 }); txt('가장 큰 가중치도 0.5 %', 48, 592, { s: 24, col: GY }) });"""),
  # train: the error that is minimised
  ("""line(770, 150, 770, 510, { col: '#39424e' }) });""",
   """line(770, 150, 770, 510, { col: '#39424e' }); fade(p.P(1.36), () => { tex('\\\\mathcal L_v=\\\\operatorname{mean}\\\\,(\\\\hat v-v)^2', 640, 556, { an: 'c', s: 30 }); tex('\\\\hat v', 470, 604, { an: 'r', s: 22, col: GY }); txt(': 디코더가 낸 눌린 값', 478, 604, { s: 19, col: GY }); tex('v', 760, 604, { an: 'r', s: 22, col: GY }); txt(': 정답', 768, 604, { s: 19, col: GY }) }) });"""),
  # result: what each case does
  ("""[['이름을 주고, 크기는 입력에서', 2.2, .15, BL], ['크기까지 디코더가 맞힘', 7.7, 1.05, BL], ['인코더에서 이름을 가림', 12.2, 1.35, BL], ['넣지 않은 node를 물음', 14.6, 1.68, BL], ['이름을 양쪽에서 가림', 75.3, 2.05, RE]]""",
   """[['이름을 주고, 크기는 입력에서', 2.2, .15, BL], ['크기까지 디코더가 맞힘', 7.7, 1.02, BL], ['인코더에서 이름을 “이름 모름”으로', 12.2, 1.24, BL], ['node 절반만 넣고 나머지를 물음', 14.6, 1.58, BL], ['인코더와 query 모두 “이름 모름”', 75.3, 2.05, RE]]"""),
  ("""else txt((v * a).toFixed(1) + ' %', x0 + v * U * a - 14, y + 28, { an: 'r', s: 31, f: 'num', col: BG }) }) }) };""",
   """else txt((v * a).toFixed(1) + ' %', x0 + v * U * a - 14, y + 28, { an: 'r', s: 31, f: 'num', col: BG }) }) }); txt('이때 채널을 구분해 주는 것은 상태와 tag뿐이다', x0 + 12, 556, { s: 19, col: '#ff9d92', al: p.P(2.45) }) };"""),
 ],
 'sc3.js': [
  ("""rect(690, 484, 560, 118, { f: BG, col: '#39424e', r: 10 }); tex('h_i+\\\\operatorname{MLP}\\\\!\\\\left(\\\\frac{x_i-x_q}{r}\\\\right)', 970, 522, { an: 'c', s: 30 }); tex('x_q', 740, 577, { an: 'c', s: 25, col: GY }); txt(': 묻는 자리,', 760, 577, { s: 21, col: GY }); tex('r', 878, 577, { an: 'c', s: 25, col: GY }); txt(': 여덟 번째 node까지의 거리', 892, 577, { s: 21, col: GY })""",
   """rect(690, 466, 560, 142, { f: BG, col: '#39424e', r: 10 }); tex('h_i+\\\\operatorname{MLP}\\\\!\\\\left(\\\\gamma\\\\!\\\\left(\\\\frac{x_i-x_q}{r}\\\\right)\\\\right)', 970, 506, { an: 'c', s: 28 }); tex('x_q', 740, 556, { an: 'c', s: 24, col: GY }); txt(': 묻는 자리,', 760, 556, { s: 20, col: GY }); tex('r', 878, 556, { an: 'c', s: 24, col: GY }); txt(': 여덟 번째 node까지의 거리', 892, 556, { s: 20, col: GY }); tex('\\\\gamma', 740, 586, { an: 'c', s: 24, col: GY }); txt(': sin, cos으로 펼치기 (좌표와 같은 방법)', 760, 586, { s: 20, col: GY })"""),
 ],
}
for f, R in E.items():
    s = io.open(f, encoding='utf8').read()
    for a, b in R:
        assert s.count(a) == 1, (f, s.count(a), a[:70])
        s = s.replace(a, b)
    io.open(f, 'w', encoding='utf8', newline='\n').write(s)
    print(f, len(R))
