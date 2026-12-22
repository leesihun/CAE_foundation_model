// added on 2026-12-23: every sin/cos encoding is explained from the start (why cos too, why several frequencies, its names),
// positional encoding by adding versus rotating (RoPE) and what this model does, the attention block, the fixed position frequencies,
// where the decoder's scale comes from, what one training step holds, how the error is measured.
// Cards (CARD.key) are shown over the faded scene during the cue with that key; two keys with the same function show one continuous picture.
const DEG = Math.PI / 180;
const arcP = (cx, cy, r, a0, a1, n = 48, kx = 1) => { const P = []; for (let i = 0; i <= n; i++) { const a = a0 + (a1 - a0) * i / n; P.push([cx + kx * r * Math.cos(a), cy - r * Math.sin(a)]) } return P };
const rot2 = (v, a) => [v[0] * Math.cos(a) - v[1] * Math.sin(a), v[0] * Math.sin(a) + v[1] * Math.cos(a)];

/* ---------- value encoding: why cos as well ---------- */
CARD.why_cos = p => { ttl('왜 sin과 cos을 함께 읽는가');
  const K = 'why_cos+', w = 2 * Math.PI * X.c[3], v1 = X.v[5], a1 = w * v1, v2 = (Math.PI - a1) / w, s1 = Math.sin(a1), c1 = Math.cos(a1);
  panel(60, 560, 'sin만 읽으면', 'x', p.P(K + '.02'), x => { const X1 = u => x + 250 + u * 75, Y1 = s => 350 - 80 * s;
    line(x + 20, 350, x + 484, 350, { col: '#5d6672', w: 1.5 });
    for (let u = -3; u <= 3; u++) { line(X1(u), 345, X1(u), 355, { col: '#5d6672', w: 1.5 }); txt(f2(u, 0), X1(u), 452, { an: 'c', s: 18, f: 'num', col: GY }) }
    txt('v', x + 512, 452, { an: 'c', s: 21, f: 'num', col: GY });
    const n = Math.round(120 * p.P(K + '.03', 1.2)), Q = []; for (let i = 0; i <= n; i++) { const u = -3 + 6 * i / 120; Q.push([X1(u), Y1(Math.sin(w * u))]) } poly(Q, { col: BL, w: 3 });
    fade(p.P(K + '.1'), () => { line(x + 20, Y1(s1), x + 484, Y1(s1), { col: GY, w: 1.5, dash: [6, 6] }); txt('sin = ' + f2(s1), x + 28, Y1(s1) - 20, { s: 22, f: 'num', col: BL }) });
    [[v1, YE, '.1', 'r', -8], [v2, RE, '.16', 'l', 8]].forEach(([v, col, k, an, d]) => fade(p.P(K + k), () => { line(X1(v), Y1(s1), X1(v), 350, { col, w: 2, dash: [4, 4] }); dot(X1(v), Y1(s1), 8, { col }); txt('v = ' + f2(v), X1(v) + d, 246, { an, s: 22, f: 'num', col }) }));
    txt('서로 다른 값인데 sin은 같다', x + 280, 534, { an: 'c', s: 25, col: '#ff9d92', al: p.P(K + '.18') }) });
  panel(660, 560, 'cos을 함께 읽으면', 'o', p.P(K + '.28'), x => { const cx = x + 190, cy = 372, R = 108, sw = p.L(K + '.62', K + '.98'), vv = mix(-3, 3, ease(sw)), aa = w * vv;
    line(cx - R - 26, cy, cx + R + 26, cy, { col: '#5d6672', w: 1.5 }); line(cx, cy + R + 22, cx, cy - R - 22, { col: '#5d6672', w: 1.5 }); dot(cx, cy, R, { f: 0, ring: '#7a8594', w: 2 });
    txt('cos', cx + R + 32, cy + 22, { an: 'c', s: 19, f: 'num', col: TE }); txt('sin', cx - 24, cy - R - 12, { an: 'c', s: 19, f: 'num', col: BL });
    const P1 = [cx + R * c1, cy - R * s1], P2 = [cx - R * c1, cy - R * s1]; line(P2[0], P2[1], P1[0], P1[1], { col: GY, w: 1.5, dash: [6, 6] });
    if (sw > 0) { poly(arcP(cx, cy, R, w * -3, aa), { col: WH, w: 4, al: .85 }); const q = [cx + R * Math.cos(aa), cy - R * Math.sin(aa)]; line(cx, cy, q[0], q[1], { col: WH, w: 2 }); dot(q[0], q[1], 7, { col: WH });
      txt('v = ' + f2(vv), x + 392, 312, { s: 26, f: 'num' }); txt('sin ' + f2(Math.sin(aa)), x + 392, 356, { s: 23, f: 'num', col: BL }); txt('cos ' + f2(Math.cos(aa)), x + 392, 394, { s: 23, f: 'num', col: TE }); txt('값이 커지면\n원을 따라 돈다', x + 392, 456, { s: 20, col: GY }) }
    dot(P1[0], P1[1], 8, { col: YE }); dot(P2[0], P2[1], 8, { col: RE });
    fade(p.P(K + '.34'), () => { txt('cos = ' + f2(c1), P1[0] + 14, P1[1] - 16, { s: 21, f: 'num', col: YE }); txt('cos = ' + f2(-c1), P2[0] - 14, P2[1] - 16, { an: 'r', s: 21, f: 'num', col: RE }) });
    txt('cos이 달라서 두 값이 구분된다', x + 280, 534, { an: 'c', s: 25, col: GN, al: p.P(K + '.38') }) }) };

/* ---------- value encoding: why several frequencies ---------- */
CARD.why_freq = p => { ttl('왜 주파수를 여러 개 쓰는가'); const K = 'why_freq+', v1 = X.v[5], cf = X.c[7], cs = X.c[2], A0 = 1.2, B0 = 2.2;
  const plot = (x, c, f) => { const X1 = u => x + 50 + (u - A0) * 460, Y1 = s => 350 - 70 * s; line(x + 36, 350, x + 524, 350, { col: '#5d6672', w: 1.5 });
    for (let i = 0; i <= 5; i++) { const u = A0 + i * .2; line(X1(u), 345, X1(u), 355, { col: '#5d6672', w: 1.5 }); txt(u.toFixed(1), X1(u), 448, { an: 'c', s: 18, f: 'num', col: GY }) } txt('v', x + 538, 448, { an: 'c', s: 21, f: 'num', col: GY });
    const Q = []; for (let i = 0; i <= 460; i++) { const u = A0 + i / 460; Q.push([X1(u), Y1(Math.sin(2 * Math.PI * c * u))]) } poly(Q, { col: BL, w: 2.5 }); f(X1, Y1) };
  panel(60, 560, '빠른 파동 하나만 (v가 1 늘 때 8.6바퀴)', 'x', p.P(K + '.02'), x => plot(x, cf, (X1, Y1) => { const s = Math.sin(2 * Math.PI * cf * v1);
    fade(p.P(K + '.2'), () => { line(x + 36, Y1(s), x + 524, Y1(s), { col: GY, w: 1.5, dash: [6, 6] }); line(X1(v1), 262, X1(v1), Y1(s), { col: YE, w: 1.5, dash: [4, 4] }); txt('v = 1.69', X1(v1), 246, { an: 'c', s: 21, f: 'num', col: YE });
      for (let k = -4; k <= 4; k++) { const u = v1 + k / cf; if (u < A0 || u > B0) continue; dot(X1(u), Y1(s), k ? 6 : 8, { col: k ? RE : YE, al: k ? p.P(K + (.24 + Math.abs(k) * .03).toFixed(2), .4) : 1 }) } });
    txt('0.12마다 같은 숫자가 되풀이된다', x + 280, 492, { an: 'c', s: 22, al: p.P(K + '.3') }); txt('어느 바퀴인지 알 수 없다', x + 280, 534, { an: 'c', s: 25, col: '#ff9d92', al: p.P(K + '.36') }) }));
  panel(660, 560, '느린 파동 하나만 (v가 1 늘 때 0.1바퀴)', 'x', p.P(K + '.5'), x => plot(x, cs, (X1, Y1) => { [[v1, YE, -1], [1.75, RE, 1]].forEach(([u, col, d]) => { const s = Math.sin(2 * Math.PI * cs * u); dot(X1(u), Y1(s), 7, { col }); txt(f2(s), X1(u) + d * 12, Y1(s) - 24, { an: d < 0 ? 'r' : 'l', s: 23, f: 'num', col }); txt('v = ' + u.toFixed(2), X1(u) + d * 12, 386, { an: d < 0 ? 'r' : 'l', s: 19, f: 'num', col }) });
    txt('1.69와 1.75에서 읽은 숫자가 거의 같다', x + 280, 492, { an: 'c', s: 22 }); txt('작은 차이를 알 수 없다', x + 280, 534, { an: 'c', s: 25, col: '#ff9d92' }) }));
  txt('함께 읽으면: 느린 파동이 어느 바퀴인지를, 빠른 파동이 그 안의 자리를 정한다', 640, 606, { an: 'c', s: 24, col: GN, al: p.P(K + '.7') }) };

/* ---------- value encoding: the name of the method ---------- */
CARD.ff_name = p => { ttl('이 방법의 이름: Fourier feature'); const K = 'ff_name+';
  tex('\\varphi(v)=\\big[\\,v,\\ \\sin(2\\pi c_1v),\\ \\cos(2\\pi c_1v),\\ \\dots,\\ \\sin(2\\pi c_8v),\\ \\cos(2\\pi c_8v)\\,\\big]', 640, 178, { an: 'c', s: 30 });
  fade(p.P(K + '.1'), () => { tex('c_1,\\dots,c_8', 250, 238, { an: 'r', s: 24, col: GY }); txt(': 주파수 (v가 1 늘 때 도는 바퀴 수). 이 모델에서는 학습된다', 262, 238, { s: 21, col: GY });
    txt('지금 값', 250, 284, { an: 'r', s: 21, col: GY }); ORD.forEach((j, i) => txt(X.c[j] < 1 ? X.c[j].toFixed(3) : X.c[j].toFixed(2), 316 + i * 94, 284, { an: 'c', s: 25, f: 'num', col: BL })) });
  const R = [['Transformer (2017)', '단어의 순서 번호 → sin, cos → 토큰에 더한다', 'positional encoding', .42], ['NeRF · Fourier features (2020)', '좌표 → sin, cos → MLP', '', .64], ['이 모델', '값 → sin, cos (주파수 학습) → MLP → 값 토큰\n좌표 → sin, cos (주파수 고정) → MLP → 토큰에 더한다 (5단계)', '', .82]];
  R.forEach(([a, b, c, t], i) => fade(p.P(K + t), () => { const y = 334 + i * 86; rect(70, y, 1140, 72, { f: '#10151b', col: i === 2 ? YE : '#39424e', w: i === 2 ? 3 : 2, r: 10 }); txt(a, 96, y + 36, { s: 22, w: 500, col: i === 2 ? YE : WH }); txt(b, 460, y + 36, { s: i === 2 ? 20 : 22, col: '#cfd6de' }); if (c) txt(c, 1186, y + 36, { an: 'r', s: 21, f: 'num', col: TE }) })) };

/* ---------- value encoding: why the scale and the all-zero flag are appended ---------- */
CARD.why_sz = p => { ttl('왜 크기와 “모두 0” 표시를 함께 넣는가'); const K = 'why_sz+';
  panel(60, 560, '채널의 크기 (숫자 1개)', 'o', p.P(K + '.02'), x => { const cx = x + 280;
    txt('나눈 뒤에는 응력도 변위도 1 안팎의 수', cx, 246, { an: 'c', s: 21, col: GY });
    fade(p.P(K + '.42'), () => { tex('s=80.5\\ \\mathrm{MPa}=8.05\\times10^{7}\\ \\mathrm{Pa}', cx, 298, { an: 'c', s: 27 }); arrow(cx, 322, cx, 348, { h: 9 }); tex('\\log_{10}s=7.91', cx, 374, { an: 'c', s: 27 }); arrow(cx, 398, cx, 424, { h: 9 }); tex('7.91\\div10=', cx + 10, 452, { an: 'r', s: 27 }); txt('0.79', cx + 22, 452, { s: 32, f: 'num', col: OR, w: 500 });
      txt('10으로 나누는 것은 이 숫자도 1 안팎으로 두려는 것', cx, 494, { an: 'c', s: 18, col: GY }) });
    txt('“원래 얼마나 큰 값이었나”를 알려 준다', cx, 538, { an: 'c', s: 24, col: GN, al: p.P(K + '.16') }) });
  panel(660, 560, '“모두 0” 표시 (숫자 1개)', 'o', p.P(K + '.57'), x => { const cx = x + 280;
    txt('어떤 채널의 값이 모든 node에서 0이라면', cx, 246, { an: 'c', s: 21, col: GY });
    tex('s=\\sqrt{\\tfrac1N\\textstyle\\sum 0^2}=0', cx, 300, { an: 'c', s: 28 }); txt('→ 0으로는 나눌 수 없다', cx, 354, { an: 'c', s: 23, col: '#ff9d92' });
    fade(p.P(K + '.83'), () => { tex('s=1,\\qquad \\zeta=1', cx, 416, { an: 'c', s: 32, col: YE }); tex('\\zeta', cx - 196, 468, { an: 'c', s: 22, col: GY }); txt(': 이 표시. 브래킷의 여섯 채널은 모두 0', cx - 180, 468, { s: 19, col: GY }) });
    txt('“값이 0”과 “크기를 못 구함”을 구분한다', cx, 538, { an: 'c', s: 24, col: GN, al: p.P(K + '.9') }) }) };

/* ---------- attention as a block: residual connection, MLP, layer normalization ---------- */
CARD.attn_block = CARD.attn_ln = p => { ttl('attention을 묶은 block'); const K = 'attn_block+', L = 'attn_ln+', y = 300, ln = p.P(L + '.02'), a1 = p.P(K + '.3'), a2 = p.P(K + '.52');
  const bx = (x, w, s, col, sub) => { rect(x, y - 38, w, 76, { f: '#161b23', col, w: 2.5, r: 8 }); txt(s, x + w / 2, y - (sub ? 10 : 0), { an: 'c', s: 23, w: 500 }); if (sub) txt(sub, x + w / 2, y + 17, { an: 'c', s: 16, col: GY, f: 'num' }) };
  const plus = x => { dot(x, y, 17, { col: '#161b23', ring: YE, w: 2.5 }); txt('+', x, y - 1, { an: 'c', s: 28, col: YE }) };
  strip(70, y - 80, 30, 160, TK(5), { col: WH, bw: 2.5 }); tex('x', 85, y + 104, { an: 'c', s: 26 }); arrow(108, y, 322, y, { h: 10 });
  fade(ln, () => bx(160, 132, 'LayerNorm', PU));
  fade(p.P(K + '.04'), () => bx(330, 150, 'attention', BL, 'self 또는 cross'));
  fade(a1, () => { arrow(486, y, 518, y, { h: 9 }); poly([[132, y - 8], [132, y - 92], [540, y - 92], [540, y - 24]], { col: YE, w: 2.5 }); arrow(540, y - 44, 540, y - 19, { col: YE, h: 9 }); plus(540) });
  fade(a2, () => { arrow(560, y, 742, y, { h: 10 }); bx(750, 120, 'MLP', GN, '128 → 512 → 128'); arrow(876, y, 908, y, { h: 9 }); poly([[578, y - 8], [578, y - 92], [930, y - 92], [930, y - 24]], { col: YE, w: 2.5 }); arrow(930, y - 44, 930, y - 19, { col: YE, h: 9 }); plus(930);
    arrow(950, y, 1010, y, { h: 10 }); strip(1020, y - 80, 30, 160, X.t2[6], { col: WH, bw: 2.5 }); tex("x''", 1035, y + 104, { an: 'c', s: 26 }); tex("x'", 566, y + 30, { an: 'c', s: 22, col: GY }) });
  fade(ln * a2, () => bx(588, 132, 'LayerNorm', PU));
  txt('residual connection: 원래 벡터에 그대로 더한다', 540, y - 118, { an: 'c', s: 21, col: YE, al: p.P(K + '.34') });
  txt('더해 가는 방식이라 원래 정보가 사라지지 않는다', 640, 400, { an: 'c', s: 21, col: '#cfd6de', al: p.P(K + '.78') * (1 - ln) });
  fade(ln, () => { txt('layer normalization: 벡터의 숫자 128개에서 평균을 빼고 표준편차로 나눈다 (그 뒤에 학습된 배율과 이동)', 640, 432, { an: 'c', s: 20, col: PU }) });
  fade(p.P(L + '.3'), () => { tex("x'=x+\\operatorname{Attn}(\\operatorname{LN}(x))", 370, 482, { an: 'c', s: 25 }); tex("x''=x'+\\operatorname{MLP}(\\operatorname{LN}(x'))", 890, 482, { an: 'c', s: 25 }) });
  fade(p.P(L + '.72'), () => { rect(70, 522, 1140, 86, { f: '#10151b', col: '#39424e', r: 10 }); txt('층 = block 하나', 100, 565, { s: 24, w: 500, col: YE }); txt('node 안의 self-attention: 1층   ·   디코더의 cross-attention: 2층', 330, 549, { s: 22 }); txt('모으기(pooling)는 block이 아니라 attention 한 번과 행렬 하나', 330, 583, { s: 19, col: GY }) }) };

/* ---------- position: fixed frequencies, 51 + 17 numbers ---------- */
CARD.pos_how = CARD.pos_size = p => { ttl('좌표를 sin과 cos으로 펼치기'); const K = 'pos_how+', L = 'pos_size+', v = X.xn[0], X1 = u => 290 + u * 190, sz = p.P(L + '.02');
  txt('10번 node의 x 좌표', 96, 166, { s: 20, col: GY }); tex('\\hat x=' + f2(v).replace('−', '-'), 400, 166, { an: 'c', s: 26, col: YE });
  for (let j = 0; j < 4; j++) { const y = 226 + j * 62; fade(p.P(K + (.05 + j * .05).toFixed(2), .6), () => { rect(96, y - 26, 388, 52, { col: '#2f3946', f: '#0e1218', r: 6 }); const Q = [], R = []; for (let i = 0; i <= 380; i++) { const u = -1 + i / 190; Q.push([X1(u), y - 20 * Math.sin(Math.PI * 2 ** j * u)]); R.push([X1(u), y - 20 * Math.cos(Math.PI * 2 ** j * u)]) } poly(R, { col: TE, w: 1.3, al: .45 }); poly(Q, { col: BL, w: 2 });
      txt(2 ** j + '바퀴', 86, y, { an: 'r', s: 19, col: GY }); line(X1(v), y - 26, X1(v), y + 26, { col: YE, w: 2.5 }); dot(X1(v), y - 20 * Math.sin(Math.PI * 2 ** j * v), 4.5, { col: BL }); dot(X1(v), y - 20 * Math.cos(Math.PI * 2 ** j * v), 4, { col: TE }) }) }
  fade(p.P(K + '.5'), () => { txt('⋮', 290, 462, { an: 'c', s: 24, col: GY }); txt('16, 32, 64, 128바퀴까지 여덟 단계', 290, 496, { an: 'c', s: 20, col: '#cfd6de' }); txt('부품의 끝에서 끝까지 도는 횟수 · 학습하지 않고 정해 둔다', 290, 528, { an: 'c', s: 17, col: GY }) });
  fade(p.P(K + '.6'), () => tex('\\gamma(\\hat x)=\\big[\\hat x,\\ \\sin(2^{j}\\pi\\hat x),\\ \\cos(2^{j}\\pi\\hat x)\\big]_{j=0,\\dots,7}', 300, 582, { an: 'c', s: 23 }));
  fade(p.P(K + '.3'), () => { txt(f2(v), 628, 196, { an: 'c', s: 24, f: 'num', col: YE }); txt('sin', 606, 230, { an: 'r', s: 20, f: 'num', col: BL }); txt('cos', 696, 230, { an: 'r', s: 20, f: 'num', col: TE });
    for (let j = 0; j < 8; j++) { const y = 262 + j * 33, a = p.P(K + (.32 + j * .04).toFixed(2), .4); txt(f2(X.pos[1 + j]), 606, y, { an: 'r', s: 22, f: 'num', col: BL, al: a }); txt(f2(X.pos[9 + j]), 696, y, { an: 'r', s: 22, f: 'num', col: TE, al: a }) }
    brk(540, 176, 512, -1); brk(712, 176, 512, 1); txt('좌표 하나 → 숫자 17개', 626, 540, { an: 'c', s: 19, col: '#cfd6de' }); txt('1 + sin 8 + cos 8', 626, 566, { an: 'c', s: 17, f: 'num', col: GY }) });
  fade(sz, () => { const bx = (y, s, col, al) => fade(al, () => { rect(770, y, 200, 44, { f: '#141920', col, w: 2, r: 6 }); txt(s, 786, y + 22, { s: 20, col }); txt('17', 954, y + 22, { an: 'r', s: 22, f: 'num' }) });
    ['x 좌표', 'y 좌표', 'z 좌표'].forEach((s, i) => bx(176 + i * 54, s, YE, p.P(L + (.04 + i * .04).toFixed(2), .5)));
    fade(p.P(L + '.24'), () => { brk(984, 178, 326, 1, { col: GY }); txt('51', 1012, 252, { an: 'c', s: 26, f: 'num' }); txt('2D 해석은 z = 0', 870, 164, { an: 'c', s: 17, col: GY }) });
    bx(360, '부품의 크기 L', OR, p.P(L + '.4')); fade(p.P(L + '.44'), () => { tex('L=92\\ \\mathrm{mm}', 870, 430, { an: 'c', s: 23, col: OR }); txt('가장 긴 변의 절반 · 로그를 취해\n같은 방법으로 펼친다', 870, 478, { an: 'c', s: 17, col: GY }) });
    fade(p.P(L + '.6'), () => { txt('51 + 17 = 68', 1106, 214, { an: 'c', s: 22, f: 'num' }); arrow(1040, 300, 1066, 300, { h: 8 }); sbox(1072, 266, 68, 68, 'MLP', null, { f: 'num', s: 20 }); arrow(1146, 300, 1172, 300, { h: 8 }); strip(1180, 196, 34, 208, X.pv, { col: PU, bw: 3 }); txt('위치 벡터', 1197, 432, { an: 'c', s: 19, col: PU }); txt('128', 1197, 458, { an: 'c', s: 19, f: 'num', col: GY }) });
    txt('나누면서 사라진 실제 크기를 L로 알려 준다', 1000, 566, { an: 'c', s: 22, col: GN, al: p.P(L + '.72') }) }) };

/* ---------- decoder: where the scale comes from ---------- */
CARD.dec_scale = p => { ttl('곱하는 크기 s는 어디에서 오는가'); const K = 'dec_scale+', d = X.dec[0], sv = Math.sinh(d.vh), s0 = S[5] / 1e6, s1 = d.shat / 1e6;
  panel(60, 560, '입력에서 구해 둔 크기', 'o', p.P(K + '.13'), x => { const cx = x + 280; txt('인코딩할 때 이미 구한 값 (1단계)', cx, 246, { an: 'c', s: 21, col: GY });
    tex('s=' + s0.toFixed(1) + '\\ \\mathrm{MPa}', cx, 312, { an: 'c', s: 34, col: YE });
    fade(p.P(K + '.72'), () => { tex(sv.toFixed(2) + '\\times' + s0.toFixed(1) + '=' + (sv * s0).toFixed(0) + '\\ \\mathrm{MPa}', cx, 400, { an: 'c', s: 30 }); txt('넣은 값 212 MPa', cx, 452, { an: 'c', s: 22, f: 'num', col: GY }) });
    txt('값이 입력에 들어 있을 때 쓴다', cx, 538, { an: 'c', s: 24, col: GN }) });
  panel(660, 560, '디코더가 맞히는 크기', 'o', p.P(K + '.25'), x => { const cx = x + 280;
    fade(p.P(K + '.38'), () => { for (let r = 0; r < 4; r++) strip(x + 36, 232 + r * 19, 150, 14, X.hp[r], { dir: 'h', n: 32, bw: 1, col: '#5d6672' }); txt('node token 5,002개', x + 111, 326, { an: 'c', s: 17, col: GY }); arrow(x + 194, 262, x + 222, 262, { h: 8 }); sbox(x + 228, 234, 70, 56, '평균', null, { s: 20 });
      strip(x + 36, 366, 150, 24, X.e[5], { dir: 'h', col: YE, bw: 2 }); txt('식별 벡터 e (응력)', x + 111, 408, { an: 'c', s: 17, col: GY }) });
    fade(p.P(K + '.58'), () => { line(x + 298, 262, x + 346, 304, { col: GY, w: 2 }); line(x + 186, 378, x + 346, 324, { col: GY, w: 2 }); sbox(x + 346, 282, 76, 62, 'MLP', null, { f: 'num', s: 21 }); arrow(x + 428, 313, x + 452, 313, { h: 8 }); tex('\\hat s', x + 480, 312, { an: 'c', s: 30, col: OR }) });
    fade(p.P(K + '.8'), () => tex('\\hat s=' + s1.toFixed(1) + '\\ \\mathrm{MPa}', x + 452, 384, { an: 'c', s: 26, col: OR }));
    fade(p.P(K + '.86'), () => tex(sv.toFixed(2) + '\\times' + s1.toFixed(1) + '=' + (sv * s1).toFixed(0) + '\\ \\mathrm{MPa}', cx, 456, { an: 'c', s: 28 }));
    txt('구해야 할 값은 입력에 없어서 크기를 미리 구할 수 없다', cx, 500, { an: 'c', s: 18, col: GY, al: p.P(K + '.3') }); txt('값이 입력에 없을 때에도 쓸 수 있다', cx, 538, { an: 'c', s: 24, col: GN, al: p.P(K + '.3') }) }) };

/* ---------- training: what one step holds ---------- */
CARD.train_how = p => { ttl('학습 한 번에 들어가는 것'); const K = 'train_how+';
  const R = [['해석 16건', '데이터셋 7개 가운데 하나를 고르고, 그 안에서 해석 하나를 고른다 (16번)', .02], ['node 2,048개까지 → 인코더', '해석마다 무작위로 고른다 (node가 그보다 적으면 전부)', .15], ['그 가운데 512개의 자리 → query', '자리마다 채널별로 묻는다 · (위치, 채널) 쌍은 해석마다 2,048개까지', .33], ['이름 → “이름 모름” (채널마다 10 %)', '인코더에 주는 이름만 바꾼다 · query의 이름은 그대로 둔다', .5]];
  R.forEach(([a, b, t], i) => fade(p.P(K + t), () => { const y = 156 + i * 92; rect(60, y, 650, 78, { f: '#10151b', col: i === 3 ? OR : '#39424e', w: 2, r: 10 }); txt(i + 1, 92, y + 39, { an: 'c', s: 30, f: 'num', col: GY }); txt(a, 124, y + 26, { s: 24, w: 500, col: i === 3 ? OR : WH }); txt(b, 124, y + 56, { s: 17, col: GY }) }));
  fade(p.P(K + '.04'), () => { rect(750, 156, 470, 354, { f: '#10151b', col: '#39424e', w: 2, r: 10 }); txt('오차 (loss)', 774, 186, { s: 21, col: YE, w: 500 });
    tex('\\mathcal L=\\mathcal L_v+0.1\\,\\mathcal L_s', 985, 236, { an: 'c', s: 32 });
    tex('\\mathcal L_v=\\operatorname{mean}\\,(\\hat v-v)^2', 985, 304, { an: 'c', s: 26 }); txt('눌린 값의 오차 · 물어본 쌍 전체의 평균', 985, 342, { an: 'c', s: 18, col: GY });
    tex('\\mathcal L_s=\\operatorname{mean}\\,(\\log_{10}\\hat s-\\log_{10}s)^2', 985, 398, { an: 'c', s: 26 }); txt('크기의 오차 · 채널 전체의 평균', 985, 436, { an: 'c', s: 18, col: GY });
    txt('AdamW · 학습률 0.0003 · 100,000번', 985, 484, { an: 'c', s: 19, col: GY, f: 'num' }) });
  txt('이름표가 없는 채널도 받아들이게 하려는 것', 385, 562, { an: 'c', s: 23, col: OR, al: p.P(K + '.8') }) };

/* ---------- results: how the error is measured ---------- */
CARD.err_def = p => { ttl('복원 오차를 재는 방법'); const K = 'err_def+';
  fade(p.P(K + '.17'), () => { tex('\\text{오차}_k=\\sqrt{\\frac{\\sum_i(\\hat y_{ik}-y_{ik})^2}{\\sum_i y_{ik}^2}}', 380, 268, { an: 'c', s: 38 });
    tex('\\hat y_{ik}', 196, 372, { an: 'r', s: 24, col: GY }); txt(': 되찾은 값 (단위가 있는 값)', 206, 372, { s: 20, col: GY }); tex('y_{ik}', 196, 410, { an: 'r', s: 24, col: GY }); txt(': 원래 값 · i는 node, k는 채널', 206, 410, { s: 20, col: GY }) });
  [['0 %', '완전히 같다', GN, .7], ['100 %', '값 전체만큼 틀렸다\n(모두 0이라고 답한 것과 같은 크기)', RE, .8]].forEach(([a, b, c, t], i) => fade(p.P(K + t), () => { const y = 176 + i * 122; rect(720, y, 490, 104, { f: '#10151b', col: c, w: 2, r: 10 }); txt(a, 868, y + 52, { an: 'r', s: 40, f: 'num', col: c }); txt(b, 892, y + 52, { s: i ? 18 : 22 }) }));
  fade(p.P(K + '.5'), () => { rect(70, 470, 1140, 112, { f: '#10151b', col: '#39424e', r: 10 }); txt('채널 하나의 오차', 100, 506, { s: 22, w: 500 }); txt('해석마다 위 식으로 구해서 평균한다', 330, 506, { s: 22, col: '#cfd6de' }); txt('화면에 적는 숫자', 100, 548, { s: 22, w: 500 }); txt('데이터셋 7개의 채널 57개에서 구한 값들의 중앙값 (절반의 채널은 이보다 작다)', 330, 548, { s: 21, col: '#cfd6de' }) }) };

/* ---------- positional encoding from the start: adding versus rotating (RoPE), and what this model does ---------- */
const PEX = q => { const o = []; for (let i = 0; i < 4; i++) { const a = q * Math.PI / 2 ** (i + 1); o.push(Math.sin(a), Math.cos(a)) } return o }, ZT8 = [.6, -1.1, .3, .9, -.4, .2, -.8, .5];
SC.rope = p => { head('위치 인코딩 기본', 4, [6]); const th = (s, al = 1) => txt(s, 640, 104, { an: 'c', s: 29, f: 'serif', col: YE, w: 600, al }), zr = AT.z[2], qr = AT.q;
  /* 0: attention does not know the order */
  fade(p.I(0, 1), () => { th('attention은 토큰의 순서를 모른다', p.P(.3)); const SX = [150, 420, 690], TO = [1, 2, 0], f = p.E(.44, .6);
    ['첫째 자리', '둘째 자리', '셋째 자리'].forEach((s, i) => txt(s, SX[i] + 100, 162, { an: 'c', s: 19, col: GY }));
    AT.z.forEach((z, i) => { const a = p.P(.04 + i * .04, .6), x = mix(SX[i], SX[TO[i]], f), y = 196 - 46 * Math.sin(Math.PI * f) * (i - 1), w = AT.w[i];
      fade(a, () => { line(x + 100, y + 72, 520, 424, { col: AT.c[i], w: 1.5 + 16 * w, al: .9 }); rect(x, y, 200, 70, { f: '#141920', col: AT.c[i], w: 2.5, r: 8 }); tex(`z_${i + 1}`, x + 26, y + 35, { an: 'c', s: 26, col: AT.c[i] }); txt(`(${f2(z[0], 1)}, ${f2(z[1], 1)})`, x + 48, y + 35, { s: 19, f: 'num', col: GY }); txt((100 * w).toFixed(0) + ' %', x + 188, y + 35, { an: 'r', s: 24, f: 'num' }) }) });
    fade(p.P(.2), () => { rect(420, 424, 200, 64, { f: '#161b23', col: WH, w: 2.5, r: 8 }); txt('결과', 442, 456, { s: 21, col: GY }); txt(`(${AT.o[0].toFixed(1)}, ${AT.o[1].toFixed(1)})`, 606, 456, { an: 'r', s: 26, f: 'num' }); txt('퍼센트: attention의 가중치', 520, 520, { an: 'c', s: 18, col: GY }) });
    txt('순서를 바꿔도 가중치와 결과가 그대로', 520, 566, { an: 'c', s: 25, al: p.P(.62) });
    fade(p.P(.78), () => { txt('가중치는 토큰의 내용으로만\n정해지기 때문', 1070, 330, { an: 'c', s: 20, col: GY }); txt('위치는 따로\n알려 줘야 한다', 1070, 440, { an: 'c', s: 29, col: YE, w: 500 }) }) });
  /* 1: adding a vector made from the position */
  fade(p.I(1, 2), () => { th('방법 1 · 더하기 (positional encoding)'); txt('설명용 작은 예 · 주파수 4개', 70, 150, { s: 19, col: GY });
    txt('빠른 파동', 196, 178, { s: 18, col: GY }); txt('느린 파동', 548, 178, { an: 'r', s: 18, col: GY }); arrow(296, 178, 448, 178, { h: 8, w: 1.5, col: DIM });
    for (let r = 0; r < 8; r++) { const y = 198 + r * 36, a = p.P(1.04 + r * .02, .5), on = r === 3 ? p.P(1.5, .5) : 0; if (on > 0) rect(100, y - 3, 456, 36, { f: YE, al: .2 * on, r: 5 }); txt('위치 ' + r, 180, y + 15, { an: 'r', s: 20, col: on > .5 ? YE : GY, al: a }); strip(196, y, 352, 30, PEX(r), { dir: 'h', n: 8, m: 1, al: a, bw: 1.5 }) }
    txt('한 줄 = 그 위치의 sin, cos 여덟 개 · 위치마다 무늬가 다르다', 330, 510, { an: 'c', s: 19, col: GY, al: p.P(1.3) });
    fade(p.P(1.52), () => { const x = 740, pe = PEX(3), m = 1.4; link([556, 321], [x - 84, 337], { col: YE, w: 2 });
      txt('토큰', x - 16, 247, { an: 'r', s: 22 }); strip(x, 230, 352, 34, ZT8, { dir: 'h', n: 8, m }); txt('+', x + 176, 292, { an: 'c', s: 30 });
      txt('위치 3', x - 16, 337, { an: 'r', s: 22, col: YE }); strip(x, 320, 352, 34, pe, { dir: 'h', n: 8, m, col: YE }); txt('=', x + 176, 382, { an: 'c', s: 30 });
      strip(x, 410, 352, 34, ZT8.map((v, i) => v + pe[i]), { dir: 'h', n: 8, m, col: WH, bw: 3 }); txt('위치를 품은 토큰', x + 176, 470, { an: 'c', s: 22 }) });
    txt('Transformer는 이 숫자들을 그대로 더하고, 이 모델은 MLP를 한 번 거쳐서 더한다', 640, 566, { an: 'c', s: 21, col: GY, al: p.P(1.84) }) });
  /* 2: rotating pairs of numbers */
  fade(p.I(2, 3), () => { th('방법 2 · 회전 (RoPE: rotary position embedding)'); const O2 = [320, 450], U2 = 105, PT = v => [O2[0] + v[0] * U2, O2[1] - v[1] * U2], TH = 25 * DEG, R0 = Math.hypot(...zr) * U2, a0 = Math.atan2(zr[1], zr[0]), pp = 3 * p.E(2.68, 2.97);
    line(O2[0] - 230, O2[1], O2[0] + 250, O2[1], { col: '#5d6672', w: 1.5 }); line(O2[0], O2[1] + 30, O2[0], O2[1] - 250, { col: '#5d6672', w: 1.5 }); poly(arcP(O2[0], O2[1], R0, -8 * DEG, 188 * DEG), { col: '#39424e', w: 1.5 });
    txt('토큰의 숫자 한 쌍 (설명용)', 76, 160, { s: 19, col: GY });
    for (let k = 0; k <= 3; k++) { if (pp < k - .001) continue; const a = a0 + k * TH, q = PT(rot2(zr, k * TH)); arrow(O2[0], O2[1], q[0], q[1], { col: OR, w: 2.5, h: 11, al: .4 }); txt('위치 ' + k, q[0] + 30 * Math.cos(a), q[1] - 22 * Math.sin(a) - 4, { an: 'c', s: 19, col: GY }) }
    { const q = PT(rot2(zr, pp * TH)); arrow(O2[0], O2[1], q[0], q[1], { col: OR, w: 5, h: 15 }); if (pp > 0) poly(arcP(O2[0], O2[1], 64, a0, a0 + pp * TH), { col: YE, w: 3 }) }
    const x = 690; txt('숫자 두 개 = 평면 위의 화살표 하나', x, 172, { s: 24, al: p.P(2.5) });
    fade(p.P(2.7), () => { tex('\\begin{pmatrix}z_1\\\\z_2\\end{pmatrix}\\ \\rightarrow\\ \\begin{pmatrix}\\cos p\\theta&-\\sin p\\theta\\\\ \\sin p\\theta&\\cos p\\theta\\end{pmatrix}\\begin{pmatrix}z_1\\\\z_2\\end{pmatrix}', x, 262, { s: 26 }); tex('p', x + 6, 340, { an: 'c', s: 24, col: GY }); txt(': 토큰의 위치', x + 20, 340, { s: 20, col: GY }); tex('\\theta', x + 196, 340, { an: 'c', s: 24, col: GY }); txt(': 쌍마다 정해 둔 각도', x + 212, 340, { s: 20, col: GY }) });
    fade(p.P(2.86), () => { txt('길이는 그대로, 방향만 바뀐다', x, 404, { s: 23 }); txt('숫자가 128개이면 64쌍 · 쌍마다 각도가 다르다\n(느린 회전부터 빠른 회전까지)', x, 462, { s: 19, col: GY }); txt('query와 토큰 양쪽에 적용 · 벡터에 더하는 것은 없다', x, 536, { s: 21, col: YE }) }) });
  /* 3: the score depends only on the difference of the positions */
  fade(p.I(3, 4), () => { th('회전하면 점수는 위치의 차이만 본다'); const O3 = [300, 372], U3 = 82, P3 = v => [O3[0] + v[0] * U3, O3[1] - v[1] * U3], T2 = 20 * DEG, g1 = p.E(3.12, 3.36), g2 = p.E(3.46, 3.6), m = 1 + 3 * g1, n = 4 + 3 * g1 + g2;
    const sc = d => { const z = rot2(zr, d * T2); return qr[0] * z[0] + qr[1] * z[1] }, qa = Math.atan2(qr[1], qr[0]) + m * T2, za = Math.atan2(zr[1], zr[0]) + n * T2, Q1 = P3(rot2(qr, m * T2)), Z1 = P3(rot2(zr, n * T2));
    line(O3[0] - 190, O3[1], O3[0] + 190, O3[1], { col: '#5d6672', w: 1.5 }); line(O3[0], O3[1] + 190, O3[0], O3[1] - 190, { col: '#5d6672', w: 1.5 });
    poly(arcP(O3[0], O3[1], 46, qa, za, 30), { col: WH, w: 2.5 }); arrow(O3[0], O3[1], Q1[0], Q1[1], { col: YE, w: 5, h: 15 }); arrow(O3[0], O3[1], Z1[0], Z1[1], { col: OR, w: 5, h: 15 });
    tex('q', Q1[0] + 22 * Math.cos(qa), Q1[1] - 22 * Math.sin(qa), { an: 'c', s: 28, col: YE }); tex('z', Z1[0] + 22 * Math.cos(za), Z1[1] - 22 * Math.sin(za), { an: 'c', s: 28, col: OR });
    txt('둘이 함께 돌면 사이의 각도는 그대로', O3[0], 596, { an: 'c', s: 20, col: GY, al: p.P(3.14) * (1 - p.P(3.46, .4)) });
    const x = 600; [['query의 위치 m', m, YE], ['토큰의 위치 n', n, OR], ['차이 n − m', n - m, WH]].forEach(([s, v, c], i) => { txt(s, x, 168 + i * 44, { s: 22, col: c }); txt(v.toFixed(1), x + 250, 168 + i * 44, { an: 'r', s: 27, f: 'num', col: c }) });
    line(x, 292, x + 250, 292, { col: '#39424e' }); txt('점수 (내적)', x, 326, { s: 24, w: 500 }); txt(f2(sc(n - m)), x + 250, 326, { an: 'r', s: 36, f: 'num' });
    txt('위치 (m, n)', 970, 168, { an: 'c', s: 19, col: GY }); txt('차이', 1090, 168, { an: 'c', s: 19, col: GY }); txt('점수', 1206, 168, { an: 'r', s: 19, col: GY });
    [['(1, 4)', 3, .04], ['(4, 7)', 3, .38], ['(4, 8)', 4, .62]].forEach(([s, d, t], i) => fade(p.P(3 + t), () => { const y = 212 + i * 48, c = d === 3 ? GN : RE; txt(s, 970, y, { an: 'c', s: 24, f: 'num' }); txt(d, 1090, y, { an: 'c', s: 24, f: 'num', col: c }); txt(f2(sc(d)), 1206, y, { an: 'r', s: 26, f: 'num', col: c }) }));
    fade(p.P(3.64), () => tex('\\langle R(m\\theta)\\,q,\\ R(n\\theta)\\,z\\rangle=\\langle q,\\ R((n-m)\\theta)\\,z\\rangle', 900, 432, { an: 'c', s: 27 }));
    fade(p.P(3.72), () => { txt('점수가 n − m에만 달라진다', 900, 494, { an: 'c', s: 24 }); txt('= 상대 위치 (relative position)를 쓰는 방법', 900, 538, { an: 'c', s: 24, col: YE, w: 500 }) }) });
  /* 4: the same sin and cos, a different place */
  fade(p.I(4, 5), () => { th('같은 sin과 cos, 넣는 곳이 다르다'); const cA = 330, cB = 790, W = 430, cell = (x, y, f) => { rect(x, y, W, 62, { f: '#10151b', col: '#262e38', w: 2, r: 8 }); f(x + W / 2, y + 31) };
    [['더하기 (positional encoding)', cA, BL], ['회전 (RoPE)', cB, OR]].forEach(([s, x, c]) => { rect(x, 138, W, 54, { f: '#141920', col: c, w: 2.5, r: 8 }); txt(s, x + W / 2, 165, { an: 'c', s: 24, col: c, w: 500 }) });
    const R = [['계산', .06, (x, y) => tex('z+\\mathrm{PE}(p)', x, y, { an: 'c', s: 26 }), .06, (x, y) => tex('R(p\\theta)\\,q,\\quad R(p\\theta)\\,z', x, y, { an: 'c', s: 26 })], ['위치를 넣는 곳', .42, (x, y) => txt('토큰의 벡터 (입력에서 한 번)', x, y, { an: 'c', s: 22 }), .62, (x, y) => txt('attention의 점수 (attention마다)', x, y, { an: 'c', s: 22 })],
      ['알려 주는 것', .8, (x, y) => txt('절대 위치: 어디에 있는가', x, y, { an: 'c', s: 22 }), .8, (x, y) => txt('상대 위치: 얼마나 떨어져 있는가', x, y, { an: 'c', s: 22 })], ['위치가 남는 곳', .9, (x, y) => txt('벡터 안에 남는다', x, y, { an: 'c', s: 22 }), .9, (x, y) => txt('벡터에는 남지 않는다', x, y, { an: 'c', s: 22 })]];
    R.forEach(([s, ta, fa, tb, fb], i) => { const y = 210 + i * 76; txt(s, 300, y + 31, { an: 'r', s: 21, col: GY, al: p.P(4 + Math.min(ta, tb) - .04) }); fade(p.P(4 + ta), () => cell(cA, y, fa)); fade(p.P(4 + tb), () => cell(cB, y, fb)) });
    txt('sin과 cos은 더하기에서는 더하는 벡터의 숫자로, 회전에서는 회전 행렬의 원소로 쓰인다', 640, 560, { an: 'c', s: 20, col: GY, al: p.P(4.1) }) });
  /* 5: this model adds; inside the encoder there is nothing to rotate */
  fade(p.I(5, 6), () => { th('이 모델: 더하기를 쓴다 · RoPE는 쓰지 않는다');
    [0, 1, 2].forEach(i => { const x = 90 + i * 380, mid = i === 1; fade(p.P(5.04 + i * .02), () => { rect(x, 146, 300, 250, { f: '#10151b', col: mid ? YE : '#39424e', w: mid ? 2.5 : 2, r: 10 }); txt('node ' + (9 + i), x + 20, 172, { s: 21, col: mid ? YE : GY, w: 500 }); txt('위치는 하나', x + 280, 172, { an: 'r', s: 17, col: GY });
        for (let k = 0; k < 6; k++) { const y = 194 + k * 31; if (mid) strip(x + 30, y, 190, 22, TK(k), { dir: 'h', n: 16, col: CH[k], bw: 1.5 }); else rect(x + 30, y, 190, 22, { f: '#1c232c', col: '#39424e', w: 1.5, r: 0 }) }
        if (mid) { const j = Math.floor(p.t * 1.1) % 6; for (let k = 0; k < 6; k++) if (k !== j) poly(arcP(x + 226, 205 + (j + k) * 15.5, Math.abs(j - k) * 15.5, -Math.PI / 2, Math.PI / 2, 16, .55), { col: CH[j], w: 1.6, al: .85 }) } }) });
    fade(p.P(5.3), () => { [430, 810].forEach(x => { line(x - 34, 270, x + 34, 270, { col: RE, w: 2, dash: [6, 5] }); mark(x, 270, 'x', { s: 9, w: 3.5 }); txt('서로 읽는\nattention 없음', x, 322, { an: 'c', s: 16, col: '#ff9d92' }) }); txt('채널 토큰끼리만 읽는다 (node 안의 self-attention)', 620, 420, { an: 'c', s: 18, col: GY }) });
    txt('한 node 안의 토큰 여섯 개는 위치가 같다 → 모두 같은 각도로 돈다 → 내적이 그대로', 640, 478, { an: 'c', s: 23, al: p.P(5.56) });
    txt('RoPE를 걸어도 점수가 달라지지 않는다', 640, 526, { an: 'c', s: 26, col: OR, w: 500, al: p.P(5.8) }); txt('그래서 위치는 벡터에 더해서 넣는다', 640, 574, { an: 'c', s: 21, col: GY, al: p.P(5.9) }) });
  /* 6: the node token has to carry its position */
  fade(p.I(6, 7), () => { th('node token은 위치를 품고 있어야 한다'); const y = 170;
    strip(100, y, 36, 240, X.a, { col: WH, bw: 3 }); txt('값', 118, y + 266, { an: 'c', s: 21 }); txt('+', 168, y + 120, { an: 'c', s: 34 }); strip(200, y, 36, 240, X.pv, { col: PU, bw: 3 }); txt('위치', 218, y + 266, { an: 'c', s: 21, col: PU }); txt('=', 268, y + 120, { an: 'c', s: 34 }); strip(300, y, 40, 240, X.h, { col: YE, bw: 4 }); txt('node token', 320, y + 266, { an: 'c', s: 21, col: YE });
    fade(p.P(6.1), () => { arrow(356, y + 120, 416, y + 120); for (let r = 0; r < 9; r++) strip(430, y + 44 + r * 18, 190, 14, X.hp[r], { dir: 'h', n: 32, bw: 1, col: '#5d6672' }); txt('저장해 둔다', 525, y + 18, { an: 'c', s: 20, col: GY }); txt('H · 5,002 × 128', 525, y + 230, { an: 'c', s: 20, f: 'num' }) });
    fade(p.P(6.3), () => { arrow(634, y + 96, 724, y + 56); box(734, y + 10, 170, 84, '디코더', { col: TE, w: 3 }); arrow(634, y + 150, 724, y + 190); rect(734, y + 150, 170, 84, { f: '#161b23', col: '#8d96a3', w: 2, dash: [7, 5], r: 5 }); txt('예측 모델', 819, y + 180, { an: 'c', s: 22 }); txt('뒤에 붙일 것', 819, y + 208, { an: 'c', s: 16, col: GY }) });
    fade(p.P(6.56), () => { txt('token만 보고도\n어디의 값인지 안다', 1080, y + 66, { an: 'c', s: 24 }); txt('디코더의 query는\ntoken에 든 위치를 보고\n자기 node를 찾는다', 1080, y + 196, { an: 'c', s: 19, col: GY }) });
    txt('위치가 벡터 안에 있어야 한다 → 더하는 방법', 640, 546, { an: 'c', s: 26, col: YE, w: 500, al: p.P(6.7) }) });
  /* 7: every place where this model uses sin and cos */
  fade(p.P(7), () => { th('이 모델에서 sin과 cos이 쓰이는 곳');
    const R = [['값', '주파수 8개 · 학습된다', 'MLP → 값 토큰', '2단계', BL, .04], ['좌표와 부품의 크기', '주파수 8개 · 고정 (두 배씩)', 'MLP → 토큰에 더한다', '5단계', PU, .08], ['query의 위치', '좌표와 같은 방법', '식별 벡터와 함께 MLP → query', '디코더', TE, .12], ['이웃 node와의 상대 위치', '좌표와 같은 방법', 'MLP → 이웃 token에 더한다', '디코더 변형', GN, .5]];
    R.forEach(([a, b, c, d, col, t], i) => fade(p.P(7 + t), () => { const y = 140 + i * 78; rect(60, y, 1160, 64, { f: '#10151b', col: '#39424e', w: 2, r: 10 }); rect(60, y, 9, 64, { f: col, r: 3 }); txt(a, 92, y + 32, { s: 23, w: 500 }); txt(b, 400, y + 32, { s: 21, col: '#cfd6de' }); txt(c, 716, y + 32, { s: 21, col: '#cfd6de' }); txt(d, 1196, y + 32, { an: 'r', s: 20, col: GY }) }));
    fade(p.P(7.02), () => { rect(60, 470, 1160, 88, { f: '#1a1410', col: OR, w: 2.5, r: 10 }); txt('RoPE (회전)', 92, 514, { s: 24, w: 500, col: OR }); txt('쓰지 않는다', 400, 498, { s: 22 }); txt('쓸 수 있는 곳은 디코더의 cross-attention · 아직 시험하지 않았다', 400, 532, { s: 19, col: GY }) }) }) };
window.XF.push(PEX);
