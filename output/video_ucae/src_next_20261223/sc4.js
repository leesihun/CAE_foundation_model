// scenes rewritten on 2026-12-22: the running example is named (jet engine bracket, which analysis), lesson 3 shows how each step works,
// names and states are rows of tables, attention basics, per-head scores of the pooling query
/* ---------- the running example: which analysis it is ---------- */
const FIXI = [], LOADI = []; D.forEach((d, i) => { if (d.type === 1) FIXI.push(i); else if (d.type === 2) LOADI.push(i) });
const FXC = '#e6ebf2';
function jebMarks(V, fa, la, o = {}) { const r = o.r || 3.6;
  if (fa > .004) { A(fa); g.fillStyle = FXC; for (const i of FIXI) { const q = V(...D[i].p); g.beginPath(); g.arc(q[0], q[1], r, 0, 7); g.fill() } }
  if (la > .004) { A(la); g.fillStyle = OR; for (const i of LOADI) { const q = V(...D[i].p); g.beginPath(); g.arc(q[0], q[1], r, 0, 7); g.fill() }
    LOADI.forEach((i, n) => { if (n % (o.every || 8)) return; const a = D[i].p, q = V(...a), u = V(a[0], a[1], a[2] + (o.len || .2)); arrow(q[0], q[1], u[0], u[1], { col: OR, w: 3, h: 11, al: la, p: o.p ?? 1 }) }) } }
const nearest = (V, set, x, y) => { let b = null, bd = 1e9; for (const i of set) { const q = V(...D[i].p), d = Math.hypot(q[0] - x, q[1] - y); if (d < bd) { bd = d; b = q } } return b };
function jebTag(V, set, s, sub, x, y, c, al, an = 'r') { if (al <= .004) return; const q = nearest(V, set, x, y); line(x + (an === 'l' ? -10 : 10), y, q[0], q[1], { col: c, w: 1.5, al: al * .8 }); dot(q[0], q[1], 6, { f: 0, ring: c, w: 2, al }); txt(s, x, y - 14, { an, s: 24, col: c, w: 500, al }); txt(sub, x, y + 15, { an, s: 19, col: GY, al }) }
const JEBR = [['형상', '제트 엔진 브래킷'], ['해석', '정적 구조해석'], ['고정', '볼트 구멍'], ['하중', '수직 35.6 kN'], ['결과', '변위 x, y, z · 응력'], ['표본', 'DeepJEB · node 5,002개']];
function jebCard(x, y, al) { fade(al, () => { rect(x, y, 328, 52 + JEBR.length * 36, { f: '#10151b', col: '#39424e', w: 2, r: 10 }); txt('이 해석은', x + 20, y + 30, { s: 20, col: YE, w: 500 }); JEBR.forEach(([a, b], i) => { txt(a, x + 20, y + 70 + i * 36, { s: 20, col: GY }); txt(b, x + 78, y + 70 + i * 36, { s: 22 }) }) }) }
const jebCap = (x, y, al = 1, an = 'l') => { txt('제트 엔진 브래킷 · 정적 해석', x, y, { an, s: 21, col: '#cfd6de', al }); txt('볼트 구멍 고정 · 수직 하중 35.6 kN · node 5,002개', x, y + 27, { an, s: 18, col: GY, al }) };

/* ---------- opening ---------- */
SC.hook = p => {
  const V = view(610, 318, 400 + p.t * 1.2, -138 + p.t * 1.3, 27), gr = p.P(2, 1.6), ch = p.P(4, .9), an = 1 - p.P(1.97, .6);
  fade(1 - .9 * ch, () => { cloud(V, { col: cS, al: 1 - gr * .97, r: 3 }); if (gr > 0) cloud(V, { col: '#59657a', al: gr * .55, r: 1.9 }) });
  fade(an, () => { jebMarks(V, p.P(1, .6), p.P(1.3, .6), { p: p.P(1.3, .9), len: .22 }); jebTag(V, FIXI, '고정', '볼트 구멍 · node 131개', 236, 500, FXC, p.P(1.02, .6)); jebTag(V, LOADI, '수직 하중 35.6 kN', '귀 부분 · node 93개', 236, 120, OR, p.P(1.32, .6));
    jebCard(930, 110, p.P(.2, .7)); fade(p.P(1.7, .6), () => LG(992, 470, 220, '색: 응력 (MPa)', '0', '664')); });
  fade((1 - ch), () => HK.forEach((j, n) => { const i = PK[j], q = V(...D[i].p), a = clamp((p.t - p.T(2.35) - n * .045) / .5), b = clamp((p.t - p.T(3.1) - n * .055) / .6), y = S[5] * Math.sinh(D[i].v[5]) / 1e6;
    dot(q[0], q[1], 4, { col: YE, al: a }); txt(y.toFixed(1), q[0] + 9, q[1] - 11, { s: 20, f: 'num', al: a * (1 - b) }); if (b > 0) strip(q[0] - 5, q[1] - 6 - 58 * ease(b), 10, 58 * ease(b), X.hp[j], { n: 12, al: b, bw: 1, col: '#8d96a3' }) }));
  txt('노란 점 옆의 숫자: 그 node의 응력 (MPa)', 48, 598, { s: 21, col: '#cfd6de', al: (1 - ch) * clamp((p.t - p.T(2.35)) / .5) * (1 - clamp((p.t - p.T(3.1) - .9) / .8)) });
  fade(ch, () => { txt('해석 결과를 벡터로, 다시 숫자로', 640, 200, { an: 'c', s: 50, f: 'serif', w: 600 }); txt('UCAE · 범용(Universal) CAE 인코더와 디코더', 640, 270, { an: 'c', s: 27, col: GY });
    [['왜 필요한가', 230, 4.2], ['무엇을 만족해야 하나', 640, 4.45], ['어떻게 만들었나', 1050, 4.7]].forEach(([t, x, c], i) => { const a = p.P(c); fade(a, () => { rect(x - 158, 382, 316, 84, { f: '#141920', col: i < 2 ? YE : '#5d6672', w: 3, r: 10 }); txt(t, x, 424, { an: 'c', s: 28, w: 500 }) }); if (i) arrow(x - 244, 424, x - 168, 424, { al: a }) }) });
};

/* ---------- from requirements to structure, with how each step works ---------- */
const RS = ['모델 하나', '몇 개든', '빠진 값', '크기 차이', '지금 · 다음', '메쉬 무관', '되찾기'];
const rq = (n, cx, y, al = 1) => fade(al, () => { g.font = `500 18px ${FONT.sans}`; const w = g.measureText(RS[n - 1]).width + 42; rect(cx - w / 2, y - 13, w, 26, { col: '#6b6330', f: '#1b1a10', w: 1.5, r: 13 }); badge(n, cx - w / 2 + 14, y, { r: 10 }); txt(RS[n - 1], cx - w / 2 + 30, y + 1, { s: 18, w: 500, col: '#e9dda0' }) });
const inset = (x, y, w, h, t, al, f) => fade(al, () => { rect(x, y, w, h, { f: '#0f141a', col: '#39424e', w: 2, r: 12 }); txt(t, x + 22, y + 30, { s: 21, col: YE, w: 500 }); f(x, y) });
const sbox = (x, y, w, h, a, b, o = {}) => { rect(x, y, w, h, { f: '#161b23', col: o.col || '#8d96a3', w: 2, r: 6 }); txt(a, x + w / 2, y + h / 2 - (b ? 11 : 0), { an: 'c', s: o.s || 21, f: o.f || 'sans' }); if (b) txt(b, x + w / 2, y + h / 2 + 13, { an: 'c', s: 17, col: GY, f: 'num' }) };
const miniwave = (x, y, w, h, v, n = 3) => { rect(x, y, w, h, { col: '#2f3946', f: '#0e1218', r: 6 }); for (let k = n - 1; k >= 0; k--) { const L = []; for (let j = 0; j <= 80; j++) L.push([x + 6 + (w - 12) * j / 80, y + h / 2 - (h / 2 - 7) * Math.sin(Math.PI * 2 ** k * (j / 80 * 2 - 1) * 1.2)]); poly(L, { col: [BL, TE, '#4a7f97'][k], w: 1.6 }) } const X1 = x + 6 + (w - 12) * (v + 1) / 2; line(X1, y + 3, X1, y + h - 3, { col: YE, w: 2 }) };
const EM = rmsOf(X.e[5]) * 2;
SC.map = p => { head('조건에서 구조로');
  const zoom = p.E(1, 1.75), sl = p.P(2, 1.1), out = 1 - p.P(3, .7), V = viewAt(mix(mix(486, 640, zoom), 300, sl), mix(262, 330, zoom), mix(400, 1000, zoom), -118 - p.t * .5, 27, P10);
  fade(out, () => { cloud(V, { col: '#59657a', r: mix(2.4, 4.4, zoom), al: 1 - .6 * sl }); const ma = (1 - .7 * zoom) * (1 - sl), i0 = 1 - p.P(1, .5);
    jebMarks(V, p.P(.2, .6) * ma, p.P(.45, .6) * ma, { r: mix(3.4, 5.2, zoom), p: p.P(.45, .9), len: .2 });
    { const G = g.createLinearGradient(0, 560, 0, 632); G.addColorStop(0, 'rgba(11,13,17,0)'); G.addColorStop(1, BG); A(); g.fillStyle = G; g.fillRect(0, 560, 1280, 72) }
    jebTag(V, FIXI, '고정', '볼트 구멍 · node 131개', 226, 500, FXC, p.P(.22, .6) * i0); jebTag(V, LOADI, '수직 하중 35.6 kN', '귀 부분 · node 93개', 226, 130, OR, p.P(.47, .6) * i0); jebCard(930, 110, p.P(.08, .7) * i0);
    const q = V(...P10); ring(q, YE, 15, p.P(1, .8)); txt('node 10', q[0], q[1] - 36, { an: 'c', s: 27, al: p.P(1.2), col: YE, w: 500 });
    for (let k = 0; k < 6; k++) { const a = p.P(2 + k * .04, .8); if (a > 0) { const x = mix(q[0], 660, a), y = mix(q[1], 128 + k * 66, a); fade(a, () => valRow(k, x, y, 380 * a + 2, { h: 52, s: 27 })) } }
    fade(p.P(2.36), () => { brk(1062, 130, 244, 1, { col: GY }); txt('해석의 조건', 1080, 187, { s: 24, col: GY }) }); fade(p.P(2.66), () => { brk(1062, 262, 508, 1, { col: GY }); txt('해석의 결과', 1080, 385, { s: 24, col: GY }) }) });
  const o = p.P(13, .9), d = 1 - .78 * o, c1 = p.P(4), c2 = p.P(6) * d, c3 = p.P(8) * d, c4 = p.P(10) * d, c5 = p.P(12) * d;
  fade(p.P(3, .8), () => { const mid = chain(p, [1, c1 * (1 - .78 * o * 0), c2, c3, c4, c5]), Y = k => 150 + k * 52;
    /* the seven requirements, named once */
    fade(p.I(3.12, 4, .5), () => { txt('일곱 조건', 330, 152, { s: 23, col: GY }); for (let i = 0; i < 7; i++) { const x = 330 + (i > 3 ? 430 : 0), y = 206 + (i % 4) * 62, a = p.P(3.15 + i * .05, .5); badge(i + 1, x + 16, y, { al: a }); txt(RQ[i], x + 46, y, { s: 25, w: 500, al: a }) } txt('노란 번호가 붙은 곳이 그 조건을 푸는 단계', 760, 392, { s: 22, col: YE, al: p.P(3.6) }) });
    const lab = (x, s, a, r, cx) => fade(a, () => { txt(s, x, 498, { an: 'c', s: 24 }); r.forEach((n, i) => rq(n, cx || x, r.length > 1 ? 92 + i * 30 : 122)) });
    lab(341, '값 → 벡터', c1, [2, 3]); lab(527, '이름과 상태', c2, [1, 5]); lab(676, '모으기', c3, [2, 3]); lab(798, '위치', c4, [6], 806); fade(p.P(11) * d, () => { txt('node token', 902, 498, { an: 'c', s: 24, col: YE, w: 500 }); txt('숫자 128개', 902, 526, { an: 'c', s: 19, col: GY }) }); lab(1055, '되찾기', c5, [7]);
    [[4, 6, '자리를 정하지 않는다', '값 하나가 토큰 하나'], [6, 8, '신경망은 하나만 쓴다', '이름과 상태는 따로 더한다'], [8, 10, '토큰이 몇 개든', 'attention으로 모은다'], [10, 12, '메쉬에 기대지 않는다', '위치는 좌표로만'], [12, 13, '담겼는지 확인한다', '물으면 값이 돌아온다'], [13, null, '크기가 다른 문제부터', '1단계: 크기 맞추기']].forEach(([c, e, a, b]) => fade(p.I(c + .08, e, .5), () => { txt(a, 600, 560, { an: 'r', s: 27 }); arrow(622, 560, 672, 560); txt(b, 694, 560, { s: 27, col: YE, w: 500 }) }));
    txt('색 띠 하나가 벡터, 색 하나가 숫자 하나: 파랑은 양수, 빨강은 음수 (숫자 128개 중 32개를 그림)', 640, 606, { an: 'c', s: 20, col: GY, al: p.P(4.3) });
    /* how a value becomes a vector */
    inset(450, 144, 800, 318, '값 하나가 벡터가 되는 과정: 응력', p.I(5, 6, .5), (x, y) => { const y1 = y + 104, y2 = y + 222, a = c => p.P(5 + c, .5);
      txt('212 MPa', x + 26, y1, { s: 29, f: 'num', col: YE }); fade(a(.06), () => { arrow(x + 152, y1, x + 188, y1, { h: 9 }); sbox(x + 196, y1 - 33, 130, 66, '÷ 크기', '80.5 MPa') }); fade(a(.14), () => { arrow(x + 334, y1, x + 370, y1, { h: 9 }); txt('2.63', x + 378, y1, { s: 29, f: 'num' }) }); fade(a(.2), () => { arrow(x + 448, y1, x + 484, y1, { h: 9 }); sbox(x + 492, y1 - 33, 110, 66, 'asinh', '누르기', { f: 'num' }) }); fade(a(.27), () => { arrow(x + 610, y1, x + 646, y1, { h: 9 }); txt('1.69', x + 654, y1, { s: 29, f: 'num', col: YE }); txt('1 안팎의 수', x + 685, y1 + 34, { an: 'c', s: 18, col: GY }) });
      fade(a(.4), () => { txt('1.69', x + 26, y2, { s: 29, f: 'num', col: YE }); arrow(x + 96, y2, x + 132, y2, { h: 9 }); miniwave(x + 140, y2 - 34, 150, 68, .28); txt('파동 8개의 sin, cos', x + 215, y2 + 54, { an: 'c', s: 18, col: GY }) });
      fade(a(.52), () => { arrow(x + 296, y2, x + 326, y2, { h: 9 }); strip(x + 334, y2 - 15, 130, 30, FE, { dir: 'h', n: 19, m: 1.2, col: '#8d96a3' }); txt('숫자 19개', x + 399, y2 + 54, { an: 'c', s: 18, col: GY }) });
      fade(a(.64), () => { arrow(x + 470, y2, x + 500, y2, { h: 9 }); sbox(x + 508, y2 - 33, 72, 66, 'MLP', null, { f: 'num' }); arrow(x + 586, y2, x + 616, y2, { h: 9 }); strip(x + 624, y2 - 17, 150, 34, Z(5), { dir: 'h', col: YE }); txt('숫자 128개 = 값 토큰', x + 699, y2 + 54, { an: 'c', s: 18, col: YE }) }) });
    fade(p.I(5.64, 6, .4), () => rect(262, Y(5) - 4, 158, 42, { col: YE, w: 3, r: 4 }));
    /* names and states are rows of tables */
    inset(640, 144, 610, 318, '이름과 상태는 표에서 한 줄을 꺼낸다', p.I(7, 8, .5), (x, y) => { const a = c => p.P(7 + c, .5), NR = [['변위 x', 0, BL], ['변위 y', 1, TE], ['변위 z', 2, GN], ['응력', 3, YE]], SR = [['지금', 0], ['다음', 1], ['없음', 2], ['이전', 3]];
      txt('이름 표 · 22줄', x + 24, y + 62, { s: 18, col: GY }); NR.forEach(([t, i, c], r) => { const yy = y + 78 + r * 27; if (r === 3) rect(x + 18, yy - 2, 278, 26, { f: YE, al: .2 * a(.12), r: 4 }); txt(t, x + 92, yy + 11, { an: 'r', s: 18, col: c }); strip(x + 102, yy, 186, 22, X5.nameT[i], { dir: 'h', col: c, m: EM, bw: 1.5 }) }); txt('⋮', x + 195, y + 196, { an: 'c', s: 20, col: GY });
      fade(a(.35), () => { txt('상태 표 · 4줄', x + 328, y + 62, { s: 18, col: GY }); SR.forEach(([t, i], r) => { const yy = y + 78 + r * 27; if (r === 1) rect(x + 322, yy - 2, 268, 26, { f: YE, al: .2 * a(.5), r: 4 }); txt(t, x + 378, yy + 11, { an: 'r', s: 18, col: PU }); strip(x + 388, yy, 194, 22, X5.stateT[i], { dir: 'h', col: PU, m: EM, bw: 1.5 }) }) });
      fade(a(.62), () => { const yy = y + 250, L = [[x + 24, 120, X5.nameT[3], YE, '응력의 줄'], [x + 172, 120, X5.stateT[1], PU, '다음의 줄'], [x + 320, 90, X.wtag[5], OR, 'tag'], [x + 466, 120, X.e[5], WH, '식별 벡터']]; L.forEach(([sx, w, v, c, t], i) => { strip(sx, yy, w, 26, v, { dir: 'h', col: c, m: EM, bw: i === 3 ? 3 : 2 }); txt(t, sx + w / 2, yy + 44, { an: 'c', s: 17, col: c === WH ? WH : c }); if (i) txt(i === 3 ? '=' : '+', sx - 14, yy + 13, { an: 'c', s: 24 }) }) }) });
    fade(p.I(7.62, 8, .4), () => rect(448, Y(5) - 4, 158, 42, { col: YE, w: 3, r: 4 }));
    /* attention is a weighted average */
    inset(780, 144, 470, 318, 'attention = 가중 평균', p.I(9, 10, .5), (x, y) => { const a = c => p.P(9 + c, .5); txt('학습된 query가 준 가중치', x + 448, y + 30, { an: 'r', s: 17, col: GY });
      for (let k = 0; k < 7; k++) { const yy = y + 62 + k * 27, w = X.pw[0][k], b = p.P(9.25 + k * .04, .6); txt(TNK[k], x + 104, yy + 10, { an: 'r', s: 18, col: TNC[k] }); rect(x + 116, yy, Math.max(2, 560 * w * b), 20, { f: TNC[k], r: 3, al: .88 }); txt((100 * w).toFixed(0) + ' %', x + 124 + 560 * w * b, yy + 10, { s: k === 6 ? 22 : 18, f: 'num', col: k === 6 ? WH : GY, al: b }) }
      fade(a(.05), () => txt('query · 토큰 = 점수  →  softmax  →  가중치', x + 24, y + 268, { s: 18, col: '#cfd6de' })); fade(a(.6), () => txt('가중치 × 토큰을 모두 더하면 벡터 하나', x + 24, y + 296, { s: 18, col: YE })) });
    /* position */
    inset(930, 144, 320, 318, '위치 벡터', p.I(10, 11, .5), (x, y) => { const a = c => p.P(10 + c, .5), cx = x + 160; txt('(' + X.xn.map(v => f2(v)).join(', ') + ')', cx, y + 72, { an: 'c', s: 25, f: 'num', col: YE }); txt('중심을 빼고 크기로 나눈 좌표', cx, y + 100, { an: 'c', s: 16, col: GY });
      fade(a(.3), () => { arrow(cx, y + 114, cx, y + 132, { h: 8 }); miniwave(cx - 100, y + 136, 200, 50, X.xn[0] * 1.6); txt('sin, cos', cx + 14, y + 199, { s: 16, col: GY }) }); fade(a(.45), () => { arrow(cx, y + 190, cx, y + 208, { h: 8 }); sbox(cx - 44, y + 212, 88, 40, 'MLP', null, { f: 'num' }) }); fade(a(.6), () => { arrow(cx, y + 256, cx, y + 274, { h: 8 }); strip(cx - 100, y + 278, 200, 24, X.pv, { dir: 'h', col: PU }) }) });
    if (o > 0) { rect(26, 136, 404, 336, { col: YE, w: 3, al: o, r: 10 }); rq(4, 90, 112, o) } }) };

/* ---------- identity: names and states are rows of tables ---------- */
const NTAB = [['변위 x', 0, BL], ['변위 y', 1, TE], ['변위 z', 2, GN], ['응력', 3, YE], ['고정', 5, '#d5dae1'], ['하중 z', 9, OR], ['탄성계수', 13, PU], null, ['이름 모름', 21, GY]];
const STAB = [['지금', '이미 주어진 값', 0], ['다음', '구해야 할 값과 그때의 하중', 1], ['없음', '재료처럼 상태가 없는 값', 2], ['이전', '지금보다 앞선 값', 3]];
const T64 = (() => { const r = rnd(64), o = []; for (let i = 0; i < 64; i++) o.push(Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(6.283 * r())); return o })();
SC.ident = p => { head('무엇의 값인가', 2, [2, 5]);
  const cf = 1 - p.P(1.94, .7), re = p.P(7.36, .8), sp = Math.max(cf, re), sh = re > 0 ? p.E(7.5, 7.98) : 0;
  fade(sp, () => { const V = view(600, 350, 19.5, -90 + 9 * Math.sin((p.t - 6) * .16), 26); axes3(V, 18, { al: .8, z: .62 });
    const rev = re > 0 ? 1 : p.E(.42, .8), at = (c, i, f) => V(...X.idc[c][i].map((x, j) => x + X.ide[c][j] * f));
    if (sh > .02) [0, 1, 2].forEach(c => poly(X.idc[c].map((_, i) => at(c, i, 0)), { col: UC[c], w: 2, al: .22 }));
    [0, 1, 2].forEach(c => { const n = Math.max(2, Math.round(121 * rev)), P = []; for (let i = 0; i < n; i++) P.push(at(c, i, sh)); poly(P, { col: UC[c], w: mix([13, 8, 3.5][c], 5, sh) }); if (rev < .99) dot(...P[P.length - 1].slice(0, 2), 8, { col: UC[c] }) });
    if (sh > .02) [0, 1, 2].forEach(c => { const a = at(c, 60, 0), b = at(c, 60, sh); arrow(a[0], a[1], b[0], b[1], { col: UC[c], w: 3.5, h: 13, dash: [7, 5] }) });
    [0, 1, 2].forEach(c => { const e = at(c, 120, sh), y0 = 350 + (c - 1) * 34 - 86, A0 = [1010, y0]; txt(UK[c], mix(A0[0], e[0] + 16, sh), mix(A0[1], e[1], sh), { s: 27, col: UC[c], w: 500, al: p.P(.3) }) });
    txt('−3', at(0, 0, 0)[0], at(0, 0, 0)[1] + 34, { an: 'c', s: 23, f: 'num', col: GY, al: rev * (1 - sh) }); txt('v = 3', at(0, 120, 0)[0], at(0, 120, 0)[1] + 34, { an: 'c', s: 23, f: 'num', col: GY, al: rev > .95 ? Math.max(0, 1 - 4 * sh) : 0 });
    txt('곡선의 길이 34,  서로의 간격은 1.2 이하', 600, 588, { an: 'c', s: 25, col: GY, al: p.P(.8) * (1 - p.P(1, .5)) });
    fade(p.I(1, 1.94), () => { const q = at(0, 90, 0); ring(q, WH, 15); link([q[0], q[1] - 18], [430, 200], { col: GY, w: 2 }); rect(196, 138, 470, 74, { f: '#141920', col: '#5d6672' }); txt('v = 1.5', 220, 175, { s: 30, f: 'num' }); txt('변위 x?', 346, 175, { s: 25, col: BL }); txt('변위 y?', 450, 175, { s: 25, col: TE }); txt('변위 z?', 554, 175, { s: 25, col: GN }) });
    fade(p.P(8, .8), () => { [0, 1, 2].forEach(c => { const q = V(...X.idz[c].map((x, j) => x + X.ide[c][j])); ring(q, UC[c], 11); dot(q[0], q[1], 5, { col: WH }); txt(VT[c + 2][0], q[0] + 4, q[1] - 28, { an: 'c', s: 26, f: 'num' }) }); txt('곡선 사이의 간격 1.2 → 14 이상', 600, 588, { an: 'c', s: 25, col: GY }) }) });
  /* the space of names */
  const nm = p.P(2.02) * (1 - p.P(3.96, .6)), s3 = p.P(3, 1.1); fade(nm, () => { const V = view(mix(620, 420, s3), 350, mix(29, 25, s3), 28 + (p.t - p.T(2)) * 3.4, 20); axes3(V, 8, { al: .7, z: .75 }); const o = V(0, 0, 0);
    X.vocab.forEach((w, i) => { const a = p.P(2.12 + i * .028, .7), k = w === 'von_mises', d = 1 - (k ? 0 : .72 * s3), q = V(...X.name3[i].map(x => x * a)), c = VKC[w] || '#b9c1cc'; if (a <= .01) return; arrow(o[0], o[1], q[0], q[1], { col: c, w: k ? 2 + 2.5 * s3 : 2, al: .55 * d + (k ? .4 * s3 : 0), h: 9 }); dot(q[0], q[1], 5 + (k ? 4 * s3 : 0), { col: c, al: d }); if (LBN.has(w)) txt(VKO[w], q[0] + (q[0] > o[0] ? 10 : -10), q[1] - 11, { an: q[0] > o[0] ? 'l' : 'r', s: 21 + (k ? 6 * s3 : 0), col: c, al: a * d }) });
    txt('이름 21개, 벡터 21개', 48, 596, { s: 22, col: GY, al: p.P(2.6) });
    const q = V(...X.name3[3]); fade(s3, () => ['브래킷', '접촉 해석', '2D 탄성'].forEach((s, i) => { const y = 206 + i * 116, a = p.P(3.1 + i * .1); fade(a, () => { rect(930, y, 280, 76, { f: '#141920', col: '#5d6672' }); txt(s, 952, y + 38, { s: 26 }); txt('응력', 1188, y + 38, { an: 'r', s: 27, col: YE, w: 500 }); link([926, y + 38], [q[0] + 12, q[1]], { col: YE, w: 2.5, p: a, run: p.t, ph: i * .3 }) }) })) });
  /* three tables -> three vectors -> the sum */
  fade(p.P(4) * (1 - p.P(7.32, .5)), () => { const m = rmsOf(X.e[2]) * 2, RX = 770, RW = 450, RY = i => 122 + i * 100, su = p.P(7.02, 1.1), tn = 1 - p.P(4.96, .5), ts = p.P(5) * (1 - p.P(5.96, .5)), tt = p.P(6) * (1 - p.P(6.96, .5));
    const R = [['변위 x', '이름', X.wname[2], BL], ['다음', '상태', X.wstate[2], PU], ['tag', '난수에서 만든 벡터', X.wtag[2], OR]];
    const row = (i, a) => fade(a, () => { const [t, s, v, c] = R[i], y = RY(i); txt(t, RX - 18, y + 14, { an: 'r', s: 27, col: c, w: 500 }); txt(s, RX - 18, y + 46, { an: 'r', s: 19, col: GY }); strip(RX, y, RW, 56, v, { dir: 'h', col: c, m }); if (i) txt('+', RX + RW + 26, y - 22, { an: 'c', s: 36 }); if (su > 0 && su < 1) strip(RX, mix(y, 446, su), RW, 56, v, { dir: 'h', col: c, m, al: .5 * (1 - su) }) });
    /* name table */
    fade(tn, () => { txt('이름 표', 60, 106, { s: 25, w: 500 }); txt('22줄 × 숫자 128개 · 학습으로 정해짐', 150, 107, { s: 19, col: GY });
      NTAB.forEach((r, k) => { const y = 132 + k * 42; if (!r) { txt('⋮', 380, y + 15, { an: 'c', s: 24, col: GY }); return } const [t, i, c] = r, on = k === 0 ? p.P(4.3, .5) * (1 - p.P(4.7, .4)) : k === 8 ? p.P(4.72, .5) : 0; if (on > 0) rect(44, y - 5, 548, 40, { f: YE, al: .2 * on, r: 5 }); txt(t, 176, y + 15, { an: 'r', s: 22, col: c, w: k === 0 ? 500 : 400 }); strip(192, y, 388, 30, X5.nameT[i], { dir: 'h', col: c, m, bw: 1.5 }) });
      txt('이름이 “변위 x” → 그 줄을 그대로 꺼낸다 (계산 없음)', 60, 532, { s: 21, col: YE, al: p.P(4.32) }); txt('표에 없는 이름 → “이름 모름”의 줄을 쓴다', 60, 566, { s: 21, col: YE, al: p.P(4.74) }) });
    { const f = p.E(4.4, 4.64); if (f > 0 && f < 1) strip(mix(192, RX, f), mix(132, RY(0), f), mix(388, RW, f), mix(30, 56, f), X.wname[2], { dir: 'h', col: BL, m }); row(0, f >= 1 ? 1 : 0) }
    /* state table */
    fade(ts, () => { txt('상태 표', 60, 106, { s: 25, w: 500 }); txt('4줄 × 숫자 128개', 150, 107, { s: 19, col: GY });
      STAB.forEach(([t, s, i], k) => { const y = 142 + k * 84, on = k === 1 ? p.P(5.42, .5) : k === 2 ? p.P(5.58, .5) * (1 - p.P(5.68, .5)) : 0; if (on > 0) rect(44, y - 8, 548, 72, { f: YE, al: .2 * on, r: 5 }); txt(t, 150, y + 15, { an: 'r', s: 24, col: PU, w: 500 }); strip(166, y, 414, 30, X5.stateT[i], { dir: 'h', col: PU, m, bw: 1.5 }); txt(s, 166, y + 48, { s: 18, col: GY }) });
      txt('브래킷: 하중, 변위, 응력 → “다음” · 고정 여부 → “없음”', 60, 520, { s: 21, col: YE, al: p.P(5.44) }); txt('인코더는 지금 값도 다음 값도 그대로 벡터에 담는다', 60, 558, { s: 21, al: p.P(5.68) }); txt('다음 값을 예측하는 모델은 그 뒤의 단계', 60, 590, { s: 19, col: GY, al: p.P(5.84) }) });
    { const f = p.E(5.46, 5.56); if (f > 0 && f < 1) strip(mix(166, RX, f), mix(226, RY(1), f), mix(414, RW, f), mix(30, 56, f), X.wstate[2], { dir: 'h', col: PU, m }); row(1, f >= 1 ? 1 : 0) }
    /* tag */
    fade(tt, () => { txt('tag', 60, 106, { s: 25, w: 500 }); txt('채널마다, 넣을 때마다 새로 뽑는 난수 64개', 112, 107, { s: 19, col: GY });
      strip(60, 250, 300, 30, T64, { dir: 'h', n: 64, m: 2.2, col: OR, bw: 1.5 }); txt('난수 64개', 210, 304, { an: 'c', s: 20, col: OR }); fade(p.P(6.3), () => { arrow(372, 265, 420, 265); sbox(430, 232, 150, 66, '행렬', '128 × 64') ; txt('학습됨', 505, 320, { an: 'c', s: 18, col: GY }) });
      txt('이름을 모르는 채널이 둘이어도 tag가 달라 구분된다', 60, 530, { s: 21, col: YE, al: p.P(6.52) }); txt('tag의 크기는 이름 벡터의 5분의 1쯤이라 색이 옅다', 60, 564, { s: 19, col: GY, al: p.P(6.66) }); txt('디코더에 물을 때에도 같은 tag를 쓴다 → 어느 채널을 묻는지 가리킨다', 60, 600, { s: 21, col: YE, al: p.P(6.76) }) });
    { const f = p.E(6.38, 6.6); if (f > 0 && f < 1) arrow(590, 265, mix(600, RX - 150, f), mix(265, RY(2) + 28, f), { col: OR }); row(2, p.P(6.56, .5)) }
    fade(su, () => { line(RX - 20, 420, RX + RW + 50, 420, { col: '#5d6672' }); txt('식별 벡터 e', RX - 18, 474, { an: 'r', s: 27, w: 500 }); strip(RX, 446, RW, 56, X.e[2], { dir: 'h', col: WH, bw: 3, m }); tex('e_k = W_{\\text{name}}[n_k] + W_{\\text{state}}[c_k] + W_t\\,t_k', 640, 566, { an: 'c', s: 30 }) }) }) };

/* ---------- attention from the start ---------- */
const AT = { z: [[-1.4, 1.5], [.5, 1.8], [1.6, 1]], q: [1.5, .5], c: [BL, GN, OR] }; AT.s = AT.z.map(z => z[0] * AT.q[0] + z[1] * AT.q[1]); AT.e = AT.s.map(Math.exp); AT.w = AT.e.map(v => v / AT.e.reduce((a, b) => a + b)); AT.o = [0, 1].map(j => AT.z.reduce((s, z, i) => s + AT.w[i] * z[j], 0));
AT.m = [0, 1].map(j => (AT.z[0][j] + AT.z[1][j] + AT.z[2][j]) / 3); AT.e2 = [AT.e[0], 0, AT.e[2]]; AT.w2 = AT.e2.map(v => v / (AT.e[0] + AT.e[2]));
const SUBN = ['₁', '₂', '₃', '₄'];
SC.attn = p => { head('Attention 기본', 3, [2, 3]);
  const O = [300, 470], U = 150, P2 = v => [O[0] + v[0] * U, O[1] - v[1] * U], pl = p.P(1) * (1 - p.P(4.97, .6)), T0 = 1 - p.P(.96, .5);
  /* 0: a weighted average */
  fade(T0, () => { txt('attention', 640, 150, { an: 'c', s: 46, f: 'serif', w: 600, col: YE }); txt('벡터 여러 개를 하나로 읽어 오는 가중 평균', 640, 212, { an: 'c', s: 28 });
    fade(p.P(.45), () => { for (let k = 0; k < 4; k++) { const y = 286 + k * 52; strip(330, y, 200, 34, TK(k + 2), { dir: 'h', col: CH[k + 2] }); link([536, y + 17], [742, 381], { col: CH[k + 2], w: [2, 5, 3, 12][k], run: p.t, ph: k * .2 }) } strip(750, 261, 40, 240, X.a, { col: WH, bw: 3 }); txt('토큰 여러 개', 430, 520, { an: 'c', s: 23, col: GY }); txt('벡터 하나', 770, 530, { an: 'c', s: 23, col: GY }); txt('선의 굵기 = 가중치', 640, 574, { an: 'c', s: 22, col: GY }) }) });
  /* 1-4: three tokens of two numbers in a plane */
  fade(pl, () => { for (let u = -1; u <= 2; u++) { const a = P2([u, 0]); line(a[0], O[1] - 1.9 * U, a[0], O[1] + 14, { col: '#232a34', w: 1 }); txt(f2(u, 0), a[0], O[1] + 30, { an: 'c', s: 18, f: 'num', col: DIM }) } for (let u = 0; u <= 1.5; u += .5) { const a = P2([0, u]); line(O[0] - 1.6 * U, a[1], O[0] + 2.25 * U, a[1], { col: '#232a34', w: 1 }) } line(O[0] - 1.6 * U, O[1], O[0] + 2.25 * U, O[1], { col: '#5d6672', w: 1.5 }); line(O[0], O[1] + 14, O[0], O[1] - 1.9 * U, { col: '#5d6672', w: 1.5 });
    txt('설명용 작은 예 · 숫자 2개짜리 벡터', 60, 104, { s: 20, col: GY });
    const res = p.P(4, .9), dimz = 1 - .45 * res;
    AT.z.forEach((z, i) => { const a = p.P(1.1 + i * .1, .7), q = P2(z); arrow(O[0], O[1], q[0], q[1], { col: AT.c[i], w: 4, h: 14, p: a, al: dimz }); fade(a, () => { tex(`z_${i + 1}`, q[0] + [-16, 0, 22][i], q[1] + [-20, -24, 4][i], { an: 'c', s: 28, col: AT.c[i] }); txt(`(${f2(z[0], 1)}, ${f2(z[1], 1)})`, q[0] + [-16, 0, 22][i], q[1] + [-50, -54, 34][i], { an: 'c', s: 19, f: 'num', col: GY, al: 1 - p.P(3, .5) }) }) });
    /* plain mean */
    const TP = AT.z.map(P2), MP = P2(AT.m), tri = al => TP.forEach((a, i) => { const b = TP[(i + 1) % 3]; line(a[0], a[1], b[0], b[1], { col: '#6b7583', w: 1.5, dash: [5, 6], al }) });
    fade(p.I(1.5, 2, .5), () => { tri(1); TP.forEach(a => line(a[0], a[1], MP[0], MP[1], { col: '#8d96a3', w: 1.3, al: .75 })); dot(MP[0], MP[1], 8, { col: '#cfd6de' }); txt('평균', MP[0] - 14, MP[1] - 22, { an: 'r', s: 22, col: '#cfd6de' }); txt('셋을 ⅓씩 섞는다', 760, 290, { s: 27 }); tex('\\tfrac13 z_1+\\tfrac13 z_2+\\tfrac13 z_3', 760, 346, { s: 30 }); txt('세 끝점의 한가운데에 놓인다', 760, 404, { s: 22, col: GY }) });
    /* query, scores */
    fade(p.P(2), () => { const q = P2(AT.q); arrow(O[0], O[1], q[0], q[1], { col: YE, w: 5, h: 15, p: p.P(2, .8), al: 1 - .6 * res }); tex('q', q[0] - 96, q[1] + 58, { an: 'c', s: 30, col: YE, al: 1 - .5 * res }); txt(`(${f2(AT.q[0], 1)}, ${f2(AT.q[1], 1)})`, q[0] - 78, q[1] + 60, { s: 19, f: 'num', col: GY, al: p.P(2.15) * (1 - p.P(3, .5)) }) });
    const X0 = 700, RY = i => 196 + i * 70, sc = p.P(2.32), sm = p.P(3), ex = p.P(3.25), wt = p.P(3.62);
    fade(sc, () => { txt('점수 = query와 토큰의 내적', X0, 118, { s: 23, col: YE, al: 1 - sm }); txt('점수', X0 + 250, 152, { an: 'r', s: 20, col: GY });
      AT.z.forEach((z, i) => { const a = p.P(2.36 + i * .14, .5), y = RY(i); fade(a, () => { tex(`q\\cdot z_${i + 1}`, X0, y, { s: 27, col: AT.c[i] }); fade(1 - sm, () => txt(`= ${f2(AT.q[0], 1)}×${z[0] < 0 ? '(' + f2(z[0], 1) + ')' : f2(z[0], 1)} + ${f2(AT.q[1], 1)}×${f2(z[1], 1)}`, X0 + 270, y + 34, { an: 'l', s: 18, f: 'num', col: GY })); txt(f2(AT.s[i]), X0 + 250, y, { an: 'r', s: 30, f: 'num' }) }) });
      txt('방향이 비슷할수록 크다', X0, 420, { s: 22, col: GY, al: p.P(2.72) * (1 - sm) }) });
    /* softmax */
    fade(sm, () => { txt('softmax: 지수 함수를 씌우고, 합으로 나눈다', X0, 118, { s: 23, col: YE }); fade(ex, () => { txt('exp', X0 + 362, 152, { an: 'r', s: 20, f: 'num', col: GY }); AT.e.forEach((v, i) => { arrow(X0 + 262, RY(i), X0 + 292, RY(i), { h: 8 }); txt(f2(v), X0 + 362, RY(i), { an: 'r', s: 27, f: 'num', col: '#cfd6de' }) }); line(X0 + 286, RY(2) + 36, X0 + 366, RY(2) + 36, { col: '#5d6672' }); txt('합 ' + f2(AT.e.reduce((a, b) => a + b)), X0 + 362, RY(2) + 62, { an: 'r', s: 22, f: 'num', col: GY }) });
      fade(wt, () => { txt('가중치', X0 + 470, 152, { an: 'r', s: 20, col: GY }); AT.w.forEach((v, i) => { arrow(X0 + 372, RY(i), X0 + 402, RY(i), { h: 8 }); txt((100 * v).toFixed(0) + ' %', X0 + 470, RY(i), { an: 'r', s: 30, f: 'num', col: AT.c[i] }); rect(X0 + 484, RY(i) - 13, Math.max(2, 70 * v * ease(wt)), 26, { f: AT.c[i], r: 3 }) }); txt('모두 양수, 합은 100 %', X0 + 300, RY(2) + 104, { s: 22, col: GY }) }) });
    /* the result */
    fade(res, () => { tri(.9); dot(MP[0], MP[1], 6, { col: '#cfd6de', al: .45 }); txt('평균', MP[0] - 12, MP[1] - 20, { an: 'r', s: 19, col: GY, al: .8 }); let c = [0, 0]; [2, 1, 0].forEach((i, n) => { const a = p.P(4.12 + n * .12, .6), nx = [c[0] + AT.w[i] * AT.z[i][0], c[1] + AT.w[i] * AT.z[i][1]], A0 = P2(c), B0 = P2(nx); if (AT.w[i] > .05) arrow(A0[0], A0[1], B0[0], B0[1], { col: AT.c[i], w: 6, h: 12, p: a }); c = nx });
      const q = P2(AT.o), a = p.P(4.5, .7); dot(q[0], q[1], 9, { col: WH, al: a }); fade(a, () => { txt('결과', q[0] + 18, q[1] - 18, { s: 24, w: 500 }) });
      fade(p.P(4.15), () => tex(`${(AT.w[0]).toFixed(2)}\\,z_1+${AT.w[1].toFixed(2)}\\,z_2+${AT.w[2].toFixed(2)}\\,z_3\\approx(${AT.o[0].toFixed(1)},\\ ${AT.o[1].toFixed(1)})`, X0, 524, { s: 29 })) }) });
  /* 5: learned matrices */
  fade(p.I(5, 6), () => { txt('무엇을 많이 읽을지는 학습된다', 640, 112, { an: 'c', s: 30, f: 'serif', col: YE, w: 600 });
    const y = 250; strip(120, y - 90, 36, 180, X.dec[0].q0, { col: YE, bw: 3 }); tex('q', 138, y + 116, { an: 'c', s: 28, col: YE }); arrow(170, y, 226, y); sbox(238, y - 38, 120, 76, '행렬', null); tex('W_Q', 298, y + 62, { an: 'c', s: 24, col: GY }); arrow(370, y, 426, y);
    strip(1124, y - 90, 36, 180, TK(5), { col: BL, bw: 3 }); tex('z_j', 1142, y + 116, { an: 'c', s: 28, col: BL }); arrow(1110, y, 1054, y); sbox(922, y - 38, 120, 76, '행렬', null); tex('W_K', 982, y + 62, { an: 'c', s: 24, col: GY }); arrow(910, y, 854, y);
    fade(p.P(5.3), () => { rect(440, y - 66, 400, 132, { f: '#141920', col: WH, w: 2.5, r: 10 }); txt('내적', 640, y - 38, { an: 'c', s: 24, w: 500 }); tex('\\text{점수}_j=\\frac{(W_Qq)\\cdot(W_Kz_j)}{\\sqrt{d}}', 640, y + 16, { an: 'c', s: 28 }) });
    fade(p.P(5.6), () => { tex('\\alpha_j=\\operatorname{softmax}(\\text{점수})_j,\\qquad \\text{결과}=\\sum_j \\alpha_j\\,W_Vz_j', 640, 440, { an: 'c', s: 30 }); txt('W가 붙은 행렬 셋은 모두 학습된다 · d는 행렬을 곱한 뒤의 벡터 길이 (이 모델은 32)', 640, 506, { an: 'c', s: 22, col: GY }) }) });
  /* 6: heads */
  fade(p.I(6, 7), () => { txt('multi-head attention: 같은 계산을 여러 벌', 640, 112, { an: 'c', s: 30, f: 'serif', col: YE, w: 600 });
    for (let h = 0; h < 4; h++) { const x = 70 + h * 240, a = p.P(6.1 + h * .08, .6); fade(a, () => { rect(x, 160, 216, 300, { f: '#10151b', col: '#39424e', w: 2, r: 10 }); txt('head ' + (h + 1), x + 108, 186, { an: 'c', s: 22, w: 500 }); for (let k = 0; k < 7; k++) { const w = X5.pwh[0][h][k], y = 212 + k * 34; txt(TNK[k], x + 76, y + 12, { an: 'r', s: 16, col: TNC[k] }); rect(x + 84, y, Math.max(2, 118 * w), 24, { f: TNC[k], r: 3, al: .88 }) } }) }
    fade(p.P(6.45), () => { arrow(1012, 310, 1044, 310, { h: 10 }); sbox(1050, 160, 160, 300, '', null); txt('네 결과를\n이어 붙여\n행렬 하나', 1130, 310, { an: 'c', s: 23 }) });
    txt('10번 node에서 첫째 query가 준 실제 가중치: head마다 읽는 토큰이 다르다', 640, 540, { an: 'c', s: 22, col: GY, al: p.P(6.3) }); txt('이 모델: head 4개, head 하나가 숫자 32개씩', 640, 584, { an: 'c', s: 24, al: p.P(6.6) }) });
  /* 7: self and cross */
  fade(p.I(7, 8), () => { const tk = (x, y, k) => strip(x, y, 120, 26, TK(k), { dir: 'h', col: CH[k], n: 16 });
    fade(p.P(7.02), () => { rect(60, 130, 540, 420, { f: '#10151b', col: '#39424e', w: 2, r: 12 }); txt('self-attention', 330, 168, { an: 'c', s: 28, f: 'num', col: YE }); txt('토큰이 서로를 query로 삼아 읽는다', 330, 206, { an: 'c', s: 21, col: GY });
      for (let k = 0; k < 4; k++) { tk(110, 252 + k * 62, k + 2); tk(430, 252 + k * 62, k + 2) } const j = Math.floor((p.t * .9) % 4); for (let k = 0; k < 4; k++) link([424, 265 + j * 62], [236, 265 + k * 62], { col: CH[j + 2], w: 1.5 + 5 * X.sa[j + 3][k + 3] / .5, al: .9 }); txt('읽히는 토큰', 170, 512, { an: 'c', s: 19, col: GY }); txt('읽는 토큰 (차례로)', 490, 512, { an: 'c', s: 19, col: GY }) });
    fade(p.P(7.5), () => { rect(680, 130, 540, 420, { f: '#10151b', col: '#39424e', w: 2, r: 12 }); txt('cross-attention', 950, 168, { an: 'c', s: 28, f: 'num', col: YE }); txt('따로 둔 query가 토큰들을 읽는다', 950, 206, { an: 'c', s: 21, col: GY });
      for (let k = 0; k < 4; k++) { tk(730, 252 + k * 62, k + 2); link([856, 265 + k * 62], [1056, 358], { col: CH[k + 2], w: 1.5 + 16 * X.pw[0][k + 3], run: p.t, ph: k * .2 }) } rect(1064, 318, 40, 80, { f: '#161b23', col: WH, w: 3 }); tex('q', 1084, 358, { an: 'c', s: 26 }); txt('query', 1084, 424, { an: 'c', s: 19, col: GY }); txt('토큰', 790, 512, { an: 'c', s: 19, col: GY }) }) });
  /* 8: mask */
  fade(p.P(8), () => { const m = p.E(8.3, 8.62), X0 = 250, RY = i => 190 + i * 96; txt('mask: 읽지 말아야 할 토큰', 640, 112, { an: 'c', s: 30, f: 'serif', col: YE, w: 600 }); txt('점수', X0 + 250, 150, { an: 'r', s: 20, col: GY }); txt('가중치', X0 + 470, 150, { an: 'r', s: 20, col: GY });
    AT.z.forEach((z, i) => { const y = RY(i), off = i === 1, w = mix(AT.w[i], AT.w2[i], m); tex(`q\\cdot z_${i + 1}`, X0, y, { s: 28, col: AT.c[i], al: off ? 1 - .5 * m : 1 }); if (off) { fade(1 - m, () => txt(f2(AT.s[i]), X0 + 250, y, { an: 'r', s: 30, f: 'num' })); fade(m, () => { tex('-\\infty', X0 + 250, y, { an: 'r', s: 32, col: RE }); txt('값 없음', X0 + 84, y + 36, { s: 19, col: RE }) }) } else txt(f2(AT.s[i]), X0 + 250, y, { an: 'r', s: 30, f: 'num' });
      arrow(X0 + 290, y, X0 + 350, y, { h: 9 }); txt(off && m > .98 ? '0' : (100 * w).toFixed(0) + ' %', X0 + 470, y, { an: 'r', s: 30, f: 'num', col: off ? mixc('#9BD770', RE, m) : AT.c[i] }); rect(X0 + 490, y - 15, Math.max(2, 300 * w), 30, { f: AT.c[i], r: 3 }) });
    txt('나머지 토큰끼리 합이 다시 100 %가 된다', 640, 520, { an: 'c', s: 24, al: p.P(8.66) }); txt('0을 넣은 것과 달리, 결과에 아무 영향도 주지 않는다', 640, 566, { an: 'c', s: 22, col: GY, al: p.P(8.8) }) }) };

/* ---------- pooling, with the real scores of one head ---------- */
SC.pool = p => { head('하나로 모으기', 3, [2, 3]); const Y = k => 106 + k * 70, qy = [196, 430], out4 = p.P(6, .8), g1 = 1 - p.P(6.95, .7), T7 = X.tok, hp = p.P(3, .6) * (1 - p.P(4.97, .5));
  fade(g1 * (1 - .75 * out4), () => { for (let k = 0; k < 7; k++) { const a = p.P(k ? .02 + (7 - k) * .04 : .45, .7); if (a <= 0) continue; txt(TNK[k], 142, Y(k) + 21, { an: 'r', s: 25, col: TNC[k], al: a, w: 500 }); strip(160, Y(k), 220 * a, 42, T7[k], { dir: 'h', col: TNC[k], al: a, bw: k ? 2 : 3 }) } });
  fade(p.I(1, 1.95), () => { const x = j => 500 + j * 84, sweep = -1 + 8.5 * p.L(1.25, .98 + 1); for (let j = 0; j < 7; j++) txt(TNK[j], x(j), 76, { an: 'c', s: 20, col: TNC[j] });
    for (let i = 0; i < 7; i++) { const on = clamp(1 - Math.abs(sweep - i)); if (on > 0) { rect(454, Y(i) - 8, 592, 58, { f: YE, al: .13 * on }); } for (let j = 0; j < 7; j++) { const r = 34 * Math.sqrt(X.sa[i][j] / .5), a = p.P(1.05 + (i + j) * .025, .6); dot(x(j), Y(i) + 21, 34, { f: 0, ring: '#1f2630', w: 1.5, al: a }); dot(x(j), Y(i) + 21, r * a, { col: TNC[j], al: .5 + .5 * on }) } }
    txt('행: 읽는 토큰\n열: 읽히는 토큰', 1080, 300, { s: 23, col: GY }); txt('self-attention\nblock 한 층', 1080, 190, { s: 19, col: GY }); txt('다른 채널을 읽어\n자기 벡터를 고친다', 1080, 420, { s: 22, col: YE, al: p.P(1.36) }) });
  /* two learned queries */
  fade(p.P(2) * g1, () => { [0, 1].forEach(q => { const lit = p.t < p.T(3) ? .75 : q === 0 ? mix(1, .13, p.P(5, .6)) + .87 * p.P(5.97, .5) : mix(.75, .13, p.P(3, .6)) + .87 * p.P(5, .6), w0 = p.t < p.T(4) ? .4 : 1, dim = 1 - .82 * out4;
      const j4 = p.P(6.3, .9); for (let k = 0; k < 7; k++) link([386, Y(k) + 21], [mix(742, 792, j4), mix(qy[q], q ? 377 : 247, j4)], { col: TNC[k], w: 1 + 26 * X.pw[q][k] * mix(.4, 1, w0), p: p.P(2.2 + q * .2, 1), al: clamp(lit) * dim * .92 * (q === 0 ? 1 - .7 * hp : 1), run: p.t, ph: k * .17 + q * .4 });
      fade((q === 0 ? p.I(4.5, 5) : p.I(5, 5.98)), () => { for (let k = 0; k < 7; k++) { const v = X.pw[q][k], big = v > .2; rect(383, Y(k) + 1, 82, 40, { f: BG, r: 0 }); txt((100 * v).toFixed(0) + ' %', 454, Y(k) + 21, { an: 'r', s: big ? 29 : 23, f: 'num', col: big ? WH : GY }) } });
      const pp = p.P(6 + q * .06, .8); fade((1 - pp) * (q ? 1 - hp : 1), () => { rect(748, qy[q] - 62, 40, 124, { f: '#161b23', col: WH, w: 3 }); txt('q' + (q ? '₂' : '₁'), 768, qy[q], { an: 'c', s: 28, f: 'num' }); txt('학습된\nquery ' + (q + 1), 806, qy[q], { s: 25 }) });
      const jn = p.P(6.3, .9); fade(pp, () => { const x = mix(748, 800, jn), y = mix(qy[q] - 62, q ? 314 : 184, jn); strip(x, y, 40, mix(124, 126, jn), X.p[q], { col: q ? TE : BL, n: 20, bw: 3 }); txt('가중합 ' + (q + 1), x + 20, q ? y + mix(150, 154, jn) : y - 28, { an: 'c', s: 25 }) }) });
    fade(p.I(2.5, 3, .5), () => txt('query가 둘이면\n서로 다른 것을\n읽어 올 수 있다', 960, 312, { s: 23, col: '#cfd6de' }));
    fade(p.P(6.52), () => { arrow(856, 312, 916, 312); box(926, 262, 100, 100, '행렬', { col: '#8d96a3' }); arrow(1034, 312, 1092, 312); strip(1106, 170, 44, 284, X.a, { col: WH, bw: 4 }); txt('숫자 128개', 1128, 490, { an: 'c', s: 26, w: 500 }) });
  });
  /* scores of head 1, then the four heads and their mean (query 1) */
  fade(hp, () => { const four = p.P(4, .8), X0 = 930, sc = X5.psc[0][0], W = X5.pwh[0], bw = mix(190, 46, four);
    fade(1 - four, () => { txt('점수', X0 + 30, 82, { an: 'r', s: 20, col: GY }); txt('가중치', X0 + 78, 82, { s: 20, col: GY, al: p.P(3.55) }); });
    for (let k = 0; k < 7; k++) { const y = Y(k) + 21, a = p.P(3.12 + k * .03, .5); fade((1 - four) * a, () => { txt(f2(sc[k]), X0 + 30, y, { an: 'r', s: k === 6 ? 29 : 24, f: 'num', col: k === 6 ? WH : '#cfd6de' }); arrow(X0 + 40, y, X0 + 68, y, { h: 8, al: p.P(3.55) }) });
      for (let h = 0; h < 4; h++) { const al = h ? four * p.P(4.05 + h * .06, .5) : p.P(3.6 + k * .02, .5), x = mix(X0 + 78, X0 + h * 58, h ? 1 : four); fade(al, () => rect(x, y - 15, Math.max(2, bw * W[h][k] * (h ? 1 : 1)), 30, { f: TNC[k], r: 3, al: .9 })) }
      fade((1 - four) * p.P(3.62 + k * .02, .5), () => txt((100 * W[0][k]).toFixed(0) + ' %', X0 + 86 + 190 * W[0][k], y, { s: k === 6 ? 29 : 22, f: 'num', col: k === 6 ? WH : GY }));
      fade(four * p.P(4.5, .5), () => txt((100 * X.pw[0][k]).toFixed(0) + ' %', X0 + 300, y, { an: 'r', s: k === 6 ? 29 : 23, f: 'num', col: k === 6 ? WH : GY })) }
    fade(four, () => { for (let h = 0; h < 4; h++) txt('head ' + (h + 1), X0 + h * 58 + 23, 82, { an: 'c', s: 17, col: GY, al: p.P(4.05 + h * .06, .5) }); txt('평균', X0 + 300, 82, { an: 'r', s: 20, col: YE, al: p.P(4.5) }) });
    txt(four > .5 ? '첫째 query의 가중치: head 네 개와 그 평균' : '첫째 query, 첫 번째 head', X0 + 110, 612, { an: 'c', s: 20, col: GY }); txt('점수 → softmax → 가중치', X0 + 110, 586, { an: 'c', s: 20, col: '#cfd6de', al: p.P(3.55) * (1 - four) }) });
  /* any number of channels */
  fade(p.I(7, 8), () => { const nb = TNK.map((s, i) => [s, TNC[i]]), nc = [['빈 토큰', TNC[0]], ...CT.map((s, i) => [s, CC[i]])], np = [['빈 토큰', TNC[0]], ['응력', YE]];
    mini(30, 390, 2, X.plate.pw, X.plate.a, np, '채널 1개', p, 7.05); mini(450, 390, 7, X.pw, X.a, nb, '채널 6개', p, 7.2); mini(870, 390, 16, X.contact.pw, X.contact.a, nc, '채널 15개', p, 7.35);
    txt('같은 query, 같은 크기의 결과', 640, 588, { an: 'c', s: 28, w: 500, al: p.P(7.6) }) });
  /* mask */
  fade(p.P(8), () => { const m = p.E(8.22, 8.5), x0 = 330, U = 780; txt('첫째 query의 가중치', x0, 88, { s: 24, col: GY });
    for (let k = 0; k < 7; k++) { const w = mix(X.pw[0][k], X.pw_drop[0][k], m), off = k === 2, y = 112 + k * 64; txt(TNK[k], 292, y + 22, { an: 'r', s: 26, col: TNC[k], w: 500, al: off ? 1 - .5 * m : 1 }); rect(x0, y, Math.max(1.5, U * w), 44, { f: TNC[k], r: 4, al: .88 }); txt(off && m > .98 ? '0' : (100 * w).toFixed(1) + ' %', x0 + U * w + 14, y + 22, { s: 28, f: 'num', col: off ? RE : WH }); if (off) fade(m, () => { txt('값 없음 → mask', x0 + 60, y + 22, { s: 25, col: RE, al: clamp((m - .97) / .03) }); line(212, y + 22, 296, y + 22, { col: RE, w: 3 }) }) }
    txt('나머지 토큰끼리 합이 다시 100 %가 된다', 640, 576, { an: 'c', s: 26, al: p.P(8.42) }); txt('이 브래킷에서 하중은 node 93개에만 값이 있다 · 나머지 4,909개 node에서는 하중 토큰이 이렇게 빠진다', 640, 612, { an: 'c', s: 21, col: YE, al: p.P(8.6) }) }) };
/* ---------- wherever the bracket is on screen, say which analysis it is ---------- */
{ const wrap = (id, f) => { const o = SC[id]; SC[id] = p => { o(p); f(p) } };
  wrap('pos', p => jebCap(1236, 598, Math.max(1 - p.P(1, .7), p.P(2, .8)), 'r'));
  wrap('allnodes', p => jebCap(48, 92, 1 - p.P(2.1, .6)));
  wrap('dec', p => jebCap(48, 92, Math.max(1 - p.P(5, .8), p.P(7, .8))));
  wrap('train', p => jebCap(48, 92, 1 - p.P(1, .7))) }
window.XF = [jebCard, jebCap, jebTag, rq, inset, sbox, miniwave, String(JEBR), String(RS), String(NTAB), String(STAB)];
