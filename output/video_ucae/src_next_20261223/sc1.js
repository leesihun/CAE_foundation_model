window.KOTEXT = '가나다라마바사아자차카타파하→ ×÷=≈·⋮⋯%−';
const SC = {}, Z = k => X.z[k], TK = k => X.tok[k + 1], P10 = D[9].p, PK = X.pick;
const valRow = (k, x, y, w, o = {}) => { const h = o.h || 48; rect(x, y, w, h, { f: '#141920', col: CH[k], al: o.al, w: o.on ? 3.5 : 2 }); txt(KO[k], x + 16, y + h / 2, { s: o.s || 24, col: CH[k], al: o.al, w: 500 }); txt(VT[k][0] + (VT[k][1] ? ' ' + VT[k][1] : ''), x + w - 16, y + h / 2, { s: o.s || 24, an: 'r', al: o.al, f: 'num' }) };

const HK = (() => { const V = view(640, 318, 412, -122, 27), B = [], o = []; PK.forEach((i, j) => { const q = V(...D[i].p); if (o.length < 34 && !B.some(b => Math.abs(b[0] - q[0]) < 66 && Math.abs(b[1] - q[1]) < 30)) { B.push(q); o.push(j) } }); return o })();
const CT = ['부품 번호', '고정', '탄성계수', '푸아송비', '변위 x', '변위 y', '변위 z', '응력', '강제 변위 x', '강제 변위 y', '강제 변위 z', '다음 변위 x', '다음 변위 y', '다음 변위 z', '다음 응력'];
const CC = [GY, GY, PU, PU, BL, TE, GN, YE, OR, OR, OR, BL, TE, GN, YE];
/* the whole chain; g0 = which part is lit (null: all) */
const chain = (p, q) => { const y0 = 150, dy = 52, Y = k => y0 + k * dy, mid = y0 + 2.5 * dy + 17;
  fade(q[0], () => { for (let k = 0; k < 6; k++) { txt(KO[k], 40, Y(k) + 17, { s: 23, col: CH[k] }); txt(VT[k][0], 206, Y(k) + 17, { an: 'r', s: 24, f: 'num' }) } });
  fade(q[1], () => { for (let k = 0; k < 6; k++) { arrow(216, Y(k) + 17, 256, Y(k) + 17, { h: 9 }); strip(266, Y(k), 150, 34, Z(k), { dir: 'h', col: CH[k] }) } });
  fade(q[2], () => { for (let k = 0; k < 6; k++) { txt('+', 434, Y(k) + 17, { an: 'c', s: 28 }); strip(452, Y(k), 150, 34, X.e[k], { dir: 'h', col: CH[k] }) } });
  fade(q[3], () => { for (let k = 0; k < 6; k++) { A(); g.strokeStyle = CH[k]; g.lineWidth = 1 + 9 * X.pw[0][k + 1]; g.beginPath(); g.moveTo(608, Y(k) + 17); g.bezierCurveTo(655, Y(k) + 17, 655, mid, 700, mid); g.stroke() } strip(706, mid - 130, 32, 260, X.a, { col: WH }) });
  fade(q[4], () => { txt('+', 760, mid, { an: 'c', s: 30 }); strip(782, mid - 130, 32, 260, X.pv, { col: PU }); txt('=', 838, mid, { an: 'c', s: 30 }); strip(860, mid - 130, 38, 260, X.h, { col: YE, bw: 4 }) });
  fade(q[5], () => { box(990, mid - 50, 130, 100, '디코더', { col: TE, w: 3 }); arrow(908, mid, 982, mid); txt('10번 자리의 응력은?', 1055, mid - 136, { an: 'c', s: 25, col: YE }); arrow(1055, mid - 114, 1055, mid - 58); arrow(1128, mid, 1170, mid); txt('213', 1212, mid - 14, { an: 'c', s: 34, f: 'num', col: YE }); txt('MPa', 1212, mid + 20, { an: 'c', s: 22, f: 'num', col: YE }) });
  return mid };
/* scale */
const KS = [1, 2, 3, 4, 5], SP = {}; { const r = rnd(5); KS.forEach(k => { SP[k] = []; D.forEach((d, i) => { if (d.v[k] != null && (k === 1 || i % 4 === 1 || i === 9 || (k === 5 && d.v[5] > 2.3))) SP[k].push([i, Math.sinh(d.v[k]), (r() - .5) * 26]) }) }) }
const STX = ['', '383 N', '0.061 mm', '0.018 mm', '0.118 mm', '80.5 MPa'];
SC.scale = p => { head('크기 맞추기', 0, [4]);
  const tau = p.E(2.05, 2.95), U = u => 420 + u * 72, Y = k => 128 + (k - 1) * 84, cu = p.P(4, 1), ux = u => 260 + u * 92, vy = v => 536 - v * 140;
  fade(1 - cu, () => { line(130, 548, 1080, 548, { col: '#7a8594' }); for (let u = -4; u <= 9; u++) { line(U(u), 542, U(u), 554, { col: '#7a8594' }); if (u % 2 === 0) txt(f2(u, 0), U(u), 576, { an: 'c', s: 22, f: 'num', col: GY }) }
    line(U(0), 100, U(0), 548, { col: '#39424e', w: 1.5, dash: [5, 5] }); txt(tau < .5 ? 'y  (N, m, Pa 단위의 값 그대로)' : 'y ÷ s', 605, 606, { an: 'c', s: 23, col: GY });
    KS.forEach(k => { txt(KO[k], 112, Y(k) + 18, { an: 'r', s: 25, col: CH[k], w: 500 }); txt(STX[k], 1106, Y(k) + 18, { s: 27, f: 'num', col: CH[k], al: p.P(1.05 + k * .1) }) }); txt('크기 s', 1106, 92, { s: 23, col: GY, al: p.P(1) }) });
  KS.forEach(k => { const kf = k === 5 ? 1 : 1 - cu; if (kf <= .004) return; const m = Math.pow(S[k], 1 - tau); let off = 0;
    for (const [i, r, j] of SP[k]) { let x = U(r * m), y = Y(k) + 18 + j, a = .75; if (x > 1085) { off++; if (x > 1090) continue }
      if (k === 5 && cu > 0) { const up = ease(clamp((p.t - p.T(4.32) - r * .12) / 1.2)), le = ease(clamp((p.t - p.T(4.62) - r * .1) / 1.2)); x = mix(x, ux(r), cu); y = mix(y, 536, cu); y = mix(y, vy(Math.asinh(r)), up); x = mix(x, ux(0) - 4 + j * .35 - 14, le) }
      dot(x, y, 2.6, { col: CH[k], al: a * kf }) }
    if (tau < .99 && (k === 1 || k === 5)) fade((1 - cu) * clamp((m * 3 - 9) / 6), () => { const s = k === 1 ? '최대 383' : '최대 664,000,000'; arrow(900, Y(k) + 18, 1070, Y(k) + 18, { col: CH[k], w: 3 }); txt(s, 886, Y(k) + 18, { an: 'r', s: 26, col: CH[k] }) }) });
  fade(p.P(1) * (1 - p.P(1.98, .5)), () => { rect(560, 170, 470, 150, { f: '#0b0d11', col: '#39424e' }); tex('s_k=\\sqrt{\\tfrac{1}{|\\mathcal P_k|}\\textstyle\\sum_{i\\in\\mathcal P_k} y_{ik}^2}', 795, 226, { an: 'c', s: 34 }); txt('P: 채널 k에 값이 있는 node들', 795, 292, { an: 'c', s: 22, col: GY }) });
  fade(p.I(3.3, 4), () => { ring([U(8.25), Y(5) + 18], RE, 17); txt('8.3', U(8.25), Y(5) - 24, { an: 'c', s: 28, f: 'num', col: RE }) });
  fade(cu, () => { arrow(ux(-1), 536, 1130, 536, { col: '#7a8594' }); arrow(ux(0), 560, ux(0), 108, { col: '#7a8594' }); txt('y ÷ s', 1150, 536, { s: 25, col: GY }); txt('v', ux(0), 90, { an: 'c', s: 30, f: 'num', col: GY });
    for (let u = 2; u <= 8; u += 2) { line(ux(u), 530, ux(u), 542, { col: '#7a8594' }); txt(u, ux(u), 562, { an: 'c', s: 22, f: 'num', col: GY }) } for (let v = 1; v <= 3; v++) { line(ux(0) - 6, vy(v), ux(0) + 6, vy(v), { col: '#7a8594' }) }
    const n = Math.round(120 * p.P(4.1, 1.6)), Q = []; for (let i = 0; i <= n; i++) { const u = -1 + 10 * i / 120; if (vy(Math.asinh(u)) < 600) Q.push([ux(u), vy(Math.asinh(u))]) } poly(Q, { col: WH, w: 3 });
    line(ux(0), vy(0), ux(2.9), vy(2.9), { col: '#5d6672', dash: [6, 6], al: p.P(4.3) }); txt('누르지 않으면', ux(2.9) + 12, vy(2.9) + 4, { s: 22, col: GY, al: p.P(4.3) });
    fade(p.P('why_log') * (1 - p.P(5, .5)), () => { const L = []; for (let i = 0; i <= 90 * p.P('why_log+.05', 1.2); i++) { const u = .66 + 8.3 * i / 90; L.push([ux(u), vy(Math.log(u))]) } poly(L, { col: OR, w: 3 }); rect(172, 108, ux(0) - 172, 428, { f: RE, r: 0, al: .16 * p.P('why_log+.3') }); txt('log(y ÷ s)', 1100, vy(Math.log(8.4)) + 40, { an: 'r', s: 25, col: OR, f: 'num' }); txt('0과 음수에는 값이 없다', ux(0) - 14, 612, { an: 'r', s: 25, col: OR, w: 500, al: p.P('why_log+.35') }) });
    tex('v=\\operatorname{asinh}\\!\\left(\\frac{y}{s}\\right)', 900, 330, { s: 40, an: 'c', al: p.P(4.15) * (1 - p.P(5, .5)) }); tex('\\operatorname{asinh}(x)=\\ln\\!\\big(x+\\sqrt{x^2+1}\\,\\big)', 900, 408, { s: 24, an: 'c', col: GY, al: p.P(4.4) * (1 - p.P(5, .5)) }) });
  fade(p.P(5), () => { const r = X.y[5] / S[5], v = X.v[5], a = p.E(5.45, 5.7), b = p.E(5.75, .5 + 5.45); line(ux(r), 536, ux(r), mix(536, vy(v), a), { col: YE, w: 4 }); if (a > .99) line(ux(r), vy(v), mix(ux(r), ux(0), b), vy(v), { col: YE, w: 4 }); dot(ux(r), mix(536, vy(v), a), 8, { col: YE });
    fade(p.P(5.4), () => txt('2.63', ux(r) + 14, 512, { s: 28, f: 'num', col: YE })); fade(p.P(5.8), () => { rect(ux(0) - 104, vy(v) - 20, 72, 40, { f: BG }); txt('1.69', ux(0) - 34, vy(v), { an: 'r', s: 32, f: 'num', col: YE }) });
    tex('\\frac{212\\ \\mathrm{MPa}}{80.5\\ \\mathrm{MPa}}=2.63', 850, 330, { an: 'c', s: 36, al: p.P(5.25) }); tex('\\operatorname{asinh}(2.63)=1.69', 850, 420, { an: 'c', s: 36, al: p.P(5.7) }) }) };

/* waves */
SC.wave = p => { head('값을 벡터로', 1, [1]); const wob = p.E(4.05, 4.22) - p.E(4.42, 4.52) + p.E(4.62, 4.74) - p.E(4.9, 4.99), v = X.v[5] + .056 * wob, x0 = 80, x1 = 690, vx = u => mix(x0, x1, (u + 3) / 6), Y = j => 146 + j * 58, up = p.P(2, 1.1), ga = p.P(6, 1.2);
  const f = phiv(v), nx = mix(640, vx(v), up), ny = mix(290, 100, up); fade(1 - ga, () => { if (p.t < p.T(1) || up > 0 || true) txt(v.toFixed(up > .5 ? 2 : 3), nx, ny, { an: 'c', s: mix(96, 32, up), f: 'num', col: YE, al: up > 0 ? 1 : p.P(0, .8) * (1 - p.P(1, .5)) + (up > 0 ? 1 : 0) }) });
  fade(p.I(1, 2), () => { const n = u => mix(150, 1130, (u + 3) / 6); line(120, 320, 1160, 320, { col: '#7a8594', w: 3 }); for (let u = -3; u <= 3; u++) { line(n(u), 312, n(u), 328, { w: 3, col: '#7a8594' }); txt(f2(u, 0), n(u), 354, { an: 'c', s: 25, f: 'num', col: GY }) } dot(n(1.69), 320, 8, { col: YE }); dot(n(1.75), 320, 8, { col: RE }); txt('1.69', n(1.69) - 14, 272, { an: 'r', s: 36, f: 'num', col: YE }); txt('1.75', n(1.75) + 14, 272, { s: 36, f: 'num', col: RE }); txt('입력으로는 거의 같은 숫자', 640, 440, { an: 'c', s: 30, al: p.P(1.5) }) });
  fade(up * (1 - .65 * ga), () => { for (let j = 0; j < 8; j++) { const c = X.c[ORD[j]], a = p.P(2.15 + j * .06, .7); if (a <= 0) continue; const Q = [], R = [], n = 900 * a; for (let i = 0; i <= n; i++) { const u = -3 + 6 * i / 900; Q.push([vx(u), Y(j) - 21 * Math.sin(2 * Math.PI * c * u)]); R.push([vx(u), Y(j) - 21 * Math.cos(2 * Math.PI * c * u)]) }
      line(x0, Y(j), x1, Y(j), { col: '#2a313b', w: 1 }); txt(c < 1 ? c.toFixed(3) : c.toFixed(2), x0 - 8, Y(j), { an: 'r', s: 17, f: 'num', col: GY, al: a }); poly(R, { col: TE, w: 1.4, al: .4 * p.P(3) }); poly(Q, { col: BL, w: 2 }) }
    for (let u = -3; u <= 3; u++) { line(vx(u), 589, vx(u), 596, { col: '#5d6672', w: 1.5 }); txt(f2(u, 0), vx(u), 611, { an: 'c', s: 17, f: 'num', col: GY }) } txt('v', x1 + 20, 611, { an: 'c', s: 20, f: 'num', col: GY }); txt('왼쪽 숫자: 주파수 = v가 1 늘 때 도는 바퀴 수 (학습된 값)', 736, 611, { s: 17, col: GY, al: p.P(2.6) });
    line(vx(v), 122, vx(v), 586, { col: YE, w: 2.5 }); txt('느린 파동', 706, Y(0) - 40, { s: 21, col: GY, al: 0 });
    for (let j = 0; j < 8; j++) { const a = p.P(3.05 + j * .08, .5); dot(vx(v), Y(j) - 21 * f[1 + j], 6, { col: BL, al: a }); dot(vx(v), Y(j) - 21 * f[9 + j], 5, { col: TE, al: a }) } });
  /* the read-out numbers, then the column of 19 */
  const cy = i => 98 + i * 27, cx = 1090, lab = ['v'], X0 = [820, 950]; fade(p.P(3) * (1 - ga), () => { txt('sin', X0[0] - 6, 108, { an: 'r', s: 26, f: 'num', col: BL }); txt('cos', X0[1] - 6, 108, { an: 'r', s: 26, f: 'num', col: TE }) });
  const ref = phiv(X.v[5]); for (let i = 1; i < 17; i++) { const j = (i - 1) % 8, c = i < 9 ? 0 : 1, a = p.P(3.1 + j * .08, .5), d = Math.min(1, Math.abs(f[i] - ref[i]) * 1.6); if (d > .03) rect(X0[c] - 88, Y(j) - 19, 92, 38, { f: RE, al: .42 * d * (1 - ga), r: 6 }); txt(f2(f[i]), mix(X0[c], cx + 34, ga), mix(Y(j), cy(i), ga), { an: 'r', s: mix(27, 23, ga), f: 'num', col: c ? TE : BL, al: a }) }
  fade(p.I(4.2, 6), () => { txt('거의\n그대로', 1000, Y(1), { s: 26, col: GY }); txt('크게\n바뀜', 1000, Y(6), { s: 26, col: RE }) });
  fade(p.I(5.05, 6), () => { txt('대략 어디인가', 1100, Y(1), { s: 26, col: WH }); txt('작은 차이', 1100, Y(6), { s: 26, col: WH, al: p.P(5.5) }) });
  fade(ga, () => { txt(f2(X.v[5]), mix(vx(v), cx + 34, ga), mix(100, cy(0), ga), { an: 'r', s: mix(32, 23, ga), f: 'num', col: YE });
    const n = p.P(6.5); txt(f2(X.feat[5][17]), cx + 34, cy(17), { an: 'r', s: 23, f: 'num', col: OR, al: n }); txt(f2(X.feat[5][18]), cx + 34, cy(18), { an: 'r', s: 23, f: 'num', al: p.P(6.72) }); const e = mix(17, 19, n); brk(cx - 48, 82, 84 + e * 27, -1); brk(cx + 48, 82, 84 + e * 27, 1);
    const t = (s, a, b, c, al = 1) => { line(cx - 70, cy(a) - 9, cx - 70, cy(b) + 9, { col: c, w: 4, al }); txt(s, cx - 84, (cy(a) + cy(b)) / 2, { an: 'r', s: 24, col: c, al }) }; t('값', 0, 0, YE); t('sin 8개', 1, 8, BL); t('cos 8개', 9, 16, TE); fade(n, () => t('채널의 크기', 17, 17, OR)); fade(p.P(6.72), () => t('모두 0이면 1', 18, 18, GY)) }) };

/* MLP and the value curve */
const mean3 = c => [0, 1, 2].map(j => c.reduce((s, q) => s + q[j], 0) / c.length), CM = mean3(X.curve), CV = X.curve.map(q => q.map((x, j) => x - CM[j])), ZC = X.zc.map((x, j) => x - CM[j]);
const cAt = v => { const t = clamp((v + 3) / 6) * 240, i = Math.min(239, t | 0); return CV[i].map((x, j) => mix(x, CV[i + 1][j], t - i)) };
SC.mlp = p => { head('값을 벡터로', 1, [1]);
  const s1 = p.P(1, 1.2), hl = p.t < p.T(.42) ? null : -.5 + 8.2 * p.L(.42, .98), y0 = 128;
  fade(1 - p.P(2, .7), () => {
    fade(1 - s1, () => { mat(56, y0, W1, { nr: 8, nc: 8, cw: 66, ch: 44, s: 23, hl: hl ?? undefined }); const H = col(790, y0, FE, { n: 8, ch: 44, s: 24, c: i => i === 0 ? YE : i < 9 ? BL : i < 17 ? TE : GY }); if (hl != null && hl < 7.7) rect(750, y0, 80, 352, { f: YE, al: .13 }); txt('=', 868, y0 + 176, { an: 'c', s: 40 }); txt('학습된 행렬 (128 × 19)', 376, 590, { an: 'c', s: 25, col: GY }); txt('값의 숫자 19개', 790, 590, { an: 'c', s: 25, col: GY }); tex('u=W_1f+b_1', 1130, 300, { an: 'c', s: 34, al: p.P(.6) }) });
    const ux = mix(960, 100, s1); col(ux, y0, X.u, { n: 8, ch: 44, s: 24, rev: s1 > 0 ? 1 : hl == null ? 0 : clamp((hl + .6) / 10.2) * 1.02 });
    fade(p.P(1.12), () => { arrow(154, y0 + 176, 222, y0 + 176); txt('GELU', 188, y0 + 146, { an: 'c', s: 23, f: 'num', col: OR }); col(282, y0, X.g, { n: 8, ch: 44, s: 24, rev: p.E(1.15, 1.35) }) });
    fade(p.P(1.38), () => { mat(366, y0, X.W2, { nr: 8, nc: 6, cw: 66, ch: 44, s: 23, hl: p.t < p.T(1.45) ? undefined : -.5 + 9 * p.L(1.45, 1.8) }); txt('128 × 128', 620, 590, { an: 'c', s: 25, col: GY }); txt('=', 922, y0 + 176, { an: 'c', s: 40 }); col(990, y0, Z(5), { n: 8, ch: 44, s: 24, rev: p.L(1.45, 1.82) * 1.02 }) });
    fade(p.P(1.8), () => { arrow(1044, y0 + 176, 1104, y0 + 176); strip(1128, y0 - 4, 42, 430, Z(5), { col: YE, bw: 3 }); txt('값 토큰', 1149, 590, { an: 'c', s: 28, col: YE, w: 500 }) }) });
  /* 3D */
  const d3 = p.P(2, .9) * (1 - p.P(5, .7)); fade(d3, () => { const V = view(540, 350, 17.5, -60 + (p.t - p.T(2)) * 3.2, 22); axes3(V, 18, { al: .9 }); const sw = p.E(3.02, 3.97), v = p.t < p.T(3) ? X.v[5] : p.t < p.T(4) ? mix(-3, 3, sw) : mix(3, X.v[5], p.E(4, 4.3));
    const c = p.t < p.T(3) ? ZC : cAt(v), o = V(0, 0, 0), q = V(...c); if (p.t >= p.T(3)) { const n = p.t < p.T(4) ? Math.max(1, Math.round((v + 3) / 6 * 240)) : 240; for (let i = 1; i <= n; i++) { const a = V(...CV[i - 1]), b = V(...CV[i]); line(a[0], a[1], b[0], b[1], { col: SEQ(i / 240), w: 4.5 }) } }
    arrow(o[0], o[1], q[0], q[1], { col: YE, w: 3.5, h: 14 }); dot(q[0], q[1], 8, { col: YE });
    fade(p.P(4.1), () => [-3, -2, -1, 0, 1, 2, 3].forEach(u => { const k = V(...cAt(u)); dot(k[0], k[1], 6, { col: SEQ((u + 3) / 6), ring: '#fff', w: 1.5 }); const o = { '0': [-16, 4], '-1': [4, 30], '-2': [16, -20], '2': [18, -14], '3': [18, -12] }[u] || [-14, -16]; txt(f2(u, 0), k[0] + o[0], k[1] + o[1], { an: o[0] < 0 ? 'r' : 'l', s: 26, f: 'num' }) }));
    txt('v = ' + f2(v), 1090, 118, { an: 'c', s: 40, f: 'num', col: YE }); const zi = X.sweep[Math.round(clamp((v + 3) / 6) * 60)]; strip(1068, 156, 44, 370, p.t < p.T(3) ? Z(5) : zi, { col: YE, bw: 3, m: rmsOf(Z(5)) * 2 }); txt('값 토큰', 1090, 556, { an: 'c', s: 25, col: GY }); txt('PCA로 고른 세 축 · 전체 변화의 98 %를 담는다', 48, 596, { s: 22, col: GY }) });
  fade(p.P(5, .9), () => { box(520, 250, 200, 160, '같은 MLP', { col: YE, w: 3, s: 32 }); for (let k = 0; k < 6; k++) { const y = 92 + k * 80, a = p.P(5.08 + k * .05, .8), b = p.P(5.3 + k * .06, .9); fade(a, () => { txt(KO[k], 70, y + 30, { s: 26, col: CH[k], w: 500 }); txt('v = ' + f2(X.v[k]), 330, y + 30, { an: 'r', s: 30, f: 'num' }); arrow(350, y + 30, 510, 290 + k * 16, { col: CH[k], p: a }) }); if (b > 0) { arrow(730, 290 + k * 16, 850, y + 30, { col: CH[k], p: b }); strip(870, y + 6, 340, 48, Z(k), { dir: 'h', col: CH[k], al: b }) } } }) };
