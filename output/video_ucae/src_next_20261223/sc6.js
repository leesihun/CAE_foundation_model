// added on 2026-12-23: the decoder for positions that were not encoded (interpolating decoder, paper Sec. 2.6).
// One node of the bracket that was NOT encoded (node 3441) is followed: neighbours, weights, five candidates, shares, result.
// All numbers come from data6.js (export6.py: the trained model and head, the same half of the nodes as in the figure of the paper).
const IPQ = IP.q, SKM = IP.sk / 1e6, MPA = v => Math.round(v * SKM), KEPT = i => IP.kept.charCodeAt(i) === 49, PQ = D[IP.node].p;
const ELUT = lut(['#151b23', '#4a2a30', '#b8463f', '#ff9d5c', '#ffe9a8']);
const VM99 = (() => { const s = [...IP.tr].sort((a, b) => a - b); return s[Math.floor(.995 * s.length)] })();
const ICC = ['#58C4DD', '#9bb7c4', '#5CD0B3', '#a9cfc4', '#A6ADB8'];
const badgeN = (n, x, y, c, al) => { dot(x, y, 12, { col: c, al }); txt(n, x, y + 1, { an: 'c', s: 16, f: 'num', col: BG, w: 700, al }) };
const vcol = v => SEQ(Math.pow(clamp(v / 8), .8));

SC.interp = p => { head('보간 디코더', null, [6, 7]);
  const th = (s, al = 1) => txt(s, 640, 104, { an: 'c', s: 29, f: 'serif', col: YE, w: 600, al });
  const NAMES = ['1차식 · 이웃 16개', '1차식 · 값을 눌러서', '2차식 · 이웃 24개', '2차식 · 값을 눌러서', '디코더에 그대로 물은 값'];
  const az = -125 + 5 * Math.sin(p.t * .1), z = p.E(1.1, 1.38), V0 = view(390, 372, 300, az, 27), q0 = V0(...PQ);
  const V = viewAt(mix(q0[0], 380, z), mix(q0[1], 372, z), 300 * Math.pow(1500 / 300, z), az, 27, PQ);
  /* 0 - 3: the bracket, half of its nodes encoded; zoom to node 3441 and its 24 neighbours */
  fade(p.I(0, 4), () => { const hf = p.P(.26, .9), R = mix(2.5, 5.4, z), nbA = p.P(2.1, .7), wA = p.P(3.44, .8), Q = V(...PQ);
    g.save(); g.beginPath(); g.rect(30, 128, 730, 488); g.clip();        // the zoomed cloud stays in the left part, clear of the text
    cloud(V, { col: '#3b4552', r: R * .8, size: i => KEPT(i) ? 0 : hf });
    cloud(V, { col: cS, r: R, size: i => KEPT(i) ? 1 : 1 - hf });
    if (nbA > 0) { IPQ.nb.forEach((n, k) => { const a = clamp(nbA * 1.7 - k * .025), q = V(...D[n].p), w = IPQ.w[k]; if (a <= 0) return;
        line(Q[0], Q[1], q[0], q[1], { col: WH, w: mix(1.3, 1 + 24 * w, wA), al: .5 * a }) });
      IPQ.nb.forEach((n, k) => { const a = clamp(nbA * 1.7 - k * .025), q = V(...D[n].p), w = IPQ.w[k]; if (a <= 0) return;
        dot(q[0], q[1], mix(9, 6 + 24 * Math.sqrt(w), wA), { col: vcol(IPQ.g[k]), ring: '#0b0d11', w: 2.5, al: a }) });
      [0, 2, 3].forEach(k => { const q = V(...D[IPQ.nb[k]].p); txt(MPA(IPQ.g[k]), q[0] + 15, q[1] - 16, { s: 19, f: 'num', al: nbA * (1 - wA) }) }) }
    ring(Q, YE, mix(9, 14, z), p.P(1.02));
    txt('3441', Q[0], Q[1] + mix(22, 30, z), { an: 'c', s: 18, f: 'num', col: YE, al: p.P(1.3) }); g.restore();
    fade(p.P(.3) * (1 - p.P(2.05, .5)), () => { dot(70, 566, 6, { col: SEQ(.55) }); txt('넣은 node 2,501개', 86, 566, { s: 18, col: '#cfd6de' }); dot(70, 596, 5, { col: '#4a5563' }); txt('넣지 않은 node 2,501개', 86, 596, { s: 18, col: GY }) }) });
  fade(p.I(0, 1), () => { const x = 800; th('넣지 않은 자리를 읽는 디코더');
    txt('앞에서 잰 것', x, 172, { s: 19, col: GY }); txt('node의 절반만 넣고 나머지 자리를 물으면', x, 208, { s: 22 }); txt('오차 15 %', x, 256, { s: 38, f: 'serif', col: RE, w: 600 });
    fade(p.P(.3), () => txt('디코더는 넣은 node의 자리에서만\n묻는 연습을 했다', x, 338, { s: 22, col: '#cfd6de' }));
    fade(p.P(.58), () => { arrow(x, 424, x + 40, 424, { col: YE, w: 3, h: 10 }); txt('넣지 않은 자리를 읽는 디코더를 하나 더', x + 54, 424, { s: 22 }) });
    fade(p.P(.84), () => { txt('보간 디코더', x, 496, { s: 36, f: 'serif', col: YE, w: 600 }); txt('interpolating decoder', x, 538, { s: 21, col: GY }) }) });
  fade(p.I(1, 2), () => { const x = 800; th('넣지 않은 node 하나를 따라간다');
    txt('브래킷 · node 5,002개 가운데 2,501개만 넣는다', x, 172, { s: 19, col: GY });
    fade(p.P(1.45), () => { txt('3441번 node', x, 236, { s: 32, f: 'serif', col: YE, w: 600 }); txt('인코더에 넣지 않은 자리 · 묻는 채널은 응력', x, 278, { s: 20, col: '#cfd6de' }) });
    fade(p.P(1.7), () => { txt('정답', x, 360, { s: 22, col: GY }); txt(MPA(IPQ.true) + ' MPa', x + 410, 360, { an: 'r', s: 34, f: 'num', col: GN }) });
    fade(p.P(1.84), () => { txt('지금 디코더에 그대로 물으면', x, 424, { s: 22, col: GY }); txt(MPA(IPQ.direct) + ' MPa', x + 410, 424, { an: 'r', s: 34, f: 'num', col: RE }); txt(Math.round(100 * (1 - IPQ.direct / IPQ.true)) + ' % 낮다', x + 410, 468, { an: 'r', s: 20, col: RE }) }) });
  fade(p.I(2, 3), () => { const x = 800; th('값을 먼저 되찾고, 그 사이를 잇는다');
    txt('넣은 node의 자리에서는 디코더가 정확하다', x, 170, { s: 22, al: p.P(2.2) });
    fade(p.P(2.26), () => { txt('가까운 이웃', x, 218, { s: 18, col: GY }); txt('되찾은 값', x + 300, 218, { an: 'r', s: 18, col: GY }); txt('정답 (MPa)', x + 420, 218, { an: 'r', s: 18, col: GY });
      [0, 1, 2, 3].forEach(k => { const y = 256 + k * 38; dot(x + 8, y, 7, { col: vcol(IPQ.g[k]) }); txt(f2(IPQ.mm[k], 1) + ' mm', x + 28, y, { s: 20, f: 'num', col: '#cfd6de' }); txt(MPA(IPQ.g[k]), x + 300, y, { an: 'r', s: 24, f: 'num' }); txt(MPA(IPQ.gt[k]), x + 420, y, { an: 'r', s: 24, f: 'num', col: GN }) });
      txt('넣은 node 2,501개 전체에서 응력의 오차 ' + f2(IP.l1.node, 1) + ' %', x, 420, { s: 18, col: GY }) });
    fade(p.P(2.6), () => { txt('1. 가까운 node들의 값을 되찾는다', x, 486, { s: 23, col: YE }); txt('2. 그 값들 사이를 이어서 읽는다', x, 526, { s: 23, col: YE, al: p.P(2.8) }) }) });
  fade(p.I(3, 4), () => { const x = 800, y0 = 470, bw = 13, gp = 5; th('가까운 이웃일수록 큰 가중치');
    txt('이웃 24개 · 묻는 채널의 값이 있는, 넣은 node만', x, 164, { s: 20, col: '#cfd6de', al: p.P(3.05) });
    fade(p.P(3.44), () => { tex('\\omega_i\\ \\propto\\ \\frac{e^{-4|\\xi_i|^2}}{|\\xi_i|^2+\\varepsilon}', x, 226, { s: 25 }); tex('\\xi_i', x + 250, 214, { s: 22, col: GY }); txt(': 이웃까지의 거리를', x + 276, 214, { s: 16, col: GY }); txt('가장 먼 이웃의 거리로 나눈 것', x + 250, 240, { s: 16, col: GY });
      IPQ.w.forEach((w, k) => { const h = 150 * w / IPQ.w[0] * p.E(3.46, 3.62); rect(x + k * (bw + gp), y0 - h, bw, Math.max(1.5, h), { f: k === 0 ? YE : BL, r: 2 }); if (k < 6) txt(Math.round(100 * w) + (k === 0 ? ' %' : ''), x + k * (bw + gp) + bw / 2 + (k === 0 ? 10 : 0), y0 - h - 14, { an: 'c', s: 16, f: 'num', col: k === 0 ? YE : '#cfd6de' }) });
      line(x - 4, y0 + 1, x + 24 * (bw + gp), y0 + 1, { col: '#5d6672', w: 1.5 }); txt('가까운 이웃 · ' + f2(IPQ.mm[0], 1) + ' mm', x, y0 + 24, { s: 16, col: GY }); txt('먼 이웃 · ' + f2(IPQ.mm[23], 1) + ' mm', x + 24 * (bw + gp), y0 + 24, { an: 'r', s: 16, col: GY }) });
    fade(p.P(3.76), () => { txt('가장 가까운 이웃 하나가 ' + Math.round(100 * IPQ.w[0]) + ' %', x, 540, { s: 23, col: YE }); txt('묻는 자리가 이웃 위에 오면 그 이웃의 값 그대로가 된다', x, 576, { s: 17, col: GY }) }) });
  /* 4 - 5: five candidates */
  fade(p.I(4, 6), () => { th('이웃의 값에 다항식을 맞춘다 · 후보 다섯 개'); const NL = v => 90 + (v * SKM - 240) * 3.1, y = 262, C = IPQ.cand, T0 = [4.42, 4.6, 4.47, 4.66, 4.82];
    line(90, y, 690, y, { col: '#5d6672', w: 2 }); [250, 300, 350, 400].forEach(v => { const X = 90 + (v - 240) * 3.1; line(X, y - 6, X, y + 6, { col: '#5d6672', w: 2 }); txt(v, X, y + 26, { an: 'c', s: 17, f: 'num', col: GY }) }); txt('MPa', 704, y + 26, { s: 16, col: GY });
    { const X = NL(IPQ.true); line(X, y - 78, X, y + 8, { col: GN, w: 3 }); txt('정답 ' + MPA(IPQ.true), X, y - 96, { an: 'c', s: 20, col: GN }) }
    C.forEach((v, m) => fade(p.P(T0[m], .5), () => { const X = NL(v), up = [36, 66, 36, 66, 36][m]; line(X, y - up + 12, X, y, { col: ICC[m], w: 2.5 }); badgeN(m + 1, X, y - up, ICC[m]) }));
    C.forEach((v, m) => fade(p.P(T0[m], .5), () => { const yy = 172 + m * 52, x = 770; badgeN(m + 1, x + 14, yy, ICC[m]); txt(NAMES[m], x + 40, yy, { s: 21 }); txt(MPA(v) + ' MPa', x + 450, yy, { an: 'r', s: 23, f: 'num' }) }));
    fade(p.P(4.2), () => { tex('p=c_1^{\\star},\\qquad \\mathbf{c}^{\\star}=\\arg\\min_{\\mathbf{c}}\\ \\sum_i\\omega_i\\bigl(g_i-\\mathbf{c}^{\\top}\\mathbf{m}(\\xi_i)\\bigr)^2', 90, 372, { s: 22 });
      tex('g_i', 90, 430, { s: 21, col: GY }); txt('이웃 i에서 되찾은 값', 126, 430, { s: 17, col: GY }); tex('\\omega_i', 330, 430, { s: 21, col: GY }); txt('가중치', 366, 430, { s: 17, col: GY });
      tex('\\mathbf{m}', 90, 464, { s: 21, col: GY }); txt('1, x, y, z · 2차식은 x², xy 같은 항까지', 126, 464, { s: 17, col: GY }); txt('묻는 자리에서 읽은 값 p가 후보 하나', 90, 500, { s: 17, col: GY }) });
    fade(p.P(5.12), () => txt('2차식: 매끄러운 곳에서 정확 · 급하게 바뀌는 곳에서는 넘친다', 770, 466, { s: 18, col: '#cfd6de' }));
    fade(p.P(5.48), () => { txt('1차식: 덜 넘친다', 770, 502, { s: 18, col: '#cfd6de' }); txt('눌러서 맞춤: 유난히 큰 이웃에 덜 끌려간다', 770, 538, { s: 18, col: '#cfd6de', al: p.P(5.62) }) });
    txt('자리마다 믿을 후보가 다르다', 770, 584, { s: 23, col: YE, al: p.P(5.86) }) });
  /* 6: the small attention network */
  fade(p.I(6, 7), () => { th('후보의 비중은 작은 attention network가 정한다'); const x0 = 90, y0 = 176;
    fade(p.P(6.2), () => { txt('이웃 token 24개', x0, y0 - 22, { s: 18, col: GY }); for (let k = 0; k < 5; k++) rect(x0, y0 + k * 34, 170, 24, { f: vcol(IPQ.g[k]), r: 4, al: .85 }); [0, 1, 2].forEach(i => dot(x0 + 85, y0 + 5 * 34 + 6 + i * 9, 2.5, { col: GY }));
      rect(x0, y0 + 222, 170, 28, { f: '#3a3413', col: YE, w: 2.5, r: 4 }); txt('query token', x0 + 85, y0 + 236, { an: 'c', s: 17, col: YE }) });
    fade(p.P(6.24), () => { arrow(x0 + 186, y0 + 120, 392, y0 + 120, { col: GY, w: 2, h: 9 }); rect(400, y0 + 30, 300, 180, { f: '#161b23', col: WH, w: 2.5, r: 8 }); txt('attention block × 2', 550, y0 + 92, { an: 'c', s: 24 }); txt('폭 96 · head 4개', 550, y0 + 130, { an: 'c', s: 18, col: GY }); txt('파라미터 약 22만 개', 550, y0 + 158, { an: 'c', s: 18, col: GY }) });
    fade(p.P(6.8), () => { arrow(708, y0 + 90, 790, y0 + 60, { col: GY, w: 2, h: 9 }); tex('\\pi_1,\\dots,\\pi_5', 804, y0 + 56, { s: 26, col: YE }); txt('후보 다섯 개의 비중 · softmax · 합이 1', 804, y0 + 92, { s: 17, col: GY });
      arrow(708, y0 + 150, 790, y0 + 180, { col: GY, w: 2, h: 9 }); tex('\\beta,\\ \\alpha_1,\\dots,\\alpha_{24}', 804, y0 + 178, { s: 26 }); txt('작은 보정값', 804, y0 + 214, { s: 17, col: GY }) });
    fade(p.P(6.46), () => { txt('이웃 token에 넣는 것', 90, 474, { s: 18, col: GY }); txt('묻는 자리에서 본 방향과 거리 · 가중치 · 되찾은 값 · 잔차', 300, 474, { s: 20 });
      txt('잔차 = 이웃의 값 − 다항식이 그 이웃에서 주는 값 (얼마나 빗나갔는가)', 300, 506, { s: 17, col: GY }) });
    fade(p.P(6.6), () => { txt('query token에 넣는 것', 90, 542, { s: 18, col: GY }); txt('후보들 사이의 차이 · 잔차의 크기', 300, 542, { s: 20 }) });
    txt('이름 · 상태 · tag는 넣지 않는다 → 모든 채널과 데이터셋에 네트워크 하나', 640, 592, { an: 'c', s: 19, col: YE, al: p.P(6.88) }) });
  /* 7: shares, correction, result of the followed node */
  fade(p.I(7, 8), () => { th('비중대로 섞고 보정값을 더한다'); const C = IPQ.cand, PI = IPQ.pi, x = 80, g1 = p.E(7.04, 7.2);
    C.forEach((v, m) => fade(p.P(7.01 + m * .01, .5), () => { const y = 164 + m * 44, bw = 250 * PI[m] * g1; badgeN(m + 1, x + 14, y, ICC[m]); txt(NAMES[m], x + 40, y, { s: 19 }); txt(MPA(v), x + 330, y, { an: 'r', s: 22, f: 'num' }); rect(x + 348, y - 11, Math.max(2, bw), 22, { f: m === 2 ? YE : '#5d6672', r: 3 }); txt(Math.round(100 * PI[m]) + ' %', x + 358 + bw, y, { s: 20, f: 'num', col: m === 2 ? YE : GY }) }));
    txt('MPa', x + 330, 136, { an: 'r', s: 15, col: GY }); txt('비중', x + 348, 136, { s: 15, col: GY });
    fade(p.P(7.3), () => { const X = 830; txt('비중대로 섞은 값', X, 176, { s: 21, col: GY }); txt(MPA(IPQ.mix) + ' MPa', X + 380, 176, { an: 'r', s: 26, f: 'num' }); txt('보정값', X, 220, { s: 21, col: GY }); txt(f2((IPQ.y - IPQ.mix) * SKM, 0) + ' MPa', X + 380, 220, { an: 'r', s: 26, f: 'num' });
      line(X, 248, X + 380, 248, { col: '#5d6672', w: 1.5 }); txt('보간 디코더', X, 286, { s: 23, col: YE }); txt(MPA(IPQ.y) + ' MPa', X + 380, 286, { an: 'r', s: 34, f: 'num', col: YE }) });
    fade(p.P(7.52), () => { const y = 452, NL = v => 110 + (v - 240) * 5.6, M = [[MPA(IPQ.direct), '그대로 물은 값', RE], [MPA(IPQ.y), '보간 디코더', YE], [MPA(IPQ.true), '정답', GN]];
      line(110, y, 1174, y, { col: '#5d6672', w: 2 }); [250, 300, 350, 400].forEach(v => { line(NL(v), y - 5, NL(v), y + 5, { col: '#5d6672', w: 2 }); txt(v, NL(v), y + 24, { an: 'c', s: 16, f: 'num', col: GY }) });
      M.forEach(([v, s, c]) => { dot(NL(v), y, 9, { col: c }); txt(s + ' ' + v, NL(v), y - 30, { an: 'c', s: 20, col: c }) });
      fade(p.P(7.8), () => { const e0 = Math.round(100 * (1 - IPQ.direct / IPQ.true)), e1 = Math.round(100 * (1 - IPQ.y / IPQ.true)); txt('정답보다 ' + e0 + ' % 낮던 값이 ' + e1 + ' % 낮은 값으로', 640, y + 66, { an: 'c', s: 22 }) }) });
    fade(p.P(7.34), () => tex('\\frac{\\hat y}{s}=\\sum_{m=1}^{5}\\pi_m\\,p_m+\\tau\\,(1-\\lambda)\\Bigl(\\sum_i\\alpha_i\\,\\eta_i+\\beta\\Bigr)', 640, 578, { an: 'c', s: 21, col: GY })) }); };

// second half: every node that was not encoded, the two rules, training, the seven datasets, limits. Cue numbers 8..12 of the first draft are kept:
// the scene's own cues 0..4 are shifted by 8 below.
SC.interp2 = p0 => { head('보간 디코더의 결과', null, [6, 7]);
  const p = { t: p0.t, P: (c, d) => p0.P(c - 8, d), I: (a, b, d) => p0.I(a - 8, b == null ? b : b - 8, d), E: (a, b) => p0.E(a - 8, b - 8) };
  const th = (s, al = 1) => txt(s, 640, 104, { an: 'c', s: 29, f: 'serif', col: YE, w: 600, al }), az = -125 + 5 * Math.sin(p.t * .1);
  /* 8: every node that was not encoded */
  fade(p.I(8, 9), () => { th('넣지 않은 node 2,501개 전체 · 응력'); const E = (a, i) => Math.abs(a[i] - IP.tr[i]) / (.25 * VM99);
    txt('오차 = 차이의 절댓값의 합 ÷ 값의 절댓값의 합', 640, 140, { an: 'c', s: 18, col: GY, al: p.P(8.24) });
    [[IP.di, 330, '지금 디코더에 그대로 물음', IP.l1.direct, RE, 8.02, 8.52], [IP.nw, 950, '보간 디코더', IP.l1.new, GN, 8.3, 8.66]].forEach(([a, cx, s, e, c, t, tn]) => fade(p.P(t, .7), () => { const Vv = view(cx, 372, 232, az, 27);
      cloud(Vv, { col: i => KEPT(i) ? '#161b23' : ELUT(E(a, i)), r: 3.2, size: i => KEPT(i) ? .55 : 1 }); txt(s, cx, 178, { an: 'c', s: 21 }); txt(f2(e, e < 10 ? 1 : 0) + ' %', cx, 566, { an: 'c', s: 40, f: 'num', col: c, al: p.P(tn) }) }));
    fade(p.P(8.3), () => { for (let i = 0; i < 40; i++) rect(630, 440 - i * 4, 14, 4.5, { f: ELUT(i / 39), r: 0 }); txt('오차 큼', 637, 268, { an: 'c', s: 15, col: GY }); txt('0', 637, 458, { an: 'c', s: 15, f: 'num', col: GY }) });
    txt('네트워크 없이 2차식 하나만 써도 ' + f2(IP.l1.deg2, 1) + ' % · 가장 가까운 이웃의 값을 그대로 쓰면 ' + Math.round(IP.l1.near) + ' %', 640, 610, { an: 'c', s: 18, col: '#cfd6de', al: p.P(8.8) }) });
  /* 9: two rules without training */
  fade(p.I(9, 10), () => { th('학습 없이 쓰는 규칙 두 가지');
    fade(p.P(9.12), () => { const x = 70, W = 540; rect(x, 140, W, 440, { f: '#10151b', col: '#39424e', w: 2, r: 10 }); txt('1 · 값이 몇 가지뿐인 채널', x + 24, 174, { s: 23, w: 500 }); txt('예: 고정 표시 (0 또는 1) · 설명용 그림', x + 24, 206, { s: 17, col: GY });
      const yl = v => 430 - v * 150, xs = [x + 90, x + 180, x + 360, x + 450], vs = [0, 0, 1, 1], xq = x + 260, sn = p.E(9.52, 9.66), sm = X => { const s = clamp((X - xs[1]) / (xs[2] - xs[1])); return s * s * (3 - 2 * s) };
      [0, 1].forEach(v => { line(x + 60, yl(v), x + W - 40, yl(v), { col: '#39424e', w: 1.5, dash: [5, 5] }); txt(v, x + 44, yl(v), { an: 'r', s: 20, f: 'num', col: GY }) });
      poly(Array.from({ length: 41 }, (_, i) => { const X = xs[0] + (xs[3] - xs[0]) * i / 40; return [X, yl(sm(X))] }), { col: '#5d6672', w: 2 });
      xs.forEach((X, i) => dot(X, yl(vs[i]), 9, { col: BL })); line(xq, yl(0) + 22, xq, yl(1) - 22, { col: '#5d6672', w: 1, dash: [3, 4] }); txt('묻는 자리', xq, yl(0) + 40, { an: 'c', s: 16, col: GY });
      dot(xq, yl(mix(sm(xq), 0, sn)), 10, { col: sn > .5 ? YE : OR }); txt('다항식이 준 값 ' + f2(sm(xq)), xq + 22, yl(sm(xq)) - 2, { s: 18, col: OR, al: 1 - sn }); txt('가장 가까운 값 0으로 옮긴다', xq + 22, yl(0) - 22, { s: 18, col: YE, al: sn });
      txt('값이 8가지 이하인 채널은 그 값들을 크기 s와 함께 저장해 둔다', x + 24, 516, { s: 17, col: '#cfd6de' }); txt('고정 채널의 오차: 데이터셋에 따라 2~24 % → 0~19 %', x + 24, 548, { s: 17, col: GY }) });
    fade(p.P(9.72), () => { const x = 670, W = 540, q = [x + 270, 388]; rect(x, 140, W, 440, { f: '#10151b', col: '#39424e', w: 2, r: 10 }); txt('2 · 물체가 여러 개인 해석', x + 24, 174, { s: 23, w: 500 }); txt('예: 판을 누르는 해석 · 설명용 그림', x + 24, 206, { s: 17, col: GY });
      rect(x + 60, 376, 420, 64, { f: '#14293a', col: BL, w: 2, r: 6 }); txt('판', x + 76, 424, { s: 16, col: BL }); rect(x + 180, 250, 180, 116, { f: '#33220f', col: OR, w: 2, r: 6 }); txt('누르는 물체', x + 270, 270, { an: 'c', s: 16, col: OR });
      [[x + 196, 394], [x + 340, 396], [x + 262, 424], [x + 130, 392], [x + 410, 398]].forEach(n => { line(q[0], q[1], n[0], n[1], { col: WH, w: 1.6, al: .7 }); dot(n[0], n[1], 7, { col: BL }) });
      [[x + 236, 350], [x + 304, 348], [x + 270, 326]].forEach(n => { line(q[0], q[1], n[0], n[1], { col: RE, w: 1.6, al: .6, dash: [4, 4] }); dot(n[0], n[1], 7, { col: OR }); mark(n[0], n[1], 'x', { s: 7, w: 3 }) });
      ring(q, YE, 10); txt('이웃은 묻는 자리와 같은 물체 안에서만 찾는다', x + 24, 484, { s: 17, col: '#cfd6de' }); txt('이 해석에서 변위 x의 오차 8.5 % → 2.6 % · 응력 11.2 % → 6.5 %', x + 24, 516, { s: 17, col: GY }); txt('물체 표시는 이웃을 찾을 때만 쓰고 네트워크에는 넣지 않는다', x + 24, 548, { s: 17, col: GY }) }) });
  /* 10: training of the network only */
  fade(p.I(10, 11), () => { th('학습: 작은 네트워크만'); const y = 220, W = [150, 140, 180, 210, 170], B = [[60, '넣은 node', 'node의 30~90 %', GY], [250, '인코더', '고정', '#8d96a3'], [430, '지금의 디코더', '고정', '#8d96a3'], [650, '이웃의 값 → 후보 5개', '계산 · 학습 없음', GY], [900, '작은 network', '이것만 학습', YE]];
    B.forEach(([x, s, t, c], i) => fade(p.P(10.03 + i * .05, .5), () => { rect(x, y, W[i], 76, { f: '#161b23', col: c, w: i === 4 ? 3 : 2, r: 6, dash: (i === 1 || i === 2) ? [7, 5] : [] }); txt(s, x + W[i] / 2, y + 38, { an: 'c', s: 20 }); txt(t, x + W[i] / 2, y + 100, { an: 'c', s: 17, col: c === YE ? YE : GY }); if (i < 4) arrow(x + W[i] + 6, y + 38, B[i + 1][0] - 6, y + 38, { col: GY, w: 2, h: 9 }) }));
    fade(p.P(10.3), () => { arrow(1076, y + 38, 1124, y + 38, { col: GY, w: 2, h: 9 }); tex('\\hat y', 1160, y + 38, { an: 'c', s: 30 }); txt('넣지 않은 자리의 값', 1160, y + 100, { an: 'c', s: 16, col: GY }) });
    fade(p.P(10.76), () => { tex('\\mathcal{L}=\\frac{|\\hat y-y|}{s}', 640, 426, { an: 'c', s: 30 }); txt('넣지 않은 자리에서 정답 y와의 차이를 크기 s로 나눈 것', 640, 486, { an: 'c', s: 18, col: GY }) });
    txt('한 해석에서 넣지 않은 자리 최대 128곳을 묻는다 · 12,000 step · 일곱 데이터셋에 네트워크 하나', 640, 546, { an: 'c', s: 18, col: '#cfd6de', al: p.P(10.6) });
    txt('규칙 두 가지는 학습에는 쓰지 않고, 읽을 때만 쓴다', 640, 582, { an: 'c', s: 18, col: GY, al: p.P(10.86) }) });
  /* 11: seven datasets */
  fade(p.I(11, 12), () => { th('일곱 데이터셋 · 채널 54개 · node의 절반만 넣고 물음'); const x0 = 430, sc = 52, R = [['지금 디코더에 그대로', 12.46, '#8d96a3', 11.22], ['2차식 하나 · 학습 없음', 6.20, BL, 11.36], ['네트워크', 3.55, BL, 11.5], ['2차식 + 규칙 두 가지', 3.03, TE, 11.66], ['네트워크 + 규칙 두 가지', 2.64, YE, 11.7]];
    R.forEach(([s, v, c, t], i) => fade(p.P(t, .5), () => { const y = 178 + i * 56, w = v * sc * p.E(t, t + .07); txt(s, x0 - 20, y, { an: 'r', s: 21, col: i === 4 ? YE : WH }); rect(x0, y - 13, Math.max(2, w), 26, { f: c, r: 4 }); txt(f2(v + 1e-9, 1) + ' %', x0 + w + 12, y, { s: 23, f: 'num', col: i === 4 ? YE : WH }) }));
    fade(p.P(11.72), () => { const X = x0 + 1.25 * sc; line(X, 152, X, 178 + 4 * 56 + 30, { col: GN, w: 2, dash: [6, 5] }); txt('넣은 node에서의 오차 1.3 %', X + 12, 178 + 4 * 56 + 50, { s: 18, col: GN }) });
    txt('오차 = 차이의 절댓값의 합 ÷ 값의 절댓값의 합 · 데이터셋마다 채널을 평균하고 다시 평균', 640, 524, { an: 'c', s: 17, col: GY, al: p.P(11.1) });
    txt('채널 54개 모두에서, 그대로 물은 것보다 나아졌다', 640, 576, { an: 'c', s: 23, col: YE, al: p.P(11.84) }) });
  /* 12: what it cannot do */
  fade(p.P(12), () => { th('한계'); const x = 170, yv = v => 572 - v * .56, H = IP.hq;
    line(x, yv(0), x, yv(700), { col: '#5d6672', w: 2 }); [0, 200, 400, 600].forEach(v => { line(x - 6, yv(v), x + 6, yv(v), { col: '#5d6672', w: 2 }); txt(v, x - 14, yv(v), { an: 'r', s: 17, f: 'num', col: GY }) }); txt('MPa', x - 14, yv(700), { an: 'r', s: 15, col: GY });
    fade(p.P(12.3), () => { line(x + 10, yv(H.true * SKM), x + 130, yv(H.true * SKM), { col: GN, w: 3 }); txt('정답 ' + MPA(H.true) + ' MPa', x + 144, yv(H.true * SKM), { s: 22, col: GN }); txt('이 브래킷에서 응력이 가장 큰 node (4995번)', x + 144, yv(H.true * SKM) + 30, { s: 16, col: GY }) });
    fade(p.P(12.62), () => { rect(x + 20, yv(H.nbmax * SKM), 100, yv(0) - yv(H.nbmax * SKM), { f: '#1b3442', col: BL, w: 1.5, r: 3 }); txt('이웃 24개에서 되찾은 값', x + 144, yv(H.nbmax * SKM / 2), { s: 19, col: BL }); txt('모두 ' + MPA(H.nbmax) + ' MPa 이하', x + 144, yv(H.nbmax * SKM / 2) + 28, { s: 17, col: GY }) });
    fade(p.P(12.84), () => { line(x + 10, yv(H.y * SKM), x + 130, yv(H.y * SKM), { col: YE, w: 3.5 }); txt('보간 디코더 ' + MPA(H.y) + ' MPa', x + 144, yv(H.y * SKM) - 4, { s: 22, col: YE }) });
    fade(p.P(12.16), () => { txt('넣은 node 사이에 숨은 봉우리', 690, 186, { s: 27, f: 'serif', w: 600 }); txt('이웃의 값에 흔적이 없으면 되찾을 수 없다', 690, 228, { s: 20, col: '#cfd6de' }) });
    fade(p.P(12.9), () => { txt('이 숫자들을 읽을 때', 690, 330, { s: 18, col: GY }); ['학습 한 번, 검증용 해석에서 잰 것이다', '규칙 두 가지는 이 검증용 해석의 오차를 보다가 찾았다', '이웃이 바뀌는 자리에서 값이 조금 끊길 수 있다'].forEach((s, i) => { dot(696, 372 + i * 40, 3.5, { col: GY }); txt(s, 712, 372 + i * 40, { s: 19, col: '#cfd6de' }) }) }) }) };
