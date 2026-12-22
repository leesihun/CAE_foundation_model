// drawing kit: everything is redrawn from the time t on one canvas; formulas are KaTeX elements placed over it
const DPR = window.devicePixelRatio || 1, cv = document.getElementById('cv'), g = cv.getContext('2d');
cv.width = 1280 * DPR; cv.height = 632 * DPR;
const BL = '#58C4DD', TE = '#5CD0B3', GN = '#9BD770', YE = '#FFE066', OR = '#FF9D5C', RE = '#FC6255', GY = '#A6ADB8', DIM = '#5d6672', WH = '#F4F6F8', PU = '#C9A7F5', BG = '#0b0d11';
const CH = [GY, OR, BL, TE, GN, YE], KO = ['고정', '하중 z', '변위 x', '변위 y', '변위 z', '응력'];
const VT = [['0', ''], ['383', 'N'], ['0.132', 'mm'], ['−0.035', 'mm'], ['0.208', 'mm'], ['212', 'MPa']];
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), ease = x => { x = clamp(x); return x * x * x * (x * (6 * x - 15) + 10) }, mix = (a, b, t) => a + (b - a) * t;
const hex = h => [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16));
const mixc = (a, b, t) => { a = hex(a); b = hex(b); return `rgb(${a.map((x, j) => Math.round(x + (b[j] - x) * clamp(t)))})` };
const lut = cs => { const n = 256, o = []; for (let i = 0; i < n; i++) { const t = i / (n - 1) * (cs.length - 1), k = Math.min(cs.length - 2, t | 0); o.push(mixc(cs[k], cs[k + 1], t - k)) } return x => o[Math.round(clamp(x) * 255)] };
const SEQ = lut(['#1d3a63', '#2b7a9b', '#5cd0b3', '#ffe066']), ATT = lut(['#222b38', '#3b5a78', '#8cc4dd', '#fff6c2']), DIV = lut(['#FC6255', '#7d3a38', '#1a1e25', '#2c6577', '#58C4DD']);
const rnd = s => { let a = s * 2654435761 >>> 0; return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296 } };
const f2 = (v, d = 2) => { const s = Math.abs(v).toFixed(d); return (v < 0 && +s !== 0 ? '−' : '') + s };

let GA = 1; const A = a => { g.globalAlpha = clamp(GA * (a ?? 1)) }, fade = (a, f) => { if (a <= .004) return; const o = GA; GA *= a; f(); GA = o };
const FONT = { serif: '"Noto Serif KR",serif', sans: '"IBM Plex Sans KR",sans-serif', num: 'KaTeX_Main,"IBM Plex Sans KR",serif' };
function txt(s, x, y, o = {}) { A(o.al); g.fillStyle = o.col || WH; g.font = `${o.w || 400} ${o.s || 24}px ${FONT[o.f || 'sans']}`; g.textAlign = { l: 'left', c: 'center', r: 'right' }[o.an || 'l']; g.textBaseline = 'middle'; const L = String(s).split('\n'), lh = (o.s || 24) * 1.4; L.forEach((q, i) => g.fillText(q, x, y + (i - (L.length - 1) / 2) * lh)) }
/* formulas */
const POOL = {}, layer = document.getElementById('tex'); let used = {};
function tex(s, x, y, o = {}) { const al = clamp(GA * (o.al ?? 1)); if (al <= .004) return; const n = used[s] = (used[s] || 0) + 1, k = s + '#' + n; let e = POOL[k];
  if (!e) { e = POOL[k] = document.createElement('div'); e.className = 'x'; e.innerHTML = katex.renderToString(s, { throwOnError: true, strict: false }); layer.appendChild(e) }
  e.style.cssText = `visibility:visible;left:${x}px;top:${y}px;opacity:${al};font-size:${o.s || 28}px;color:${o.col || WH};transform:translate(${{ l: 0, c: -50, r: -100 }[o.an || 'l']}%,-50%)` }
const texReset = () => { used = {}; for (const k in POOL) POOL[k].style.visibility = 'hidden' };
/* shapes */
function line(x1, y1, x2, y2, o = {}) { A(o.al); g.strokeStyle = o.col || GY; g.lineWidth = o.w || 2; g.setLineDash(o.dash || []); g.beginPath(); g.moveTo(x1, y1); g.lineTo(x2, y2); g.stroke(); g.setLineDash([]) }
function arrow(x1, y1, x2, y2, o = {}) { const q = clamp(o.p ?? 1); if (q <= .01) return; const X = mix(x1, x2, q), Y = mix(y1, y2, q), a = Math.atan2(y2 - y1, x2 - x1), h = o.h || 11, L = Math.hypot(X - x1, Y - y1), hh = Math.min(h, L); A(o.al);
  g.strokeStyle = g.fillStyle = o.col || GY; g.lineWidth = o.w || 2.5; g.setLineDash(o.dash || []); g.beginPath(); g.moveTo(x1, y1); g.lineTo(X - Math.cos(a) * hh * .8, Y - Math.sin(a) * hh * .8); g.stroke(); g.setLineDash([]);
  g.beginPath(); g.moveTo(X, Y); g.lineTo(X - hh * Math.cos(a - .42), Y - hh * Math.sin(a - .42)); g.lineTo(X - hh * Math.cos(a + .42), Y - hh * Math.sin(a + .42)); g.fill() }
function rect(x, y, w, h, o = {}) { A(o.al); g.beginPath(); g.roundRect(x, y, w, h, o.r ?? 5); if (o.f) { g.fillStyle = o.f; g.fill() } if (o.col) { g.strokeStyle = o.col; g.lineWidth = o.w || 2; g.setLineDash(o.dash || []); g.stroke(); g.setLineDash([]) } }
function dot(x, y, r, o = {}) { A(o.al); g.beginPath(); g.arc(x, y, r, 0, 7); if (o.f !== 0) { g.fillStyle = o.col || WH; g.fill() } if (o.ring) { g.strokeStyle = o.ring; g.lineWidth = o.w || 3; g.stroke() } }
function poly(P, o = {}) { if (P.length < 2) return; A(o.al); g.strokeStyle = o.col || WH; g.lineWidth = o.w || 3; g.lineJoin = 'round'; g.beginPath(); P.forEach((q, i) => i ? g.lineTo(q[0], q[1]) : g.moveTo(q[0], q[1])); g.stroke() }
function brk(x, y0, y1, side, o = {}) { const d = side * (o.d || 9); A(o.al); g.strokeStyle = o.col || WH; g.lineWidth = o.w || 2; g.beginPath(); g.moveTo(x - d, y0); g.lineTo(x, y0); g.lineTo(x, y1); g.lineTo(x - d, y1); g.stroke() }
const box = (x, y, w, h, s, o = {}) => { rect(x, y, w, h, { f: '#161b23', col: WH, ...o }); txt(s, x + w / 2, y + h / 2, { an: 'c', s: o.s || 26, al: o.al, f: 'serif', col: o.tc }) };
/* a vector as a bar of cells: blue > 0, red < 0, dark = 0 */
function strip(x, y, w, h, v, o = {}) { const n = o.n || Math.min(32, v.length), m = o.m || rmsOf(v) * 2, H = o.dir === 'h', c = (H ? w : h) / n, R = Math.ceil(n * (o.rev ?? 1)); A(o.al);
  for (let i = 0; i < R; i++) { g.fillStyle = DIV(.5 + .5 * v[i] / m); H ? g.fillRect(x + i * c, y, c + .3, h) : g.fillRect(x, y + i * c, w, c + .3) }
  g.strokeStyle = o.col || GY; g.lineWidth = o.bw || 2; g.strokeRect(x, y, w, h) }
const rmsOf = v => { let s = 0; for (const q of v) s += q * q; return Math.sqrt(s / v.length) || 1 };
const vc = (v, m = 1) => mixc('#8d96a3', v > 0 ? BL : RE, Math.min(1, Math.abs(v) / m));
/* a column vector with its numbers; o.n numbers, then dots and the last one */
function col(cx, y, v, o = {}) { const n = o.n || 8, ch = o.ch || 34, w = o.w || 84, tail = o.tail ?? (v.length > n), R = (o.rev ?? 1) * (n + (tail ? 2 : 0)), H = ch * (n + (tail ? 1.7 : 0)), m = o.m || rmsOf(v) * 1.2;
  for (let i = 0; i < n; i++) txt(f2(v[i], o.d ?? 2), cx + w / 2 - 14, y + ch * (i + .5), { an: 'r', f: 'num', s: o.s || 23, al: (o.al ?? 1) * clamp(R - i), col: o.c ? o.c(i) : vc(v[i], m) });
  if (tail) { txt('⋮', cx, y + ch * (n + .28), { an: 'c', s: 22, al: (o.al ?? 1) * clamp(R - n), col: GY }); txt(f2(v[v.length - 1], o.d ?? 2), cx + w / 2 - 14, y + ch * (n + 1.15), { an: 'r', f: 'num', s: o.s || 23, al: (o.al ?? 1) * clamp(R - n - 1), col: o.c ? o.c(v.length - 1) : vc(v[v.length - 1], m) }) }
  brk(cx - w / 2, y - 4, y + H + 2, -1, { al: o.al, col: o.bc }); brk(cx + w / 2, y - 4, y + H + 2, 1, { al: o.al, col: o.bc }); return H }
function mat(x, y, M, o = {}) { const nr = o.nr || 8, nc = o.nc || 8, cw = o.cw || 60, ch = o.ch || 38, W = cw * (nc + 1.7), H = ch * (nr + 1), m = o.m || .35;
  for (let i = 0; i < nr; i++) { const on = o.hl == null ? 0 : clamp(1 - Math.abs(o.hl - i) * 1.4); if (on > 0) rect(x + 2, y + i * ch + 2, W - 4, ch - 4, { f: YE, al: .17 * on * (o.al ?? 1), r: 4 });
    for (let j = 0; j <= nc; j++) { const c = j < nc ? j : M[i].length - 1; txt(f2(M[i][c]), x + (j < nc ? cw * (j + 1) - 8 : W - 8), y + ch * (i + .5), { an: 'r', f: 'num', s: o.s || 21, al: (o.al ?? 1) * (o.hl == null ? .95 : mix(.55, 1, on)), col: vc(M[i][c], m) }) }
    txt('⋯', x + cw * nc + 22, y + ch * (i + .5), { an: 'c', s: 20, al: (o.al ?? 1) * .7, col: GY }) }
  txt('⋮', x + W / 2, y + ch * (nr + .4), { an: 'c', s: 24, al: o.al, col: GY }); brk(x - 6, y - 4, y + H, -1, { al: o.al }); brk(x + W + 6, y - 4, y + H, 1, { al: o.al }); return [W, H] }
/* 3D, z up */
function view(cx, cy, s, az, el) { const a = az * Math.PI / 180, e = el * Math.PI / 180, ca = Math.cos(a), sa = Math.sin(a), ce = Math.cos(e), se = Math.sin(e); const f = (x, y, z) => { const q = x * ca + y * sa; return [cx + (y * ca - x * sa) * s, cy + (q * se - z * ce) * s, q * ce + z * se] }; f.s = s; return f }
function viewAt(px, py, s, az, el, p) { const q = view(0, 0, s, az, el)(...p); return view(px - q[0], py - q[1], s, az, el) }
function axes3(V, R, o = {}) { const c = '#46505e', n = o.n || 5; for (let i = -n; i <= n; i++) { const u = R * i / n; for (const [a, b] of [[[u, -R, 0], [u, R, 0]], [[-R, u, 0], [R, u, 0]]]) { const p = V(...a), q = V(...b); line(p[0], p[1], q[0], q[1], { col: c, w: 1, al: (o.al ?? 1) * .33 }) } }
  for (const a of [[R, 0, 0], [0, R, 0], [0, 0, R * (o.z || .8)]]) { const p = V(-a[0], -a[1], a[2] ? 0 : 0), q = V(...a); arrow(p[0], p[1], q[0], q[1], { col: '#7a8594', w: 2, al: o.al }) } }
function vec3(V, a, b, o = {}) { const p = V(...a), q = V(...b); arrow(p[0], p[1], q[0], q[1], { w: 4, h: 14, ...o }); return q }
/* mesh nodes */
const D = NODES.map(r => ({ p: [r[0] / 1000, r[1] / 1000, r[2] / 1000], type: r[3], v: r.slice(4, 10), d: r.slice(10, 16) })), N = D.length, S = X.s;
const smax = Math.max(...D.map(d => d.v[5])), uzr = [Math.min(...D.map(d => d.v[4])), Math.max(...D.map(d => d.v[4]))];
const cS = i => SEQ(Math.pow(D[i].v[5] / smax, .9)), cSd = i => SEQ(Math.pow(Math.max(0, D[i].d[5]) / smax, .9)), cU = i => SEQ((D[i].v[4] - uzr[0]) / (uzr[1] - uzr[0]));
function cloud(V, o = {}) { const P = new Array(N); for (let i = 0; i < N; i++) { const q = V(...(o.pos ? o.pos(i) : D[i].p)); q.push(i); P[i] = q } P.sort((a, b) => a[2] - b[2]); A(o.al); const c = o.col || (() => '#5a6675'), r = o.r || 2.4;
  for (const q of P) { const z = o.size ? r * o.size(q[3]) : r; if (z < .1) continue; g.fillStyle = typeof c === 'string' ? c : c(q[3]); g.beginPath(); g.arc(q[0], q[1], z, 0, 7); g.fill() } }
const ring = (q, c = YE, r = 13, al = 1) => { dot(q[0], q[1], r, { f: 0, ring: '#000', w: 7, al }); dot(q[0], q[1], r, { f: 0, ring: c, w: 3.5, al }) };
/* heading and where-we-are marks */
const STEPS = ['크기', '값 → 벡터', '무엇', '모으기', '위치', '모든 node', '디코더'];
let HD = null;
function head(s, k, r) { HD = [s, k, r]; txt(s, 48, 42, { f: 'serif', s: 32, w: 600 }); if (r) { let x = 48 + g.measureText(s).width + 34; r.forEach(n => { const t = RQ[n - 1]; g.font = `500 20px ${FONT.sans}`; const w = g.measureText(t).width + 50; rect(x, 24, w, 36, { col: '#6b6330', f: '#1b1a10', w: 1.5, r: 18 }); badge(n, x + 19, 42, { r: 12 }); txt(t, x + 38, 43, { s: 20, w: 500, col: '#e9ddA0'.toLowerCase() }); x += w + 12 }) }
  if (k == null) return; const x0 = 1232 - 7 * 34; for (let i = 0; i < 7; i++) { dot(x0 + i * 36, 42, i === k ? 9 : 5, { col: i === k ? YE : i < k ? '#7a8594' : '#39424e' }); if (i < 6) line(x0 + i * 36 + 11, 42, x0 + (i + 1) * 36 - 11, 42, { col: '#39424e', w: 2 }) } }
const phiv = v => [v, ...ORD.map(j => Math.sin(2 * Math.PI * X.c[j] * v)), ...ORD.map(j => Math.cos(2 * Math.PI * X.c[j] * v))];
const ORD = X.c.map((c, i) => i).sort((a, b) => Math.abs(X.c[a]) - Math.abs(X.c[b])), FO = [0, ...ORD.map(j => j + 1), ...ORD.map(j => j + 9), 17, 18];   // waves shown slow to fast; the matrix columns follow the same order
const W1 = X.W1.map(r => FO.map(j => r[j])), FE = FO.map(j => X.feat[5][j]);
