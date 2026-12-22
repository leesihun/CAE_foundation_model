// Result slides for build_ucae.js: node build_ucae.js <out.pptx> runs/universal/eval_final.json
const fs = require("fs");
const path = require("path");

module.exports = function (H) {
  const { pres, slide, text, lead, box, table, cap, R, INK, MUTED, BLUE, ORANGE, TEAL, LINE, BG2 } = H;
  const f = (x) => x.toFixed(2);
  const runs = path.dirname(path.dirname(__filename.replace(/\\/g, "/")));

  // 1. setup
  let s = slide("설정: 구조 데이터 5종을 모델 하나로 학습");
  lead(s, "데이터마다 channel 구성이 다르지만 같은 encoder, decoder, 이름 사전을 씁니다.");
  table(s, [
    ["데이터", "해석", "입력 channel", "출력 channel", "train / test"],
    ["ex1", "정적, 부품 조립", "part_id, fixed", "u_x, u_y, von_mises", "90 / 10"],
    ["ex5", "증분 n → n+1", "u (cur), von_mises (cur), fixed, ubar (next)", "u, von_mises (next)", "3,510 / 390"],
    ["ex8", "정적, 형상만", "없음 (좌표만)", "von_mises", "900 / 100"],
    ["ex9", "증분 n → n+1", "u_x, u_y (cur), die_profile", "u_x, u_y (next)", "15,390 / 1,710"],
    ["ex10", "정적, 하중 F_z", "fixed, F_z", "u, von_mises", "1,527 / 170"],
  ], { x: 0.6, y: 1.9, w: 12.1, colW: [1.0, 2.2, 4.3, 2.8, 1.8], fs: 14, rowH: 0.45, firstBold: true });
  box(s, 0.6, 5.0, 12.1, 1.45,
    "모델 1.9M parameters (d = 128, supernode 256, latent 128)  ·  30k step, batch 8, AdamW 3e-4, fp16  ·  RTX 2080 SUPER에서 약 77분\n" +
    "학습: step마다 forward 과제(출력 channel 전부 숨김) 50%, 무작위 channel·node 숨김 50%, 이름 dropout 10%\n" +
    "평가: test 표본 전체 node를 입력으로 넣고 출력 channel을 모든 node에서 query, relative L2", BLUE, { fs: 14, align: "left" });

  // 2. table
  const rows = [["데이터", "출력", "모델", "s 정답 사용", "baseline", "baseline 오차", "|Δlog10 s|"]];
  for (const [ds, d] of Object.entries(R)) for (const [k, v] of Object.entries(d)) {
    const win = v.rel_l2 < v.baseline_rel_l2;
    rows.push([ds, k.replace("(next)", ""),
      { text: f(v.rel_l2), options: { bold: true, color: win ? TEAL : ORANGE } },
      f(v.rel_l2_oracle_scale), v.baseline === "persistence" ? "persistence" : "train 평균",
      f(v.baseline_rel_l2), v.abs_log10_scale_err.toFixed(3)]);
  }
  s = slide("결과: 정적 해석은 평균보다 크게 낫고, 증분은 persistence를 못 넘음");
  table(s, rows, { x: 0.6, y: 1.3, w: 8.2, colW: [0.8, 1.35, 0.9, 1.25, 1.45, 1.35, 1.1], fs: 12, rowH: 0.34 });
  box(s, 9.1, 1.3, 3.6, 2.35, "정적 (ex1, ex8, ex10)\n모든 출력에서 train 평균보다 낮음.\nex10 u_x 0.15 vs 0.94", TEAL, { fs: 14, align: "left", valign: "top" });
  box(s, 9.1, 3.85, 3.6, 2.6, "증분 (ex5, ex9)\n현재 값을 그대로 내는 persistence보다 나쁨. ex5 0.57–1.07 vs 0.12–0.20, ex9 0.35 vs 0.32–0.34", ORANGE, { fs: 14, align: "left", valign: "top" });
  cap(s, 0.6, 6.45, 8.2,"relative L2, test 전체(최대 200개). 초록 = baseline보다 낮음, 주황 = 높음. s 정답 사용 = 값 v̂는 모델, 크기 s만 정답으로 바꾼 경우", { align: "left", h: 0.4 });

  // 3. chart: scale error share
  const labels = [], m = [], o = [], b = [];
  for (const [ds, d] of Object.entries(R)) for (const [k, v] of Object.entries(d)) {
    labels.push(`${ds} ${k.replace("(next)", "").replace("von_mises", "vm")}`);
    m.push(+v.rel_l2.toFixed(3)); o.push(+v.rel_l2_oracle_scale.toFixed(3)); b.push(+v.baseline_rel_l2.toFixed(3));
  }
  s = slide("오차의 절반가량은 크기 s를 틀려서 생김");
  lead(s, "같은 v̂에 정답 s를 곱하면 오차가 크게 줄어듭니다. 크기 예측(log10 ŝ)이 지금 병목입니다.");
  s.addChart(pres.charts.BAR, [
    { name: "모델", labels, values: m },
    { name: "s만 정답", labels, values: o },
    { name: "baseline", labels, values: b },
  ], {
    x: 0.6, y: 1.85, w: 12.1, h: 4.9, barDir: "col", barGrouping: "clustered", chartColors: ["24578F", "00756B", "C9D3DC"],
    showLegend: true, legendPos: "t", legendFontSize: 12, legendFontFace: "+mn-lt",
    catAxisLabelFontSize: 10, catAxisLabelFontFace: "+mn-lt", catAxisLabelColor: "56656F", catAxisLabelRotate: -45,
    valAxisLabelFontSize: 11, valAxisLabelFontFace: "+mn-lt", valAxisLabelColor: "56656F", valAxisMaxVal: 1.2,
    valAxisTitle: "relative L2", showValAxisTitle: true, valAxisTitleFontSize: 12, valAxisTitleColor: "56656F",
    valGridLine: { color: "E3E8EE", size: 0.75 }, catGridLine: { style: "none" },
  });

  // 4. OLBC (optional)
  const sc = path.join(runs, "olbc_scratch", "eval_final.json"), ft = path.join(runs, "olbc_finetune", "eval_final.json");
  if (fs.existsSync(sc) && fs.existsSync(ft)) {
    const A = JSON.parse(fs.readFileSync(sc, "utf8")), B = JSON.parse(fs.readFileSync(ft, "utf8"));
    const mean = (X, k, key) => Object.values(X).reduce((a, d) => a + d[k][key], 0) / Object.keys(X).length;
    const rr = [["출력", "scratch", "fine-tune", "train 평균"]];
    for (const k of Object.keys(Object.values(A)[0])) {
      const a = mean(A, k, "rel_l2"), b2 = mean(B, k, "rel_l2");
      rr.push([k.replace("(next)", ""), f(a), { text: f(b2), options: { bold: true, color: b2 < a ? TEAL : ORANGE } }, f(mean(A, k, "baseline_rel_l2"))]);
    }
    s = slide("Ariadne OLBC: 사전학습이 도움은 되지만 아직 쓸 수준은 아님");
    lead(s, "2D 선형탄성 3재료, 학습 576개. traction t, E, ν, 응력 3성분은 구조 데이터에 없던 채널. 둘 다 6k step.");
    table(s, rr, { x: 0.6, y: 1.9, w: 6.6, colW: [1.8, 1.6, 1.6, 1.6], fs: 14, rowH: 0.48 });
    cap(s, 0.6, 4.95, 6.6, "relative L2, 재료 m1–m3 평균. test.nc만 받아 80/20으로 나눔", { align: "left" });
    box(s, 7.6, 1.9, 5.1, 1.45, "scratch: 평균 예측과 같음(1.00). 6k step 동안 아무것도 못 배움", ORANGE, { fs: 14, align: "left" });
    box(s, 7.6, 3.5, 5.1, 1.45, "fine-tune: 구조 데이터로 학습한 가중치에서 시작하면 학습이 시작됨 (loss 0.44 → 0.35, 오차 0.87–0.98)", TEAL, { fs: 14, align: "left" });
    box(s, 7.6, 5.1, 5.1, 1.35, "다음: train.nc 26 GB × 3 다운로드 중. 데이터를 수십 배로 늘리고 더 오래 학습", BLUE, { fs: 14, align: "left" });
  }
};
