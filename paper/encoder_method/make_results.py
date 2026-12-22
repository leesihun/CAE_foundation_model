"""Results table of the paper from an evaluation of the reconstruction run.

python make_results.py <eval_final.json | log.txt> [label] [--modes <run dir>]
  eval_final.json: final evaluation (train.py --recon); log.txt: the last 'eval step' block is used.
  --modes: folder with eval_full_enc_unk.json, eval_full_both_unk.json and eval_full_offnode0.5.json
           (train.py --eval_only ... --eval_names / --eval_offnode); fills Table "limits" (\\ResModesRows).
Writes results.tex (table rows and macros) and results.json (for the deck) next to this script.
Every number that the text of Section 3.3, the abstract and the conclusions quote is a macro of results.tex.
"""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
argv = sys.argv[1:]
MODES = None
if "--modes" in argv:
    i = argv.index("--modes")
    MODES = argv[i + 1]
    del argv[i:i + 2]
SRC = argv[0]
LABEL = argv[1] if len(argv) > 1 else ""
DS = {"ex1": "ex1 thermoelastic", "ex2": "ex2 contact", "ex5": "ex5 plate", "ex6": "ex6 flag",
      "ex8": "ex8 elasticity", "ex9": "ex9 plasticity", "ex10": "ex10 bracket"}
WORD = {"ex1": "One", "ex2": "Two", "ex5": "Five", "ex6": "Six", "ex8": "Eight", "ex9": "Nine", "ex10": "Ten"}
NCH = {"ex1": 10, "ex2": 15, "ex5": 12, "ex6": 12, "ex8": 1, "ex9": 5, "ex10": 6}     # channels per sample (h5data.py)
TEX = {"u_x": "u_x", "u_y": "u_y", "u_z": "u_z", "von_mises": r"\sigma_{\mathrm{vm}}", "part_id": r"\mathrm{part}",
       "fixed": r"\mathrm{fixed}", "ubar_x": r"\bar u_x", "ubar_y": r"\bar u_y", "ubar_z": r"\bar u_z", "F_z": "F_z",
       "die_profile": r"\mathrm{die}", "E": "E", "nu": r"\nu", "q_flux": "q_n", "k_cond": "k", "alpha_th": r"\alpha"}
TEX_DS = {("ex8", "von_mises"): r"\sigma"}        # Geo-FNO does not name the scalar stress of its elasticity set
RESP = ("u_x", "u_y", "u_z", "von_mises")        # response channels (displacements, stress)


def parse_log(fn):
    lines = open(fn).read().splitlines()
    starts = [i for i, l in enumerate(lines) if l.startswith("eval step")]
    i0 = starts[-1]
    step = int(lines[i0].split()[-1])
    res = {}
    pat = re.compile(r"^\s+(\S+)\s+(\S+)\s+relL2 ([\d.e+-]+)\s+\(true scale ([\d.e+-]+)\)\s+(\S+) ([\d.e+-]+)\s+\|dlog10 s\| ([\d.e+-]+)\s+n=(\d+)")
    for l in lines[i0 + 1:]:
        m = pat.match(l)
        if not m:
            if l.startswith("step") or l.startswith("eval"):
                break
            continue
        ds, ch = m.group(1), m.group(2)
        res.setdefault(ds, {})[ch] = dict(rel_l2=float(m.group(3)), rel_l2_oracle_scale=float(m.group(4)),
                                          baseline=m.group(5), baseline_rel_l2=float(m.group(6)),
                                          abs_log10_scale_err=float(m.group(7)), n=int(m.group(8)))
    return res, step


def sym(ds, ch):
    base, st = re.match(r"([a-zA-Z_]+)(\(\w+\))?", ch).groups()
    t = TEX_DS.get((ds, base), TEX.get(base, base.replace("_", r"\_")))
    return "$" + t + "$" + (r"\,{\scriptsize " + st[1:-1] + "}" if st else ""), base


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


if SRC.endswith(".json"):
    R, step = json.load(open(SRC)), None
else:
    R, step = parse_log(SRC)
missing = [d for d in DS if d not in R]
if missing:
    sys.exit(f"make_results: datasets missing from {SRC}: {missing} (an unfinished evaluation?)")

blocks, rows_all = {}, []                       # rows_all: (ds, channel, base name, entry) of the evaluated channels
for ds in DS:
    ev = {ch: v for ch, v in R[ds].items() if v["n"] > 0}          # n = 0: zero in every evaluated sample
    ns = sorted({v["n"] for v in ev.values()})
    ntxt = str(ns[0]) if len(ns) == 1 else f"{ns[0]}--{ns[-1]}"
    rows = [r"\multicolumn{5}{@{}l}{\textit{" + DS[ds] + "}" + f" ({ntxt})" + r"} \\"]
    for ch, v in ev.items():
        s, base = sym(ds, ch)
        rows.append(f"\\quad {s} & {v['rel_l2']:.3f} & {v['rel_l2_oracle_scale']:.3f} & {v['baseline_rel_l2']:.3f} & {v['abs_log10_scale_err']:.3f} \\\\")
        rows_all.append((ds, ch, base, v))
    blocks[ds] = "\n".join(rows)
allm = np.array([v["rel_l2"] for *_, v in rows_all])
allo = np.array([v["rel_l2_oracle_scale"] for *_, v in rows_all])
allb = np.array([v["baseline_rel_l2"] for *_, v in rows_all])
alls = np.array([v["abs_log10_scale_err"] for *_, v in rows_all])
n_all = sum(NCH.values())
iw = int(allo.argmax())
notbeat = [(ds, ch, v) for ds, ch, _, v in rows_all if not v["rel_l2_oracle_scale"] < v["baseline_rel_l2"]]
resp2 = [v["rel_l2_oracle_scale"] for ds, _, b, v in rows_all if ds == "ex2" and b in RESP]
resp_o = [v["rel_l2_oracle_scale"] for ds, _, b, v in rows_all if ds != "ex2" and b in RESP]
ms = float(np.median(alls))
SPLIT = ("ex1", "ex2", "ex5")  # left half of the table; the rest on the right
mac = {
    "ResRowsA": "\n\\addlinespace[2pt]\n".join(b for d, b in blocks.items() if d in SPLIT),
    "ResRowsB": "\n\\addlinespace[2pt]\n".join(b for d, b in blocks.items() if d not in SPLIT),
    "ResNch": str(len(allm)), "ResNall": str(n_all), "ResNzero": str(n_all - len(allm)),
    "ResMedian": f"{np.median(allm):.3f}", "ResMedianOracle": f"{np.median(allo):.3f}", "ResMedianBase": f"{np.median(allb):.3f}",
    "ResMedianPct": pct(np.median(allm)), "ResMedianOraclePct": pct(np.median(allo)),
    "ResMax": f"{allm.max():.3f}", "ResMaxOracle": f"{allo.max():.3f}",
    "ResWorst": sym(rows_all[iw][0], rows_all[iw][1])[0] + " of " + rows_all[iw][0],
    "ResWithin": str(int((allo <= 0.03).sum())),
    "ResBeat": str(int((allm < allb).sum())), "ResBeatOracle": str(int((allo < allb).sum())),
    "ResNotBeat": str(len(notbeat)),
    "ResNotBeatList": ", ".join(f"{sym(ds, ch)[0]} of {ds}" for ds, ch, _ in notbeat),
    "ResNotBeatMax": f"{max([v['rel_l2_oracle_scale'] for *_, v in notbeat], default=0):.3f}",
    "ResMedScaleErr": f"{ms:.3f}", "ResMedScalePct": f"{100 * (10 ** ms - 1):.0f}",
    "ResRespTwoMin": f"{min(resp2):.3f}", "ResRespTwoMax": f"{max(resp2):.3f}", "ResRespOther": f"{np.median(resp_o):.3f}",
    "ResSource": LABEL or (f"step {step:,}" if step else "final"),
}
for ds in DS:
    o = [v["rel_l2_oracle_scale"] for d, *_, v in rows_all if d == ds]
    s = [v["abs_log10_scale_err"] for d, *_, v in rows_all if d == ds]
    mac["ResMed" + WORD[ds]] = f"{np.median(o):.3f}"
    mac["ResScale" + WORD[ds]] = f"{np.median(s):.3f}"

# ---- limits: names removed, queries at nodes that are not encoded (median over the channels, input scale)
modes = {}
if MODES:
    files = {"given": SRC if SRC.endswith(".json") else None, "enc_unk": "eval_full_enc_unk.json",
             "both_unk": "eval_full_both_unk.json", "offnode": "eval_full_offnode0.5.json"}
    for key, fn in files.items():
        fn = fn if key == "given" else os.path.join(MODES, fn)
        if fn and os.path.exists(fn):
            r = json.load(open(fn))
            modes[key] = {ds: [v["rel_l2_oracle_scale"] for v in r[ds].values() if v["n"] > 0] for ds in DS if ds in r}
        elif key == "given":
            modes[key] = {ds: [v["rel_l2_oracle_scale"] for d, *_, v in rows_all if d == ds] for ds in DS}
if len(modes) == 4:
    rows = []
    for ds in DS:
        rows.append(DS[ds] + " & " + " & ".join(f"{np.median(modes[k][ds]):.3f}" for k in ("given", "enc_unk", "both_unk", "offnode")) + r" \\")
    rows.append(r"\midrule")
    rows.append("All channels & " + " & ".join(f"{np.median(sum(modes[k].values(), [])):.3f}" for k in ("given", "enc_unk", "both_unk", "offnode")) + r" \\")
    mac["ResModesRows"] = "\n".join(rows)
    for k, name in (("enc_unk", "ResModeEnc"), ("both_unk", "ResModeBoth"), ("offnode", "ResModeOff")):
        mac[name] = f"{np.median(sum(modes[k].values(), [])):.3f}"
        mac[name + "Pct"] = f"{100 * np.median(sum(modes[k].values(), [])):.0f}"
else:
    mac["ResModesRows"] = r"\multicolumn{5}{c}{\pending}\\"
    mac.update(ResModeEnc=r"\pending", ResModeBoth=r"\pending", ResModeOff=r"\pending")
    mac.update(ResModeEncPct=r"\pending", ResModeBothPct=r"\pending", ResModeOffPct=r"\pending")

with open(os.path.join(HERE, "results.tex"), "w", encoding="utf8") as fh:
    for k, v in mac.items():
        fh.write("\\def\\" + k + "{" + v + "}\n" if "Rows" not in k else "\\def\\" + k + "{%\n" + v + "}\n")
json.dump(dict(R=R, step=step, label=mac["ResSource"], median=float(np.median(allm)), median_oracle=float(np.median(allo)),
               n_channels=len(allm), n_channels_all=n_all,
               modes={k: {ds: float(np.median(v)) for ds, v in d.items()} for k, d in modes.items()}),
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
print({k: v for k, v in mac.items() if "Rows" not in k})
