"""Comparison tables with Ariadne (Section 3.4) from the evaluations.

python make_olbc_results.py <ariadne_pretrained_olbc.json> <run dir>=<label>[|<short label>] [...]
  run dir: holds olbc_test.json (olbc_eval.py) and args.json. Writes olbc_results.tex and olbc_results.json here.
  Optional in a run dir: olbc_test_off50.json (olbc_eval.py --offnode 0.5), the error at nodes left out of the input.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
F = ["u_x", "u_y", "s_xx", "s_xy", "s_yy"]
ari = json.load(open(sys.argv[1]))["datasets"]
lin, rub = ari["olbc_sqh_linear"], ari["olbc_sqh_rubber"]
mac = {"OlbcRepro": f"{lin['mean_relL1']:.2f}\\,\\% and {rub['mean_relL1']:.2f}\\,\\%",
       "OlbcTokens": f"{int(lin['tokens_per_field']['mean']):,}".replace(",", "{,}")}
rows, frows, xrows = [], [], []
out = dict(ariadne=dict(linear=lin["mean_relL1"], rubber=rub["mean_relL1"],
                        linear_relL2=lin["mean_relL2"], rubber_relL2=rub["mean_relL2"]))
for name, d in (("Ariadne (reproduced), linear", lin), ("Ariadne (reproduced), rubber", rub)):
    frows.append(name + " & " + " & ".join(f"{d['per_field_relL1'][f]:.3f}" for f in F) + r" \\")
xrows.append(f"Ariadne (reproduced) & {lin['mean_relL2']:.2f} & {rub['mean_relL2']:.1f} & -- & -- & -- & -- \\\\")


def num(d, *keys, fmt="{:.2f}"):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return "--"
        d = d[k]
    return fmt.format(d)


for arg in sys.argv[2:]:
    run, label = arg.split("=", 1)
    label, short = label.split("|") if "|" in label else (label, label)      # short: label in the wider tables
    r = json.load(open(os.path.join(run, "olbc_test.json")))
    lat = r["latent"]
    per = lat["per_node"]
    latent = f"${per}\\times{lat['nodes']:,}$ numbers + 5 scales".replace(",", "{,}")
    li, ru = r["olbc_lin"]["input"], r["olbc_rub"]["input"]
    rows.append(f"{label} & {latent} & {lat['params'] / 1e6:.2f} M & {li['mean_relL1']:.3f} & {ru['mean_relL1']:.3f} \\\\")
    for set_, d in (("linear", li), ("rubber", ru)):
        frows.append(f"{short}, {set_} & " + " & ".join(f"{d['per_field_relL1'][f]:.3f}" for f in F) + r" \\")
    off = os.path.join(run, "olbc_test_off50.json")
    off = json.load(open(off)) if os.path.exists(off) else {}
    if off and "OlbcHeldLin" not in mac:                   # first run with a held-out evaluation: macros for the text
        mac.update(OlbcHeldLin=f"{off['olbc_lin']['input']['mean_relL1']:.1f}",
                   OlbcHeldRub=f"{off['olbc_rub']['input']['mean_relL1']:.1f}",
                   OlbcNodeLin=f"{li['mean_relL1']:.2f}", OlbcNodeRub=f"{ru['mean_relL1']:.2f}",
                   OlbcHeldItemsLin=str(off["olbc_lin"]["n_items"]), OlbcHeldItemsRub=str(off["olbc_rub"]["n_items"]))
    xrows.append(f"{short} & {li['mean_relL2']:.2f} & {ru['mean_relL2']:.1f} & "
                 f"{num(r, 'olbc_lin', 'top1', 'mean_relL1')} & {num(r, 'olbc_rub', 'top1', 'mean_relL1')} & "
                 f"{num(off, 'olbc_lin', 'input', 'mean_relL1')} & {num(off, 'olbc_rub', 'input', 'mean_relL1')} \\\\")
    out[label] = dict(linear=li["mean_relL1"], rubber=ru["mean_relL1"],
                      linear_relL2=li["mean_relL2"], rubber_relL2=ru["mean_relL2"],
                      linear_top1=r["olbc_lin"].get("top1", {}).get("mean_relL1"),
                      rubber_top1=r["olbc_rub"].get("top1", {}).get("mean_relL1"),
                      linear_offnode50=off.get("olbc_lin", {}).get("input", {}).get("mean_relL1"),
                      rubber_offnode50=off.get("olbc_rub", {}).get("input", {}).get("mean_relL1"),
                      linear_decoded_scale=r["olbc_lin"]["decoded"]["mean_relL1"],
                      rubber_decoded_scale=r["olbc_rub"]["decoded"]["mean_relL1"], latent=lat)
interp = os.path.join(HERE, "olbc_interp.json")        # interpolation from the encoded half (interp_baseline.py), optional
if os.path.exists(interp):
    ib = json.load(open(interp))
    for key, name in (("linear", "Linear interpolation"), ("nearest", "Nearest encoded node")):
        xrows.append(f"{name} & -- & -- & -- & -- & {ib['olbc_lin'][key]['mean']:.2f} & {ib['olbc_rub'][key]['mean']:.2f} \\\\")
    out["interpolation"] = ib
mac["OlbcRows"] ="\n".join(rows) if rows else r"\multicolumn{5}{l}{This work: \pending}\\"
mac["OlbcFields"] = "\n".join(frows)
mac["OlbcExtra"] = "\n".join(xrows)      # rel-L2 lin, rub | top-1 % rel-L1 lin, rub | rel-L1 at held-out nodes lin, rub
with open(os.path.join(HERE, "olbc_results.tex"), "w", encoding="utf8") as fh:
    for k, v in mac.items():
        fh.write("\\def\\" + k + "{%\n" + v + "}\n")
json.dump(out, open(os.path.join(HERE, "olbc_results.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
