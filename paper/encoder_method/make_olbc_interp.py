"""Table and macros for the interpolating decoder on Ariadne's elasticity benchmark (Section sec:ariadne).
python make_olbc_interp.py  -> olbc_interp_results.tex
Reads train_head.py results: r_local/olbc_lin/result.json (decoder trained on the linear sets) and, if present, r_local/olbc_all/result.json
(trained on both sets); the withheld-node test of Ariadne (24 samples per set, same halves of the nodes) and asinh_olbc_test_seed1.json."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); H = os.path.join(HERE, "../../experiments/ucae_v1/interp_head")
sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, ".."))
from train_head import subset_means
SETS = ("olbc_lin", "olbc_rub"); N = dict(olbc_lin=512, olbc_rub=251)
ari = json.load(open("D:/ariadne/work/heldout/heldout_results.json"))["summary"]; ib = json.load(open(os.path.join(HERE, "../../experiments/ucae_v1/research_20261222/asinh_olbc_test_seed1.json")))   # model-free, same halves as train_head.py
f = lambda x: f"{x:.2f}"


def load(run):
    """(all samples, 24 samples) per set and read-out"""
    r = json.load(open(os.path.join(H, "r_local", run, "result.json"))); o = {}
    for s in SETS:
        n = max(m["n"] for m in r[s].values()); assert n == N[s], (s, n)
        o[s] = {k: sum(m[k]["l1"] for m in r[s].values()) / len(r[s]) for k in next(iter(r[s].values())) if k != "n"}, subset_means(r[s], N[s])
    return o


lin = load("olbc_lin"); both = load("olbc_all") if os.path.exists(os.path.join(H, "r_local/olbc_all/result.json")) else None
if both:                                                   # the untrained read-outs of the two runs come from the same frozen model and nodes
    for s in SETS:
        for k in ("direct", "poly_deg2_k24", "node"):
            a, b = lin[s][0][k], both[s][0][k]; print("control", s, k, round(a, 4), round(b, 4)); assert abs(a - b) < 0.02, (s, k, a, b)
row = lambda name, a: name + " & " + " & ".join(a) + r" \\"
get = lambda o, k: [f(o["olbc_lin"][0][k]), f(o["olbc_rub"][0][k]), f(o["olbc_lin"][1][k]), f(o["olbc_rub"][1][k])]
A = lambda k: [f(ari["linear"]["error_percent"][k]["mean"]), f(ari["rubber"]["error_percent"][k]["mean"])]
R = [row("Ariadne, pretrained", ["--", "--"] + A("C")), r"\midrule",
     row("Node decoder, queried directly", get(lin, "direct")),
     row("Degree 2, $p_3$, no training", get(lin, "poly_deg2_k24")),
     row(r"Degree 2 of $\operatorname{asinh}$, $p_4$, no training", get(lin, "poly_asinh_deg2_k24")),
     row("Interpolating decoder, linear", get(lin, "head_mix_k24_dir"))]
if both:
    R.append(row("Interpolating decoder, both", get(both, "head_mix_k24_dir")))
R += [r"\midrule", row("Linear interpolation of the true values", [f(sum(ib[s]["raw_tri"]["l1"]) / 5) for s in SETS] + A("T_delaunay")),
      row("Node decoder at the encoded nodes", get(lin, "node")), row("Ariadne at the encoded nodes", ["--", "--"] + A("B"))]
mac = {"OiRows": "\n".join(R)}
for o, t in ((lin, "Lin"), (both, "Both")):
    if o:
        for k, n in (("direct", "Direct"), ("poly_deg2_k24", "Poly"), ("poly_asinh_deg2_k24", "PolyAs"), ("head_mix_k24_dir", "Mix"), ("node", "Enc")):
            for s, sn in (("olbc_lin", "L"), ("olbc_rub", "R")):
                for i, q in ((0, ""), (1, "Sub")):
                    mac["Oi" + t + n + sn + q] = f(o[s][i][k])
for k, n in (("C", "Off"), ("B", "On")):
    mac["OiAri" + n + "L"], mac["OiAri" + n + "R"] = A(k)
for s, sn in (("linear", "L"), ("rubber", "R")):
    mac["OiAriTok" + sn] = f"{ari[s]['tokens_per_field']['tokens_B'][1]:.0f}"
# per sample and channel, the 24 samples with the same halves of the nodes: medians, and in how many pairs the read-out is better than Ariadne
C = ["u_x", "u_y", "s_xx", "s_xy", "s_yy"]; it = json.load(open("D:/ariadne/work/heldout/heldout_results.json"))["items"]; med = lambda v: sorted(v)[len(v) // 2] if len(v) % 2 else sum(sorted(v)[len(v) // 2 - 1:len(v) // 2 + 1]) / 2
for S, s, sn in (("linear", "olbc_lin", "L"), ("rubber", "olbc_rub", "R")):
    for t, run in (("Lin", "olbc_lin"),) + ((("Both", "olbc_all"),) if both else ()):
        r = json.load(open(os.path.join(H, "r_local", run, "result.json")))[s]; ma, mo, win, n, top = [], [], 0, 0, []
        for c in C:
            a = {i["j"]: i["err"]["C"][c] for i in it if i["set"] == S and c in i["err"]["C"]}; o = {int(q[0]): q[1:] for q in r[c + "(next)"]["head_mix_k24_dir"]["items"]}
            pa = {j: 100 * x[0] / x[1] for j, x in a.items()}; po = {j: 100 * o[j][0] / o[j][1] for j in a}
            ma.append(med(list(pa.values()))); mo.append(med(list(po.values()))); win += sum(po[j] < pa[j] for j in a); n += len(a)
            top.append((max(o[j][0] for j in a) / sum(o[j][0] for j in a), max(x[0] for x in a.values()) / sum(x[0] for x in a.values())))
        mac["OiAriMed" + sn], mac["Oi" + t + "Med" + sn], mac["Oi" + t + "Win" + sn], mac["OiPairs" + sn] = f(sum(ma) / 5), f(sum(mo) / 5), str(win), str(n)
        print(S, t, "share of the largest sample in the pooled error (ours, Ariadne)", [(c, round(x, 2), round(y, 2)) for c, (x, y) in zip(C, top)])
with open(os.path.join(HERE, "olbc_interp_results.tex"), "w", encoding="utf-8") as h:
    h.write("% written by make_olbc_interp.py\n" + "".join(f"\\def\\{k}{{{v}}}\n" for k, v in mac.items()))
print("\n".join(R)); print({k: v for k, v in mac.items() if k != "OiRows"})
if not both: print("!!! decoder trained on both sets is missing")
