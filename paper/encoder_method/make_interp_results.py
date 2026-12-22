"""Numbers of the section on the interpolating decoder.

python make_interp_results.py [<h5 result.json>] [olbc_all=<result.json>] [olbc_lin=<result.json>]
Default: ../../experiments/ucae_v1/interp_head/r_local/h5_all/result.json. Writes interp_results.tex (macros and table rows).
"""
import json, os, re, statistics as st, sys

HERE = os.path.dirname(os.path.abspath(__file__))
arg = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
h5 = next((a for a in sys.argv[1:] if "=" not in a), os.path.join(HERE, "../../experiments/ucae_v1/interp_head/r_local/h5_all/result.json"))
r = json.load(open(h5, encoding="utf-8"))
COL = ["direct", "poly_deg2_k24", "head_mix_k24_dir", "polytrue_deg2_k24", "node"]             # columns of the table
NEW, OLD, POL = "head_mix_k24_dir", "direct", "poly_deg2_k24"
drop = lambda c: re.sub(r"[ _(].*", "", c) == "fixed" or c.startswith("fixed")
f = lambda v: f"{v:.2f}" if v < 100 else f"{v:.0f}"
mean = lambda s, n, key, keep: st.mean(m[n][key] for c, m in r[s].items() if keep(c))
allc, nof = (lambda c: True), (lambda c: not drop(c))
rows = []
for s in r:
    it = max(m["n"] for m in r[s].values())
    rows.append(f"{s} & {it} & {len(r[s])} & " + " & ".join(f(mean(s, n, "l1", allc)) for n in COL) + r" \\")
tot = lambda key, keep: [st.mean(mean(s, n, key, keep) for s in r) for n in COL]
nch, nchf = sum(len(r[s]) for s in r), sum(nof(c) for s in r for c in r[s])
rows.append(r"\midrule")
rows.append(f"Mean of the sets & & {nch} & " + " & ".join(map(f, tot("l1", allc))) + r" \\")
rows.append(f"\\quad without \\texttt{{fixed}} & & {nchf} & " + " & ".join(map(f, tot("l1", nof))) + r" \\")
rows.append(f"\\quad relative $L_2$ & & {nch} & " + " & ".join(map(f, tot("l2", allc))) + r" \\")
ch = [m for s in r for m in r[s].values()]
polys = [n for n in ch[0] if n.startswith("poly_")]
best = [min(m[p]["l1"] for p in polys) for m in ch]
cnt = lambda c: str(sum(c))
mac = dict(IntRows="\n".join(rows), IntNch=str(nch), IntNfixed=str(nch - nchf),
           IntBeatOld=cnt(m[NEW]["l1"] < m[OLD]["l1"] for m in ch),
           IntBeatPoly=cnt(m[NEW]["l1"] < 0.98 * m[POL]["l1"] for m in ch), IntLosePoly=cnt(m[NEW]["l1"] > 1.02 * m[POL]["l1"] for m in ch),
           IntBeatBest=cnt(m[NEW]["l1"] < 0.98 * b for m, b in zip(ch, best)), IntLoseBest=cnt(m[NEW]["l1"] > 1.02 * b for m, b in zip(ch, best)),
           IntMedOld=f(st.median(m[OLD]["l1"] for m in ch)), IntMedNew=f(st.median(m[NEW]["l1"] for m in ch)),
           IntMedPoly=f(st.median(m[POL]["l1"] for m in ch)), IntMedNode=f(st.median(m["node"]["l1"] for m in ch)))
for n, k in ((OLD, "Old"), (POL, "Poly"), (NEW, "New"), ("polytrue_deg2_k24", "True"), ("node", "Node"), ("head_mix_k24", "NoDir"), ("head_mix_k24_dir_tok", "Tok")):
    mac["IntMean" + k] = f(st.mean(mean(s, n, "l1", allc) for s in r)); mac["IntNof" + k] = f(st.mean(mean(s, n, "l1", nof) for s in r))
    for s, t in (("ex5", "Five"), ("ex6", "Six"), ("ex8", "Eight"), ("ex9", "Nine"), ("ex10", "Ten"), ("ex2", "Two"), ("ex1", "One")):
        mac["Int" + t + k] = f(mean(s, n, "l1", allc)); mac["Int" + t + "Nof" + k] = f(mean(s, n, "l1", nof))
bd = os.path.join(os.path.dirname(h5), "body_%s_own.json"); BR = [r"\midrule"]                    # neighbours restricted to the body of the query node (eval_body.py)
for s, t in (("ex2", "Two"), ("ex5", "Five")):
    if os.path.exists(bd % s):
        b = json.load(open(bd % s, encoding="utf-8")); r[s + "b"] = b[s]
        BR.append(f"{s}, same body & {max(m['n'] for m in b[s].values())} & {len(b[s])} & " + " & ".join(f(mean(s + "b", n, "l1", allc)) for n in COL) + r" \\")
        mac["Int" + t + "BodyNew"] = f(mean(s + "b", NEW, "l1", allc)); mac["Int" + t + "BodyNofNew"] = f(mean(s + "b", NEW, "l1", nof))
        for c, q in (("u_x(next)", "Ux"), ("von_mises(next)", "Vm")):
            mac[f"Int{t}{q}New"], mac[f"Int{t}{q}Body"] = f(r[s][c][NEW]["l1"]), f(b[s][c][NEW]["l1"])
BR.append("Mean, same body & & & " + " & ".join(f(st.mean(mean(s + "b" if s + "b" in r else s, n, "l1", allc) for s in r if not s.endswith("b"))) for n in COL) + r" \\")
mac["IntBodyRows"] = "\n".join(BR)
mac["IntMeanBody"] = f(st.mean(mean(s + "b" if s + "b" in r else s, NEW, "l1", allc) for s in r if not s.endswith("b")))
r = {s: v for s, v in r.items() if not s.endswith("b")}
mac["IntTenVmNew"], mac["IntTenVmTrue"] = f(r["ex10"]["von_mises(next)"][NEW]["l1"]), f(r["ex10"]["von_mises(next)"]["polytrue_deg2_k24"]["l1"])
near = sum(m[NEW]["l1"] < 1.25 * m["node"]["l1"] for m in ch); mac["IntNearNode"] = str(near)
# ---- level rule and same-body search (interp_head/rules_table.py; r_local/untrained/*.json)
sys.path.insert(0, os.path.join(HERE, "../../experiments/ucae_v1/interp_head")); import rules_table as RT
u = RT.load(); assert RT.control(u)[0] < 1e-3, RT.control(u)
TC = [("direct", 0), ("deg2_k24", 0), ("mix", 0), ("snap_deg2_k24", 1), ("snap_mix", 1), ("true_deg2_k24", 0), ("node", 0), ("snap_node", 0)]   # (read-out, same body)
two = [s for s in RT.SETS if (s, "own") in u]; full = [s for s in RT.SETS if (s, "all") in u]; TR = []
for s in full:
    v = u[s, "all"]; TR.append(f"{s} & {max(m['n'] for m in v.values())} & {len(v)} & " + " & ".join(f(RT.means(u, n, b)[1][s]) for n, b in TC) + r" \\")
TR.append(r"\midrule")
for t, keep, key, c in (("Mean of the sets", allc, "l1", nch), (r"\quad without \texttt{fixed}", nof, "l1", nchf), (r"\quad relative $L_2$", allc, "l2", nch)):
    TR.append(f"{t} & & {c} & " + " & ".join(f(RT.means(u, n, b, keep, key)[0]) for n, b in TC) + r" \\")
mac["IntRuleRows"] = "\n".join(TR)
for n, k in (("nearest", "Near"), ("deg1_k16", "DegOne"), ("deg2_k24", "Poly"), ("mix", "Mix"), ("node", "Enc")):
    for b, bk in ((0, ""), (1, "Body")):
        for sn, sk in (("", ""), ("snap_", "Lev")):
            mac["Rl" + k + sk + bk] = f(RT.means(u, sn + n, b)[0]); mac["Rl" + k + sk + bk + "Nof"] = f(RT.means(u, sn + n, b, nof)[0])
dd = {n: RT.means(u, n, 0)[0] for n in next(iter(u["ex1", "all"].values())) if n.startswith("dd")}
mac["RlDdMin"], mac["RlDdMax"] = f(min(dd.values())), f(max(dd.values()))
ddn = [RT.means(u, n, 0, nof)[0] for n in dd]; mac["RlDdNofMin"], mac["RlDdNofMax"] = f(min(ddn)), f(max(ddn))
CH = [(s, c, m) for s in full for c, m in u[s, "all"].items()]
few = [(s, c, m) for s, c, m in CH if max(m["levels"]) > 0]
mac["RlNfew"] = str(len(few)); mac["RlNfewAlways"] = str(sum(min(m["levels"]) > 0 for _, _, m in few))
mac["RlNworse"] = str(sum(m["snap_mix"]["l1"] > m["mix"]["l1"] + 1e-9 for _, _, m in few))
for n, k in (("direct", "Old"), ("deg2_k24", "Poly"), ("mix", "Mix"), ("snap_deg2_k24", "PolyLev"), ("snap_mix", "MixLev"), ("node", "Enc"), ("snap_node", "EncLev")):
    v = [m[n]["l1"] for s, c, m in CH if c == "fixed"]; mac["RlFix" + k + "Min"], mac["RlFix" + k + "Max"] = f"{min(v):.0f}", f"{max(v):.0f}"
B = [(s, c, u[(s, "own") if (s, "own") in u else (s, "all")][c]) for s, c, _ in CH]
mac["RlBeatPoly"] = str(sum(m["snap_mix"]["l1"] < 0.98 * m["snap_deg2_k24"]["l1"] for _, _, m in B)); mac["RlLosePoly"] = str(sum(m["snap_mix"]["l1"] > 1.02 * m["snap_deg2_k24"]["l1"] for _, _, m in B))
mac["RlBeatOld"] = str(sum(m["snap_mix"]["l1"] < m["direct"]["l1"] for _, _, m in B))
few_set = {(s, c) for s, c, _ in few}; many = [m for s, c, m in B if (s, c) not in few_set]; mac["RlNmany"] = str(len(many))
mac["RlNearNode"] = str(sum(m["snap_mix"]["l1"] <= 1.25 * m["snap_node"]["l1"] + 1e-3 for m in many))
mac["RlFewExact"] = str(sum(max(m["snap_mix"]["l1"], m["snap_node"]["l1"]) < 0.01 for s, c, m in B if (s, c) in few_set))
mac["RlBeatTrue"] = str(sum(x[NEW]["l1"] < x["polytrue_deg2_k24"]["l1"] for x in ch))
for n, k, w in (("direct", "Old", B), ("mix", "Mix", CH), ("snap_mix", "New", B), ("node", "Enc", CH), ("snap_node", "EncLev", CH)):      # Mix: neighbours of all bodies
    mac["RlMedLtwo" + k] = f"{st.median(m[n]['l2'] for _, _, m in w):.1f}"
h1 = "head_deg1_k16"; mac["IntMeanDegOneHead"] = f(st.mean(mean(s, h1, "l1", allc) for s in r)); mac["IntNofDegOneHead"] = f(st.mean(mean(s, h1, "l1", nof) for s in r))
print("few-valued channels", [(s, c, sorted(set(m["levels"])), round(m["mix"]["l1"], 2), round(m["snap_mix"]["l1"], 2)) for s, c, m in few])
print("same body, change over polynomial with both rules", [(s, c, round(m["snap_deg2_k24"]["l1"], 2), round(m["snap_mix"]["l1"], 2)) for s, c, m in B if m["snap_mix"]["l1"] < 0.98 * m["snap_deg2_k24"]["l1"] or m["snap_mix"]["l1"] > 1.02 * m["snap_deg2_k24"]["l1"]])
if len(full) < 7: print("!!! only", full)
with open(os.path.join(HERE, "interp_results.tex"), "w", encoding="utf-8") as o:
    o.write("% written by make_interp_results.py from " + os.path.relpath(h5, HERE).replace("\\", "/") + "\n")
    for k, v in mac.items():
        o.write(f"\\def\\{k}{{{v}}}\n")
print("\n".join(rows)); print({k: v for k, v in mac.items() if k != "IntRows"})
for s in r:
    print(s, {c: (f(m[OLD]["l1"]), f(m[POL]["l1"]), f(m[NEW]["l1"]), f(m["node"]["l1"])) for c, m in r[s].items()})
