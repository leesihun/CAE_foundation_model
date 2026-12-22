"""Table and macros: fewer encoded nodes and hidden regions (Section sec:heldout).
python make_share_results.py <dir with the results of eval_share.py> [--draft]   -> share_results.tex
Reads <dir>/<set>.json for the nine sets: {set: {setting: {channel: {read-out: {l1, med}, n: items}}}}.
All nine files must be there and hold the read-outs lim_* (level rule for few-valued channels, range limit for the others). With --draft
missing sets are skipped, a missing lim_* falls back to snap_*, and nothing is written."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
D, DRAFT = sys.argv[1], "--draft" in sys.argv
STRUCT = ("ex1", "ex2", "ex5", "ex6", "ex8", "ex9", "ex10"); BENCH = (("olbc_lin", "Benchmark, linear"), ("olbc_rub", "Benchmark, rubber"))
SET = ("rand50", "rand25", "rand10", "rand05", "hole10", "hole25"); MAC = dict(zip(SET, ("RandA", "RandB", "RandC", "RandD", "HoleA", "HoleB")))
READ = (("direct", "Direct", "Node decoder, queried directly"), ("nearest", "Near", "Value of the nearest encoded node"), ("lim_deg2", "Poly", "Degree~2, with rules"),
        ("mix", "MixNo", "Interpolating decoder, without rules"), ("lim_mix", "Mix", "Interpolating decoder, with rules"),
        ("true_deg2", "True", "Degree~2 of the true values, without rules"), ("node", "Enc", "Node decoder at the encoded nodes"))
f = lambda x: f"{x:.2f}" if x < 9.995 else f"{x:.1f}" if x < 99.95 else f"{x:.0f}"

R, N, CH, fell = {}, {}, {}, set()
for s in STRUCT + tuple(b[0] for b in BENCH):
    p = os.path.join(D, s + ".json")
    if not os.path.exists(p):
        assert DRAFT, f"missing {p}"
        print("!!! missing", s); continue
    r = json.load(open(p))[s]; assert DRAFT or set(SET) <= set(r), (s, sorted(r))
    R[s] = {}
    use = set.intersection(*(set(r[g]) for g in SET if g in r))      # a channel can drop out when few encoded nodes carry it: only channels present in every setting
    out = {g: sorted(set(r[g]) - use) for g in SET if g in r and set(r[g]) - use}
    if out: print("left out in", s, out)
    for g in [g for g in SET if g in r]:
        def val(v, k):
            if k not in v:
                assert DRAFT and k.startswith("lim_"), (s, g, k)
                fell.add(s); k = k.replace("lim_", "snap_")
            return v[k]["l1"]
        R[s][g] = {k: sum(val(r[g][c], k) for c in sorted(use)) / len(use) for k, _, _ in READ}
    N[s] = max(v["n"] for v in r["rand50"].values()); CH[s] = len(use)
if fell: print("!!! lim_* missing, snap_* shown for", sorted(fell))
have = [s for s in STRUCT if s in R]
row = lambda name, a: name + " & " + " & ".join(a) + r" \\"
body = [row(s, [str(N[s])] + [f(R[s][g]["lim_mix"]) if g in R[s] else "--" for g in SET]) for s in have]
body += [r"\midrule"] + [row(t, [str(N[s])] + [f(R[s][g]["lim_mix"]) if g in R[s] else "--" for g in SET]) for s, t in BENCH if s in R]
mean = {k: {g: sum(R[s][g][k] for s in have if g in R[s]) / max(1, sum(g in R[s] for s in have)) for g in SET} for k, _, _ in READ}
avg = [row(t, [""] + [f(mean[k][g]) for g in SET]) for k, _, t in READ]
mac = {"ShRows": "\n".join(body), "ShMeans": "\n".join(avg)}
for k, n, _ in READ:
    for g in SET:
        mac["Sh" + n + MAC[g]] = f(mean[k][g])
for s, sn in (("olbc_lin", "L"), ("olbc_rub", "R")):
    for k, n, _ in READ:
        for g in SET:
            if s in R and g in R[s]: mac["ShB" + sn + n + MAC[g]] = f(R[s][g][k])
print("channels used", CH); print("\n".join(body)); print("--- means over", len(have), "structural datasets"); print("\n".join(avg))
if DRAFT:
    print("draft: share_results.tex not written")
else:
    with open(os.path.join(HERE, "share_results.tex"), "w", encoding="utf-8") as h:
        h.write("% written by make_share_results.py\n" + "".join(f"\\def\\{k}{{{v}}}\n" for k, v in mac.items()))
