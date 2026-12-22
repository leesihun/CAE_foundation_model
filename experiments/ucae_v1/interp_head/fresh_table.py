"""The two rules on validation items they were not chosen on (eval_untrained.py ... fresh) next to the items used before. ex1 has one validation item
only and is left out on both sides.
usage: python fresh_table.py [folder of the fresh results, default r_local/fresh]"""
import json, os, statistics as st, sys
H = os.path.dirname(os.path.abspath(__file__)); SETS = ["ex2", "ex5", "ex6", "ex8", "ex9", "ex10"]
OLD = os.path.join(H, "r_local", "untrained"); NEW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(H, "r_local", "fresh")
COLS = [("direct", "direct", 0), ("deg2", "deg2_k24", 0), ("network", "mix", 0), ("deg2+rules", "snap_deg2_k24", 1), ("network+rules", "snap_mix", 1),
        ("true deg2", "true_deg2_k24", 0), ("encoded", "node", 0), ("encoded+levels", "snap_node", 0)]


def load(folder):
    d = {}
    for s in SETS:
        for m in ("all", "own"):
            p = os.path.join(folder, f"{s}_{m}.json")
            if os.path.exists(p):
                d[s, m] = json.load(open(p))[s]
    return d


def rows(d, s, body):
    return {c: v for c, v in d[(s, "own") if body and (s, "own") in d else (s, "all")].items()}


def table(d, key, keep=lambda c: True):
    return {n: {s: st.mean(v[f][key] for c, v in rows(d, s, b).items() if keep(c)) for s in SETS if (s, "all") in d} for n, f, b in COLS}


if __name__ == "__main__":
    o, n = load(OLD), load(NEW); print("fresh results:", sorted(n))
    c = os.path.join(NEW, "control_ex8_all.json")
    if os.path.exists(c):
        c = json.load(open(c))["ex8"]; print("control, ex8 with the old items: largest difference",
                                             max(abs(c[k][f]["l1"] - o["ex8", "all"][k][f]["l1"]) for k in c for f in c[k] if f not in ("n", "levels")), "points")
    for key in ("l1", "l2"):
        for keep, t in ((lambda c: True, "all channels"), (lambda c: c != "fixed", "without fixed")):
            print(f"== rel-{key.upper()} %, {t}: items used before | fresh items")
            a, b = table(o, key, keep), table(n, key, keep)
            for m in a:
                same = [s for s in a[m] if s in b[m]]
                if same:
                    print(f"  {m:15s} mean {st.mean(a[m][s] for s in same):6.2f} | {st.mean(b[m][s] for s in same):6.2f}   " + "  ".join(f"{s} {a[m][s]:.2f}|{b[m][s]:.2f}" for s in same))
    better = worse = tot = 0; bad = []
    for s in SETS:
        if (s, "all") in n:
            for c, v in rows(n, s, 1).items():
                r = v["snap_mix"]["l1"] / rows(n, s, 0)[c]["direct"]["l1"]; q = v["snap_mix"]["l1"] / v["snap_deg2_k24"]["l1"] if v["snap_deg2_k24"]["l1"] else 1; tot += 1
                better += r < 1; worse += q > 1.02
                if r >= 1 or q > 1.02:
                    bad.append((s, c, round(r, 3), round(q, 3)))
    print(f"fresh items: network with both rules better than the node decoder in {better} of {tot} channels; worse than the plain fit with rules by more than 2 % in {worse}", bad)
