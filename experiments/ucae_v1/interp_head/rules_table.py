"""Means over the seven datasets of the untrained read-outs and of the level rule (eval_untrained.py), with a control against result.json.
usage: python rules_table.py  -> prints; import: load() -> {(set, mode): {channel: {read-out: {l1, l2}}}}"""
import json, os, statistics as st
H = os.path.dirname(os.path.abspath(__file__)); U = os.path.join(H, "r_local", "untrained"); SETS = ["ex1", "ex2", "ex5", "ex6", "ex8", "ex9", "ex10"]
NAME = {"deg1_k16": "poly_deg1_k16", "deg2_k24": "poly_deg2_k24", "mix": "head_mix_k24_dir", "direct": "direct", "node": "node", "true_deg2_k24": "polytrue_deg2_k24"}
lab = lambda c: c == "fixed"


def load():
    d = {}
    for s in SETS:
        for m in ("all", "own"):
            p = os.path.join(U, f"{s}_{m}.json")
            if os.path.exists(p):
                d[s, m] = json.load(open(p))[s]
    return d


def control(d):
    """largest difference (in percentage points) to the evaluation of train_head.py / eval_body.py"""
    base = json.load(open(os.path.join(H, "r_local", "h5_all", "result.json"))); w = (0, "")
    for (s, m), r in d.items():
        ref = base[s]
        if m == "own":
            ref = json.load(open(os.path.join(H, "r_local", "h5_all", f"body_{s}_own.json")))[s]
        assert set(ref) == set(r), (s, m, set(ref) ^ set(r))
        for c in r:
            for a, b in NAME.items():
                w = max(w, (abs(r[c][a]["l1"] - ref[c][b]["l1"]), f"{s} {m} {c} {a}"))
    return w


def means(d, f, body, keep=lambda c: True, key="l1"):
    """mean over the sets of the mean over the channels; body: same-body neighbours where the set has several bodies"""
    v = {s: st.mean(m[f][key] for c, m in d[(s, "own") if body and (s, "own") in d else (s, "all")].items() if c not in ("n", "levels") and keep(c)) for s in SETS if (s, "all") in d}
    return st.mean(v.values()), v


if __name__ == "__main__":
    d = load(); print("sets", sorted(d)); print("control, largest difference (points)", control(d))
    fs = [f for f in next(iter(next(iter(d.values())).values())) if f not in ("n", "levels")]
    for keep, t in ((lambda c: True, "all channels"), (lambda c: not lab(c), "without fixed")):
        for body in (False, True):
            print("==", t, "same body" if body else "all nodes")
            for f in fs:
                if body and f.startswith("dd"):
                    continue
                a, v = means(d, f, body, keep); print(f"  {f:18s} {a:7.3f}   " + "  ".join(f"{s} {x:6.2f}" for s, x in v.items()))
