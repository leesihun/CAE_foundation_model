#!/usr/bin/env python3
"""Improvement arms of the UCAE encoder-decoder: what every arm is doing, its scores, and the lines to type back.

    python brief.py            both nodes, as far as their runs/ folder is visible here
    python brief.py -v         also every dataset of every arm

Lines to type back; 135d = datasets in training, steps; the others one number per arm in the order of arms.txt:
  135n  score at the encoded nodes x 1000        135h  score with half of the nodes hidden x 1000
  135x  the measure an arm was made for (third word of its line in arms.txt), in percent of the plain model on the same node
  135w  what won on this node (combine.py); 135N, 135H, 135X are the same three lines for the second round
Score of an arm = rel-L1 % on the validation items (the same items for all arms), geometric mean over the datasets with the five data types
weighted equally. Reads only; standard library only.
"""
import glob
import json
import math
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = ("nodes", "off50")


def text(p):
    try:
        with open(os.path.join(HERE, p), encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def table():
    """[(arm, node, measure, round)] in the order of arms.txt, then the arms of the second round (arms_<node>_2.txt, combine.py).
    measure: where the arm should win, <pass>[:<number>][/<pass of the plain model>], e.g. off90, nodes:relL2, rate16x8/nodes;
    '-': the two main passes only."""
    files = [("arms.txt", 1)] + [(os.path.basename(p), 2) for p in sorted(glob.glob(os.path.join(HERE, "arms_*_2.txt")))]
    return [(*ln.split()[:3], k) for f, k in files for ln in text(f).splitlines() if ln.strip() and not ln.startswith("#")]


def pass_of(name):
    """Short name of a scoring pass: 'val_n48' -> 'nodes', 'val_off50_n48' -> 'off50', 'val_n24_unk_q16384' -> 'unk'."""
    return "_".join(w for w in name.split("_")[1:] if not re.fullmatch(r"[nqs]\d+", w)) or "nodes"


def results(arm):
    """{(pass, dataset): result} of the last weights."""
    out = {}
    for p in glob.glob(os.path.join(HERE, "runs", arm, "model", "val*__*.json")):
        try:
            rows = json.loads(text(p))
        except ValueError:                                                       # cut off by a power failure: counts as not scored
            print(f"damaged result file, delete it and status/{arm}.state, then start again: {p}")
            continue
        for n, r in rows.items():
            out[pass_of(os.path.basename(p).split("__")[0]), n] = r
    return out


class Scores:
    """Scores of the finished arms. A dataset without a value in every arm (a pass that leaves only its static channel) is left out;
    a value that is not finite in some arms only is a failed reconstruction and counts as 1000 %."""
    def __init__(self, arms):
        self.res = {a: results(a) for a in arms}
        self.sets = sorted(set.intersection(*[{n for _, n in r} for r in self.res.values() if r] or [set()]))
        self.passes = {t for r in self.res.values() for t, _ in r}

    def one(self, arm, t, n, what="relL1"):
        r = self.res[arm].get((t, n))
        return None if r is None else r["input"]["mean_" + what]

    def of(self, arm, t, what="relL1"):
        """Geometric mean over the datasets, every data type with the same weight; None: this pass is not complete."""
        by = {}
        for n in self.sets:
            v = self.one(arm, t, n, what)
            if v is None:
                return None
            if any(q is not None and math.isfinite(q) for q in (self.one(a, t, n, what) for a in self.res)):
                by.setdefault(self.res[arm][t, n]["type"], []).append(math.log(min(max(v, 1e-9), 1e3) if math.isfinite(v) else 1e3))
        return math.exp(sum(sum(v) / len(v) for v in by.values()) / len(by)) if by else None

    def measure(self, arm, m, bases):
        """An arm's own measure relative to the plain model (geometric mean of its seeds), 1 = equal; None: not complete."""
        m, _, ref = m.partition("/")
        t, _, what = m.partition(":")
        a, b = self.of(arm, t, what or "relL1"), [self.of(q, ref or t, what or "relL1") for q in bases]
        return None if a is None or not b or None in b else a / math.exp(sum(map(math.log, b)) / len(b))


def progress(arm):
    st = text(f"status/{arm}.state").strip() or "not started"
    steps = re.findall(r"^step (\d+) .* (\d+)s \(data", text(f"runs/{arm}/log.txt"), re.M)
    if steps and st.startswith("trains"):
        total = json.loads(text(f"runs/{arm}/args.json") or "{}").get("steps", 0)
        s, t = int(steps[-1][0]), int(steps[-1][1])
        first = next((int(a) for a, b in reversed(steps) if int(b) > t), 0)          # the clock starts at 0 when a run is resumed
        rate = t / max(s - first, 1)
        st += f", step {s}/{total}, {rate:.3f} s/step, {max(total - s, 0) * rate / 3600:.1f} h left"
    if st.startswith(("trains", "is scored")):
        files = [os.path.join(HERE, p) for p in (f"runs/{arm}/log.txt", f"logs/{arm}.train.out", f"logs/{arm}.eval.out", f"status/{arm}.state")]
        old = time.time() - max(os.path.getmtime(p) for p in files if os.path.exists(p))
        if old > 3600:
            st += f"  NOTHING WRITTEN FOR {old / 3600:.1f} h"
    return st


def main(verbose):
    arms = table()
    state = {a: text(f"status/{a}.state").strip() for a, *_ in arms}
    print(f"{'arm':16s} {'node':4s} state")
    for a, n, *_ in arms:
        print(f"{a:16s} {n:4s} {progress(a)}")
    done = [a for a, *_ in arms if state[a] == "done"]
    sc = Scores(done)
    passes = [t for t in MAIN if t in sc.passes] + sorted(sc.passes - set(MAIN))
    show = lambda v, w: f"{'--' if v is None else format(v, '.3f'):>{w}s}"
    if done:
        print(f"\nrel-L1 %, geometric mean over {len(sc.sets)} datasets, validation items, stored scale")
        for part in [passes[i:i + 9] for i in range(0, len(passes), 9)]:
            print(f"{'arm':16s}" + "".join(f"{t:>10s}" for t in part))
            for a in done:
                print(f"{a:16s}" + "".join(show(sc.of(a, t), 10) for t in part))
        if verbose:
            for t in passes:
                print(f"\n{t}\n{'':22s}" + "".join(f"{a[:10]:>11s}" for a in done))
                for n in sc.sets:
                    print(f"{n:22s}" + "".join(show(sc.one(a, t, n), 11) for a in done))
    print("\n==== TYPE THIS BACK ====")
    for node in sorted({r[1] for r in arms}):
        base = [a for a, n, _, k in arms if n == node and k == 1 and a.startswith("base") and a in done]
        run = [json.loads(t) for t in (text(f"runs/{a}/args.json") for a, n, *_ in arms if n == node) if t]
        if run:
            seen = sorted({(sum(len(v) for v in r["train"].values()), r["steps"]) for r in run})       # one pair, else something is wrong
            print(f"{node}d " + " / ".join(f"{s} {t}" for s, t in seen))
        for k in (1, 2):
            mine = [(a, m) for a, n, m, r in arms if n == node and r == k]
            if not any(state[a] for a, _ in mine):
                continue                                                         # not started, or the other node: its files are not here
            if k == 2:
                w = re.search(r"^# winners: (.*)$", text(f"arms_{node}_2.txt"), re.M)
                print(f"{node}w {w[1] if w else '?'}")
            for short, tag in (("n", "nodes"), ("h", "off50"), ("x", None)):
                cols, tot = [], 0
                for a, m in mine:
                    v = None if a not in done else sc.of(a, tag) if tag else None if m == "-" else sc.measure(a, m, base)
                    if state[a].startswith("FAILED"):
                        cols.append("F" + state[a].split()[1][0])                # Ft = training failed, Fs = scoring failed
                    elif not tag and m == "-":
                        cols.append(".")                                         # no measure of its own
                    elif v is None:
                        cols.append("-")                                         # not finished
                    else:
                        cols.append(str(round(v * (1000 if tag else 100))))
                        tot += int(cols[-1])
                if set(cols) != {"."}:                                           # the last number shows a typing mistake
                    print(f"{node}{short if k == 1 else short.upper()} " + " ".join(cols) + f" ={tot % 97}")
    print("==== END ====")


if __name__ == "__main__":
    main("-v" in sys.argv[1:])
