#!/usr/bin/env python3
"""Second round of a node: python combine.py <node> (run_node.sh calls it when the first round is finished).

Reads the scores of the first round and writes arms_<node>_2.txt:
  mix          the winners together            mix_s1      the same with another seed
  mix-<arm>    without one of the winners      mix+<arm>   with a winner that changes the agreed design (ASK), for a decision by hand
The rule was fixed before any result was known:
  total  = geometric mean of the two main scores (at the encoded nodes, half of the nodes hidden), relative to the plain model (its seeds averaged)
  noise  = difference between the seeds of the plain model (log of the total)
  winner = total better by more than 2 % and by more than twice the noise,
           or its own measure at least 20 % better and total not worse than that margin
  Winners are taken best total first; one that excludes an earlier one (CLASH) is left out.
Validation items only. No file is written when there is nothing to combine, or when fewer than two plain models are scored: without the
noise nobody can say which arm wins. Repair the plain model and start the node again, then this step is done.
"""
import math
import os
import sys

import brief

CLASH = [{"fit24", "fit24w"}, {"fit24", "msg2"}, {"fit24", "dbias"}, {"fit24w", "msg2"}, {"fit24w", "dbias"}, {"fit24w", "wide"}, {"fit24", "own"},
         {"fit24w", "own"}, {"fit24", "knn16"}, {"fit24w", "knn16"}, {"muon", "soap"}, {"tagcode", "needed"}]
ASK = {"content", "nologs"}                      # they change what the token holds: not without the user
NEVER = {"code16", "bn8", "per4"}                # other storage or twice the training data: compared, not combined
MOST = 16                                        # arms in the second round


def pick(node, sc, rows, log=print):
    """-> (winners, winners of ASK), best first."""
    base = [a for a, *_ in rows if a.startswith("base")]
    ln = {a: [math.log(sc.of(a, t)) for t in brief.MAIN] for a, *_ in rows}
    tot = {a: sum(v) / len(v) for a, v in ln.items()}
    ref = sum(tot[a] for a in base) / len(base)
    noise = max(tot[a] for a in base) - min(tot[a] for a in base)
    margin = max(0.02, 2 * noise)
    log(f"node {node}: plain model {', '.join(base)}, noise {100 * noise:.1f} %, margin {100 * margin:.1f} %")
    good = []
    for a, _, m in rows:
        if a in base:
            continue
        r, own = tot[a] - ref, None if m == "-" else sc.measure(a, m, base)
        win = r < -margin or own is not None and own < 0.8 and r < margin
        log(f"  {a:10s} total {100 * math.exp(r):6.1f} %  own measure {'  --  ' if own is None else f'{100 * own:6.1f} %'}  {'WINS' if win else ''}")
        if win and a not in NEVER:
            good.append((r, a))
    out = []
    for _, a in sorted(good):
        if a not in ASK and not any({a, q} in CLASH for q in out):
            out.append(a)
    return out, [a for _, a in sorted(good) if a in ASK]


def second(win, ask, args):
    """[(name, arguments)] of the second round. args: {arm: arguments of the first round}."""
    join = lambda names: " ".join(args[a] for a in names)
    rows = [("mix_s1", join(win) + " --seed 1")] if win else []
    if len(win) > 1:                             # with a single winner the mix is the arm itself and already trained
        rows = [("mix", join(win))] + rows + [(f"mix-{a}", join([q for q in win if q != a])) for a in win if len(win) > 2]
    return (rows + [(f"mix+{a}", join(win + [a])) for a in ask if win])[:MOST]


def main(node):
    rows = [r[:3] for r in brief.table() if r[1] == node and r[3] == 1]
    state = {a: brief.text(f"status/{a}.state").strip() for a, *_ in rows}
    if any(s != "done" and not s.startswith("FAILED") for s in state.values()):
        raise SystemExit(f"node {node}: the first round is not finished")
    sc = brief.Scores([r[0] for r in rows if state[r[0]] == "done"])
    rows = [r for r in rows if state[r[0]] == "done" and None not in [sc.of(r[0], t) for t in brief.MAIN]]
    if sum(a.startswith("base") for a, *_ in rows) < 2:
        raise SystemExit(f"node {node}: fewer than two plain models are scored, so there is no second round yet; start the node again")
    win, ask = pick(node, sc, rows)
    lines = [ln.split() for ln in brief.text("arms.txt").splitlines() if ln.strip() and not ln.startswith("#")]
    new = second(win, ask, {w[0]: " ".join(w[3:]) for w in lines})
    print(f"winners: {' '.join(win) or 'none'}" + (f"; to be decided by hand: {' '.join(ask)}" if ask else ""))
    if new:
        p = os.path.join(brief.HERE, f"arms_{node}_2.txt")
        with open(p + ".tmp", "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# second round of node {node}, written by combine.py\n# winners: {' '.join(win + [a + '?' for a in ask])}\n")
            f.writelines(f"{a}_{node} {node} - {g}\n" for a, g in new)
        os.replace(p + ".tmp", p)


if __name__ == "__main__":
    main(sys.argv[1])
