"""Plan which constraint types each row of an SFT set states, so that the set has the benchmark's proportions.

  python bench/sft/combo_plan.py COUNTS.json --out PLAN.json [--report REPORT.txt] [--caption-only 0.10] [--margin 0.999]

COUNTS.json comes from combo_counts.py, run on a set built without a plan: its rows are every clip the builder can
use, with the types that are true for each. The benchmark has the same number of items for each of the 15
combinations of constraint types (4 : 6 : 4 : 1 for one to four types), a polyphony limit of 1 in a third of the
items that state polyphony without intervals, and never a limit of 1 together with intervals (prompts.sample_params).
The plan is the largest set with those proportions: N rows per combination, where a row can state a combination
only if every type in it is true for the row. The other rows are left out, apart from a share of caption-only rows.

A row's class is (true types, whether its polyphony limit is 1, types it must state). Top-line rows must state
polyphony; a range-cut row at a length of its own must state its range. The plan gives each class a probability
for every combination it can state, for a caption-only row and for being left out. Among the plans that reach the
proportions it is the one that spreads each class most evenly over what it can state (iterative proportional
fitting from an even start), so that which clips go with which prompt depends on the quotas and on nothing else.
build_sft.py --combo-plan draws one outcome per row, so the built set has the proportions up to sampling noise.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "v0"))
import prompts as P  # noqa: E402

LENGTHS = (192, 384, 768, 1536, 2046)
CAPTION, DROP = "caption", "drop"


def class_key(true, limit, forced):
    """true: the types that hold; limit: the tightest polyphony limit that holds, or None; forced: types to state."""
    return "|".join(["+".join(f for f in P.FAMILIES if f in true), "one" if limit == 1 else "",
                     "+".join(f for f in P.FAMILIES if f in forced)])


def can_state(true, one, forced, combo):
    """Whether a row may state this combination: its types are true, the forced ones are in it, and a limit of 1
    does not come with intervals (the benchmark never draws that pair)."""
    return set(forced) <= set(combo) <= set(true) and not (one and "polyphony" in combo and "intervals" in combo)


def draw(probs, rng):
    """One outcome for a row from its class's [[name, probability], ...]: a list of types, [] for a caption-only
    row, or None when the row is left out (also for a class the plan does not know)."""
    name, x = DROP, rng.random()
    for name, p in probs or []:
        x -= p
        if x < 0:
            break
    return None if name == DROP else [] if name == CAPTION else name.split("+")


# --- the plan -----------------------------------------------------------------

def columns():
    """The benchmark's cells: (combination, limit part or None, share of the combination's N)."""
    cols = []
    for combo in P.COMBOS:
        limits = [m for m in P.POLYPHONY_LIMITS if m > 1 or "intervals" not in combo]
        if "polyphony" in combo and 1 in limits:
            cols += [(combo, "one", 1 / len(limits)), (combo, "more", 1 - 1 / len(limits))]
        else:
            cols.append((combo, None, 1.0))
    return cols


def fits(cls, col):
    true, one, forced = cls
    combo, part, _ = col
    return can_state(true, one, forced, combo) and (part is None or (part == "one") == one)


def max_n(classes, counts, cols):
    """The largest N with N * share rows in every cell, each row used at most once (a linear program)."""
    from scipy.optimize import linprog
    cells = [(i, j) for i, c in enumerate(classes) for j, col in enumerate(cols) if fits(c, col)]
    a_ub, a_eq = np.zeros((len(classes), len(cells) + 1)), np.zeros((len(cols), len(cells) + 1))
    for k, (i, j) in enumerate(cells):
        a_ub[i, k] = a_eq[j, k] = 1
    a_eq[:, -1] = [-w for _, _, w in cols]
    cost = np.zeros(len(cells) + 1)
    cost[-1] = -1
    res = linprog(cost, A_ub=a_ub, b_ub=counts, A_eq=a_eq, b_eq=np.zeros(len(cols)), bounds=(0, None), method="highs")
    assert res.status == 0, res.message
    return float(res.x[-1])


def spread(classes, counts, cols, quotas, iters=200000, tol=1e-7):
    """Rows of each class per column, with the given column totals and every class used up; the most even such table.
    The columns are the benchmark's cells, then caption-only rows, then rows left out."""
    allowed = np.array([[fits(c, col) for col in cols] + [not c[2], True] for c in classes], float)
    counts = np.asarray(counts, float)
    use = quotas > 0
    x = allowed * (counts / allowed.sum(1))[:, None]
    x[:, ~use] = 0
    for it in range(iters):
        x[:, use] *= (quotas[use] / x[:, use].sum(0))[None, :]
        x *= (counts / x.sum(1))[:, None]
        err = np.abs(x[:, use].sum(0) / quotas[use] - 1).max()
        if err < tol:
            return x, it + 1, err
    return x, iters, err


def band(length):
    return max([0] + [n for n in LENGTHS if n <= length])


def load(path, lengths=LENGTHS):
    """[(class, {(length, stated): rows})] from a combo_counts.py file."""
    by = defaultdict(Counter)
    for e in json.load(open(path))["classes"]:
        true = tuple(e["true"].split("+")) if e["true"] else ()
        forced = (("polyphony",) if e["edit"] else ()) + (("range",) if e["cut"] and e["length"] not in lengths else ())
        by[(true, e["limit"] == 1, forced)][(e["length"], e["stated"])] += e["n"]
    return sorted(by.items(), key=lambda kv: class_key(*kv[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("counts")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report")
    ap.add_argument("--caption-only", type=float, default=0.10, help="caption-only rows as a share of the planned set")
    ap.add_argument("--margin", type=float, default=0.999, help="N as a share of the largest possible N")
    a = ap.parse_args()
    data = load(a.counts)
    classes = [c for c, _ in data]
    counts = np.array([sum(d.values()) for _, d in data], float)
    total = counts.sum()
    cols = columns()
    best = max_n(classes, counts, cols)
    n = int(a.margin * best)
    constrained = n * len(P.COMBOS)
    caption = round(constrained * a.caption_only / (1 - a.caption_only))
    quotas = np.array([n * w for _, _, w in cols] + [caption, total - constrained - caption])
    assert quotas[-1] >= 0, "not enough rows left for the caption-only share"
    x, iters, err = spread(classes, counts, cols, quotas)
    assert err < 1e-5, f"the fitting did not settle (error {err:.2g}); lower --margin"

    names = [P.combo_name(c) for c, _, _ in cols] + [CAPTION, DROP]
    plan = {}
    for i, c in enumerate(classes):
        probs = Counter()
        for j, name in enumerate(names):
            if x[i, j] > 0:
                probs[name] += x[i, j] / counts[i]
        plan[class_key(*c)] = [[name, round(p, 9)] for name, p in sorted(probs.items(), key=lambda kv: names.index(kv[0]))]

    lines = []
    p = lines.append
    stated = Counter()
    for _, d in data:
        for (_, s), v in d.items():
            stated[s] += v
    planned = Counter()
    for j, name in enumerate(names):
        planned[name] += x[:, j].sum()
    p(f"{Path(a.counts).name}: {total:.0f} rows that can be used")
    p(f"largest N with the benchmark's proportions: {best:,.0f} rows per combination; planned N = {n:,} ({a.margin:g} of it)")
    p(f"planned set: {constrained:,} rows with constraints + {caption:,} caption-only rows = {constrained + caption:,};"
      f" {quotas[-1]:,.0f} rows left out")

    p("\nWhat limits N: rows for which the types hold, over the combinations that state them all")
    bounds = []
    for k in range(1, 5):
        for sub in P.COMBOS:
            if len(sub) != k:
                continue
            have = sum(v for c, v in zip(classes, counts) if set(sub) <= set(c[0]))
            need = sum(set(sub) <= set(combo) for combo in P.COMBOS)
            bounds.append((have / need, P.combo_name(sub), have, need))
    for b, name, have, need in sorted(bounds)[:6]:
        p(f"  {name:32s} true for {have:9,.0f} rows, stated by {need} of 15 combinations -> N <= {b:9,.0f}")

    p("\nRows by combination: now (every subset of the true types equally likely) and planned")
    p(f"  {'':32s} {'now':>9s} {'share':>7s}   {'planned':>9s} {'share':>7s}")
    con_now = total - stated[""]
    for combo in P.COMBOS:
        name = P.combo_name(combo)
        p(f"  {name:32s} {stated[name]:9,d} {100 * stated[name] / con_now:6.1f}%   {planned[name]:9,.0f} {100 * planned[name] / constrained:6.1f}%")
    p(f"  {'caption only':32s} {stated['']:9,d} {'':7s}   {planned[CAPTION]:9,.0f}")
    p("  shares are of the rows with constraints.")
    p("\nRows by number of constraint types")
    for k in range(1, 5):
        now = sum(v for s, v in stated.items() if s and len(s.split("+")) == k)
        pl = sum(planned[P.combo_name(c)] for c in P.COMBOS if len(c) == k)
        p(f"  {k} types: now {now:9,d} ({100 * now / con_now:5.1f}%)   planned {pl:9,.0f} ({100 * pl / constrained:5.1f}%)"
          f"   benchmark {100 * sum(len(c) == k for c in P.COMBOS) / len(P.COMBOS):5.1f}%")
    p("\nRows that state each type")
    for f in P.FAMILIES:
        now = sum(v for s, v in stated.items() if f in s.split("+"))
        pl = sum(planned[P.combo_name(c)] for c in P.COMBOS if f in c)
        true = sum(v for c, v in zip(classes, counts) if f in c[0])
        p(f"  {f:10s} true for {true:9,.0f}   now {now:9,d} ({100 * now / con_now:5.1f}%)   planned {pl:9,.0f} ({100 * pl / constrained:5.1f}%)")
    one = sum(x[i, j] for i, c in enumerate(classes) for j, col in enumerate(cols) if c[1] and "polyphony" in col[0])
    p(f"  polyphony limit 1: planned {one:,.0f} rows ({100 * one / constrained:.1f}% of the rows with constraints; benchmark "
      f"{100 * sum(w for c, part, w in cols if part == 'one') / len(P.COMBOS):.1f}%)")

    p("\nPlanned rows by length and number of constraint types (range-cut rows count under the length below them)")
    p(f"  {'tokens':>8s} {'usable':>9s} {'planned':>9s} " + " ".join(f"{str(k) + ' types':>9s}" for k in (1, 2, 3, 4)) + f" {'caption':>9s}")
    by_len = defaultdict(lambda: np.zeros(7))
    for i, (_, d) in enumerate(data):
        ks = np.zeros(5)
        for j, name in enumerate(names[:-1]):
            ks[0 if name == CAPTION else len(name.split("+"))] += x[i, j] / counts[i]
        for (length, _), v in d.items():
            by_len[band(length)] += np.concatenate([[v, v * ks.sum()], v * ks])
    tok_all = tok_plan = 0
    for b in sorted(by_len):
        v = by_len[b]
        p(f"  {('under ' + str(LENGTHS[0])) if not b else b:>8} {v[0]:9,.0f} {v[1]:9,.0f} " + " ".join(f"{t:9,.0f}" for t in v[3:]) + f" {v[2]:9,.0f}")
    for i, (_, d) in enumerate(data):
        keep = 1 - x[i, -1] / counts[i]
        for (length, _), v in d.items():
            tok_all += v * length
            tok_plan += v * length * keep
    p(f"  music tokens: {tok_all / 1e6:,.0f} million usable, {tok_plan / 1e6:,.0f} million planned")

    per_len = 0
    for b in sorted(by_len):
        sub = [sum(v for (length, _), v in d.items() if band(length) == b) for _, d in data]
        per_len += len(P.COMBOS) * int(max_n(classes, np.array(sub, float), cols))
    p(f"\nFor comparison, the same proportions inside every length: {per_len:,} rows with constraints")
    p(f"fitting: {iters} rounds, largest error of a cell {err:.1e}; {len(classes)} classes")
    text = "\n".join(lines)
    print(text)
    if a.report:
        Path(a.report).write_text(text + "\n", encoding="utf-8")
    Path(a.out).write_text(json.dumps({"counts": a.counts, "n_max": best, "n": n, "caption_only": a.caption_only,
                                       "margin": a.margin, "rows_planned": constrained + caption, "classes": plan}, indent=1))
    print(f"wrote the plan for {len(plan)} classes to {a.out}")


if __name__ == "__main__":
    main()
