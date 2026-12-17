"""Benchmark v3: does a model's output move with the requested per-instrument range?

  python bench/v3/range_respond.py --outputs "bench/oscar/outputs/RUN/out_*.jsonl" --tag NAME [--stop 20]

The pass rate alone cannot tell following a range from playing narrowly, so this looks at each restricted
instrument that plays (at least 8 notes) in the sample cut at --stop seconds:
  met / other    its range met / a range of the same instrument and kind from another item met
  share / other  mean share of its notes inside the requested range / inside the other range
  r low          correlation of the requested low bound with the part's lowest pitch (windows and floors)
  r high         correlation of the requested high bound with the part's highest pitch (windows and ceilings)
Both correlations are taken relative to the instrument's mean, so a bass being lower than a piano does not
count. Rows are split by wording: numbers 0-2 are in the fine-tuning sets, number 3 is held out for the benchmark.
A model that follows the request has met well above other and clearly positive correlations.
Writes bench/v3/results/<tag>_range_respond.txt.
"""

import argparse
import glob
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v0"))
import reward as R  # noqa: E402

HELD_OUT = 3


def corr(triples):
    """Correlation of (bound, observed pitch, instrument) triples, each side relative to its instrument's mean."""
    by = defaultdict(list)
    for x, y, inst in triples:
        by[inst].append((x, y))
    xs, ys = [], []
    for lst in by.values():
        a = np.array(lst, float)
        xs += list(a[:, 0] - a[:, 0].mean())
        ys += list(a[:, 1] - a[:, 1].mean())
    x, y = np.array(xs), np.array(ys)
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and x.std() > 0 and y.std() > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", required=True)
    ap.add_argument("--items", default=str(HERE / "main_range.jsonl"))
    ap.add_argument("--stop", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag")
    a = ap.parse_args()
    items = {it["id"]: it for it in R.load_jsonl(a.items) if "parts" in it["params"].get("range", {})}
    outputs = [o for pat in a.outputs for p in sorted(glob.glob(pat)) for o in R.load_jsonl(p) if o["id"] in items]
    rng = random.Random(a.seed)
    pool = defaultdict(list)
    for it in items.values():
        for p in it["params"]["range"]["parts"]:
            pool[(p["instrument"], p["kind"])].append(p)

    rows = defaultdict(list)   # (wording, kind) -> None (does not play) or (met, other, share, other share, low, lowest, high, highest, instrument)
    gate_fail = 0
    for o in outputs:
        it = items[o["id"]]
        v = it["params"]["range"]
        tk = o["tokens"][:R.stop_index(o["tokens"], a.stop)[0]]
        if not R.score(tk, {"params": {"range": v}, "window_s": None})["gate"]:
            gate_fail += 1
            continue
        parts = R.parse_parts(tk)
        group = "held out" if it["templates"]["range"] == HELD_OUT else "seen"
        for p in v["parts"]:
            pitches = [n.pitch for prog in p["programs"] for n in parts.get(prog, ())]
            if len(pitches) < R.MIN_INSTRUMENT_NOTES:
                row = None
            else:
                q = rng.choice(pool[(p["instrument"], p["kind"])])
                own, oth = R.check_range_instrument(parts, p), R.check_range_instrument(parts, q)
                row = (own[0], oth[0], own[1], oth[1], R.v1.parse_pitch(p["low"]) if p.get("low") else None, min(pitches),
                       R.v1.parse_pitch(p["high"]) if p.get("high") else None, max(pitches), p["instrument"])
            for g in (group, "all"):
                rows[(g, p["kind"])].append(row)

    lines = [f"{a.tag or a.outputs[0]}: {len(outputs)} samples cut at {a.stop:g} s ({gate_fail} fail the gate and are left out). "
             "Rates are over the parts whose instrument plays.",
             "",
             f"{'wording':9s} {'kind':8s} {'parts':>6s} {'play':>6s}   {'met':>6s} / {'other':>6s}   {'share':>6s} / {'other':>6s}   {'r low':>6s}  {'r high':>6s}"]
    for g in ("seen", "held out", "all"):
        for kind in ("window", "floor", "ceiling", "any"):
            rs = [r for (gg, k), lst in rows.items() if gg == g and kind in ("any", k) for r in lst]
            pl = [r for r in rs if r is not None]
            if not pl:
                continue
            rl = corr([(r[4], r[5], r[8]) for r in pl if r[4] is not None])
            rh = corr([(r[6], r[7], r[8]) for r in pl if r[6] is not None])
            lines.append(f"{g:9s} {kind:8s} {len(rs):6d} {100 * len(pl) / len(rs):5.1f}%   "
                         f"{100 * np.mean([r[0] for r in pl]):5.1f}% / {100 * np.mean([r[1] for r in pl]):5.1f}%   "
                         f"{100 * np.mean([r[2] for r in pl]):5.1f}% / {100 * np.mean([r[3] for r in pl]):5.1f}%   {rl:6.3f}  {rh:6.3f}")
    text = "\n".join(lines)
    print(text)
    if a.tag:
        out = HERE / "results"
        out.mkdir(exist_ok=True)
        (out / f"{a.tag}_range_respond.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
