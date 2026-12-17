"""Saved rollouts of range prompts: do the pitches move with the requested range?

  python bench/rl/rollout_check_range.py bench/rl/runs/RUN [--stop 30]

Each saved sample is cut at --stop seconds. Per saved step, over samples that pass the benchmark gate:
  own / other   share of notes inside the prompt's own range / inside the ranges of the other prompts of the step
  pass          samples with every note inside the own range / inside another prompt's range
  r low, r high correlation over samples of the lowest (5th percentile) and highest (95th percentile) pitch with
                the requested low and high note. 0 = the output ignores the range.
  above, below  share of notes above the requested top / below the requested bottom
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v0"))
import reward as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--stop", type=float, default=30)
    a = ap.parse_args()
    print(f"== {a.run}: saved samples cut at {a.stop:g} s")
    print(f"{'step':>5s} {'n':>4s} {'own':>7s} {'other':>7s} {'pass own':>9s} {'other':>7s} {'r low':>7s} {'r high':>7s} {'above':>7s} {'below':>7s} "
          f"{'p5':>5s} {'p95':>5s}")
    for path in sorted(glob.glob(f"{a.run}/step_*.jsonl")):
        rows = [json.loads(x) for x in open(path, encoding="utf-8")]
        S = []
        for r in rows:
            if "range" not in r["params"]:
                continue
            tk = r["tokens"][:R.stop_index(r["tokens"], a.stop)[0]]
            if not R.score(tk, {"params": r["params"], "window_s": None})["gate"]:
                continue
            p = np.array([n.pitch for ns in R.parse_parts(tk).values() for n in ns])
            lo, hi = R.v1.parse_pitch(r["params"]["range"]["low"]), R.v1.parse_pitch(r["params"]["range"]["high"])
            S.append((p, lo, hi, r["id"]))
        if not S:
            continue
        rngs = {i: (lo, hi) for _, lo, hi, i in S}
        own = [np.mean((p >= lo) & (p <= hi)) for p, lo, hi, _ in S]
        oth = [np.mean([np.mean((p >= l2) & (p <= h2)) for j, (l2, h2) in rngs.items() if j != i]) for p, _, _, i in S]
        pown = [np.all((p >= lo) & (p <= hi)) for p, lo, hi, _ in S]
        poth = [np.mean([np.all((p >= l2) & (p <= h2)) for j, (l2, h2) in rngs.items() if j != i]) for p, _, _, i in S]
        p5, p95 = [np.percentile(p, 5) for p, *_ in S], [np.percentile(p, 95) for p, *_ in S]
        los, his = [lo for _, lo, _, _ in S], [hi for _, _, hi, _ in S]
        print(f"{int(Path(path).stem.split('_')[1]):5d} {len(S):4d} {100 * np.mean(own):6.1f}% {100 * np.mean(oth):6.1f}% "
              f"{100 * np.mean(pown):8.1f}% {100 * np.mean(poth):6.1f}% {np.corrcoef(p5, los)[0, 1]:+7.2f} {np.corrcoef(p95, his)[0, 1]:+7.2f} "
              f"{100 * np.mean([np.mean(p > hi) for p, _, hi, _ in S]):6.1f}% {100 * np.mean([np.mean(p < lo) for p, lo, _, _ in S]):6.1f}% "
              f"{np.mean(p5):5.1f} {np.mean(p95):5.1f}")


if __name__ == "__main__":
    main()
