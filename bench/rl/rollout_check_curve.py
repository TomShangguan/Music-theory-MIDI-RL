"""Saved rollouts scored as the benchmark's by_time.py scores outputs (no RL guards), at stops past the trained ones.

  python bench/rl/rollout_check_curve.py bench/rl/runs/RUN [RUN2 ...] [--stops 10 20 30 45 60 90]

A --stops run trains on cuts up to its last stop only; this shows what the samples do after it. Per phase of the
run (saved steps 1-6, 11-21, 26 on) and per stop, plus the whole 2,046-token sample: samples that pass the
benchmark gate, samples still playing at the stop ("ended" = cut by the stop, not by the token limit), key pass on
prompts with a key, the limit of 1 kept on prompts that ask for it, and pitch classes used on prompts without a
key (gate-passing samples). Checks are the benchmark's own; a sample that fails the gate still counts in them.
"""

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v0"))
import reward as R  # noqa: E402

PHASES = ("steps 1-6", "steps 11-21", "steps 26 on")
MEASURES = ("gate", "ended", "key", "limit 1", "pcs no key")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--stops", nargs="+", type=float, default=[10, 20, 30, 45, 60, 90])
    a = ap.parse_args()
    stops = list(a.stops) + [None]
    labs = [f"{s:g}" if s else "whole" for s in stops]
    for run in a.runs:
        acc = defaultdict(list)
        for path in sorted(glob.glob(f"{run}/step_*.jsonl")):
            step = int(Path(path).stem.split("_")[1])
            phase = PHASES[0] if step <= 6 else PHASES[1] if step <= 21 else PHASES[2]
            for line in open(path, encoding="utf-8"):
                r = json.loads(line)
                it = {"params": r["params"], "window_s": None}
                for s, lab in zip(stops, labs):
                    tk = r["tokens"] if s is None else r["tokens"][:R.stop_index(r["tokens"], s)[0]]
                    sc = R.score(tk, it)
                    acc[(phase, lab, "gate")].append(sc["gate"])
                    acc[(phase, lab, "ended")].append(len(tk) < len(r["tokens"]))
                    if "key" in r["params"]:
                        acc[(phase, lab, "key")].append(sc["checks"]["key"][0])
                    if r["params"].get("polyphony", {}).get("max") == 1:
                        acc[(phase, lab, "limit 1")].append(sc["checks"]["polyphony"][0])
                    if "key" not in r["params"] and sc["gate"]:
                        parts = R.parse_parts(tk)
                        acc[(phase, lab, "pcs no key")].append(len({n.pitch % 12 for ns in parts.values() for n in ns}))
        print(f"\n== {run}")
        print(f"{'phase':12s} {'measure':12s} {'n':>5s} " + " ".join(f"{lab:>7s}" for lab in labs))
        for phase in PHASES:
            for what in MEASURES:
                if (phase, labs[0], what) not in acc:
                    continue
                vals = [np.mean(acc[(phase, lab, what)]) for lab in labs]
                fmt = (lambda v: f"{v:7.2f}") if what == "pcs no key" else (lambda v: f"{100 * v:6.1f}%")
                print(f"{phase:12s} {what:12s} {len(acc[(phase, labs[0], what)]):5d} " + " ".join(fmt(v) for v in vals))


if __name__ == "__main__":
    main()
