"""Compare RL runs step by step. Runs with the same --seed draw the same prompts at each step, so
per-step differences are paired by prompt.

  python bench/rl/compare_runs.py bench/rl/runs/rl_basic/log.jsonl bench/rl/runs/rl_lr1e4/log.jsonl [--block 8]

Prints block means of each metric for every run, then B - A on the shared steps with a paired
bootstrap 95% CI over steps (first and last block separately, where learning would show).
"""

import argparse
import json

import numpy as np

KEYS = ["reward", "all_pass", "gate", "key_pass", "key_partial", "range_pass", "range_partial", "polyphony_pass",
        "polyphony_partial", "intervals_pass", "intervals_partial", "fill", "texture", "pitched_share",
        "pitch_classes", "n_parts", "instrument_recall", "kl", "entropy_mb0"]


def load(p):
    return {r["step"]: r for r in map(json.loads, open(p, encoding="utf-8"))}


def boot(d, n=2000, seed=0):
    d = np.asarray(d, float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.quantile(m, .025), np.quantile(m, .975)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--block", type=int, default=8)
    a = ap.parse_args()
    runs = [load(p) for p in a.logs]
    for p, run in zip(a.logs, runs):
        steps = sorted(run)
        blocks = [steps[i:i + a.block] for i in range(0, len(steps), a.block)]
        print(f"\n{p}")
        print("%-18s" % "steps" + "".join("%9s" % f"{b[0]}-{b[-1]}" for b in blocks))
        for k in KEYS:
            vals = [np.mean([run[s][k] for s in b if run[s].get(k) is not None] or [np.nan]) for b in blocks]
            print("%-18s" % k + "".join("%9.3f" % v for v in vals))
    if len(runs) >= 2:
        A = runs[0]
        for p, B in zip(a.logs[1:], runs[1:]):
            shared = sorted(set(A) & set(B))
            print(f"\n{p} minus {a.logs[0]}, paired by step (same prompts), {len(shared)} shared steps")
            last = shared[-a.block * 2:]
            for k in KEYS[:11]:
                d_all = [B[s][k] - A[s][k] for s in shared if B[s].get(k) is not None and A[s].get(k) is not None]
                d_last = [B[s][k] - A[s][k] for s in last if B[s].get(k) is not None and A[s].get(k) is not None]
                m, lo, hi = boot(d_all)
                ml, lol, hil = boot(d_last)
                print(f"{k:18s} all steps {m:+.3f} [{lo:+.3f}, {hi:+.3f}]   last {len(d_last)} steps {ml:+.3f} [{lol:+.3f}, {hil:+.3f}]")


if __name__ == "__main__":
    main()
