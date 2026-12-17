"""Saved rollouts of any run, re-scored with stop times: the curve a time stop gives, per saved step.

  python bench/rl/rollout_check_stops.py bench/rl/runs/RUN [RUN2 ...] [--stops 10/20/30] [--credit_fams key]

Each saved sample (2,046 tokens) is cut at every stop and scored as grpo.py --stops does, whatever reward the
run itself trained on, so runs with and without stop times compare on the same measure. Per saved step and
stop: samples that pass the gates, key pass on the prompt's own key and its chance, and the limit of 1 kept when
asked (with the number of such samples). Then the same pooled over early (steps 1-11) and late (26 on) steps.
"""

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v0"))
import grpo as G  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--stops", default="10/20/30")
    ap.add_argument("--credit_fams", default="key")
    a = ap.parse_args()
    stops = G.stop_times(a.stops)
    labs = [f"{s:g}" for s in stops]
    only = G.credit_fams(a.credit_fams)
    for run in a.runs:
        print(f"\n== {run}: saved samples cut at {a.stops} s")
        print(f"{'step':>5s} " + " ".join(f"{'gate@' + lab:>8s}" for lab in labs) + "  "
              + " ".join(f"{'key@' + lab + ' own/chance':>18s}" for lab in labs) + "  "
              + " ".join(f"{'limit1@' + lab:>9s}" for lab in labs) + f" {'(n)':>5s}")
        pooled = defaultdict(list)
        for path in sorted(glob.glob(f"{run}/step_*.jsonl")):
            step = int(Path(path).stem.split("_")[1])
            rows = [json.loads(x) for x in open(path, encoding="utf-8")]
            g = len(rows) // len({r["id"] for r in rows})
            items = [{"params": rows[k]["params"], "window_s": None} for k in range(0, len(rows), g)]
            sc = [G._score((r["tokens"], items[k // g], None, "pair", 0.75, 0.5, only, stops)) for k, r in enumerate(rows)]
            s = G.summarize(items, [x[0] for x in sc], [x[1] for x in sc], g, only)
            n1 = sum(g for it in items if it["params"].get("polyphony", {}).get("max") == 1)
            f = lambda k: f"{100 * s[k]:.1f}" if s.get(k) is not None else "-"
            print(f"{step:5d} " + " ".join(f"{f('gate@' + lab):>8s}" for lab in labs) + "  "
                  + " ".join(f"{f('key_pass@' + lab) + ' / ' + f('key_pass_chance@' + lab):>18s}" for lab in labs) + "  "
                  + " ".join(f"{f('poly1_pass@' + lab):>9s}" for lab in labs) + f" {n1:5d}")
            phase = "steps 1-11" if step <= 11 else "steps 16-21" if step <= 21 else "steps 26 on"
            for k, (_, info, _) in enumerate(sc):
                it = items[k // g]
                for lab in labs:
                    st = info["stops"][lab]
                    live = "gate_why" not in st
                    pooled[(phase, lab, "gate")].append(live)
                    if "key" in it["params"]:
                        pooled[(phase, lab, "key")].append(st["checks"]["key"][0] and live)
                    if it["params"].get("polyphony", {}).get("max") == 1:
                        pooled[(phase, lab, "limit1")].append(st["checks"]["polyphony"][0] and live)
        for phase in ("steps 1-11", "steps 16-21", "steps 26 on"):
            if (phase, labs[0], "gate") in pooled:
                print(f"{phase:12s} " + "; ".join(
                    f"{what} " + " / ".join(f"{100 * np.mean(pooled[(phase, lab, what)]):.1f}" for lab in labs)
                    + f" (n {len(pooled[(phase, labs[0], what)])})" for what in ("gate", "key", "limit1") if pooled.get((phase, labs[0], what))))


if __name__ == "__main__":
    main()
