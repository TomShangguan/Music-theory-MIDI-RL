"""Saved rollouts of a run on mixed prompts: is the single line kept, and what does the reward do to it?

  python bench/rl/rollout_check_line.py bench/rl/runs/RUN [bench/rl/runs/RUN2 ...]     (folders with args.json, step_*.jsonl)

The rollout files do not store the caption, so each saved step's prompts are redrawn with the run's seed and
checked against the stored prompt text. Three tables per run:
  1. share of samples whose first N tokens have at most 1 note at a time per instrument (the test of
     bench/v0/limit1_check.py; a prefix that fails the benchmark gate fails), by steps, caption (solo = at most
     one pitched instrument), what the prompt says about polyphony, and whether it has a key;
  2. prompts with a key: key check met, met and not gated, gated, and the gated share by caption. In the log
     a gated sample counts as failing, so this shows how much of a key pass below 100% is gating;
  3. prompts with a key: reward and reward minus the group's mean, for samples that start as a single line
     (first 384 tokens) and for the others. A single line of 682 notes rarely ends before AMT's 99 s limit, and
     a sample that reaches it scores 0, so the whole-sample reward can pay for leaving the line.
"""

import glob
import json
import sys
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v0"))
import grpo as G        # noqa: E402
import prompts as P     # noqa: E402
import reward as R      # noqa: E402

LIMIT1 = {"max": 1, "scope": "instrument"}
LENGTHS = (192, 384, 768)


def line(tokens, params, n):
    it = {"params": params, "window_s": None}
    tk = tokens[:n]
    if not R.score(tk, it)["gate"]:
        return False
    notes, parts, _, _ = R.parsed(tk, {**it, "params": {"polyphony": LIMIT1}})
    return bool(R.run_check("polyphony", LIMIT1, notes, parts)[0])


def main():
    for run in sys.argv[1:]:
        args = json.loads((Path(run) / "args.json").read_text())
        caps = P.load_captions(HERE.parent / "oscar" / "captions" / Path(args["captions"]).name)
        solo = {c["caption_id"] for c in caps if c["n_pitched"] <= 1}
        draw = Namespace(seed=args["seed"], prompts_per_step=args["prompts_per_step"], combos=args["combos"])
        group = args["group"]
        by, keyrows, paid = defaultdict(list), defaultdict(list), defaultdict(list)
        for path in sorted(glob.glob(f"{run}/step_*.jsonl")):
            step = int(Path(path).stem.split("_")[1])
            rows = [json.loads(x) for x in open(path, encoding="utf-8")]
            items = G.draw_items(caps, step - 1, draw)
            assert all(items[k // group]["prompt"] == r["prompt"] for k, r in enumerate(rows)), path
            phase = "steps 1-11" if step <= 11 else "steps 16-21" if step <= 21 else "steps 26-41"
            for g, it in enumerate(items):
                grp = rows[group * g:group * (g + 1)]
                m = it["params"].get("polyphony", {}).get("max")
                asked = "limit 1 asked" if m == 1 else "limit 4 or 8 asked" if m else "no polyphony sentence"
                cap = "solo caption" if it["caption_id"] in solo else "other caption"
                keyed = "with key" if "key" in it["params"] else "no key"
                rew = np.array([r["reward"] for r in grp])
                for r, cen in zip(grp, rew - rew.mean()):
                    res = [line(r["tokens"], it["params"], n) for n in LENGTHS]
                    by[(phase, cap, asked, "any")].append(res)
                    by[(phase, cap, asked, keyed)].append(res)
                    if keyed == "with key":
                        gated = "gate_why" in r["info"]
                        keyrows[phase].append((r["checks"]["key"][0], gated, cap, m))
                        rec = (res[1], gated, r["info"].get("gate_why") == "time_limit", r["reward"], cen)
                        paid[cap].append(rec)
                        if m == 1:
                            paid["limit 1 asked"].append(rec)
        print(f"\n== {run}")
        print("1. share of samples whose first N tokens have at most 1 note at a time per instrument")
        print(f"{'steps':12s} {'caption':14s} {'prompt':22s} {'key':9s} {'n':>5s}" + "".join(f"{n:>8d}" for n in LENGTHS))
        for key in sorted(by):
            rows = by[key]
            print(f"{key[0]:12s} {key[1]:14s} {key[2]:22s} {key[3]:9s} {len(rows):5d}"
                  + "".join(f"{100 * np.mean([r[j] for r in rows]):7.1f}%" for j in range(len(LENGTHS))))
        print("2. prompts with a key")
        for phase in sorted(keyrows):
            rows = keyrows[phase]
            parts = [f"{name}: n {len(sel)}, gated {100 * np.mean([r[1] for r in sel]):.0f}%"
                     for name, sel in (("solo caption", [r for r in rows if r[2] == "solo caption"]),
                                       ("other caption", [r for r in rows if r[2] != "solo caption"]),
                                       ("limit 1 asked", [r for r in rows if r[3] == 1])) if sel]
            print(f"  {phase:12s} n {len(rows):4d}  key met {100 * np.mean([r[0] for r in rows]):5.1f}%  "
                  f"met and not gated {100 * np.mean([r[0] and not r[1] for r in rows]):5.1f}%  "
                  f"gated {100 * np.mean([r[1] for r in rows]):5.1f}%  "
                  f"key met among not gated {100 * np.mean([r[0] for r in rows if not r[1]]):5.1f}%  | " + "; ".join(parts))
        print("3. prompts with a key, all saved steps: what the reward pays a single line")
        print(f"  {'prompts':15s} {'first 384 tokens':18s} {'n':>5s} {'gated':>7s} {'time limit':>11s} {'reward':>7s} "
              f"{'reward - group mean':>20s}")
        for cap in ("solo caption", "other caption", "limit 1 asked"):
            for name, want in (("single line", True), ("not a single line", False)):
                sel = [x for x in paid[cap] if x[0] == want]
                if sel:
                    print(f"  {cap:15s} {name:18s} {len(sel):5d} {100 * np.mean([x[1] for x in sel]):6.1f}% "
                          f"{100 * np.mean([x[2] for x in sel]):10.1f}% {np.mean([x[3] for x in sel]):7.3f} "
                          f"{np.mean([x[4] for x in sel]):+20.3f}")


if __name__ == "__main__":
    main()
