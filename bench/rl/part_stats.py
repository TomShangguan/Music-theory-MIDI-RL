"""Per-instrument part statistics that set the range guard for benchmark v3. Writes bench/rl/part_stats.json.

  python bench/rl/part_stats.py [--outputs "bench/oscar/outputs/v3_main_sft_v5_e1_step2409/out_*.jsonl"]

Source: the RL start model's samples on benchmark v3 (15,000, MIDI-LLM's rule). For each instrument that can
carry a range (prompts_v3.INSTRUMENTS) and each stop time (10, 20, 30 s and whole samples), over its parts with
at least 8 notes in gate-passing samples, whatever the prompt asked:
  span_floor   10th percentile of a part's pitch span (95th minus 5th percentile of its pitches, in semitones)
That model does not respond to the requested range (bench/v3/results/*_range_respond.txt), so these are its
ordinary spans. The 10th percentile, like the variety floor: most ordinary parts are left alone, and a part held
to a few neighbouring pitches is docked.
"""

import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "v3"))
import reward_rl as RL  # noqa: E402
import prompts_v3 as P3  # noqa: E402

R = RL.R
STOPS = (10, 20, 30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", default=[str(ROOT / "oscar" / "outputs" / "v3_main_sft_v5_e1_step2409" / "out_*.jsonl")])
    ap.add_argument("--items", default=str(ROOT / "v3" / "main.jsonl"))
    a = ap.parse_args()
    items = {r["id"]: r for r in R.load_jsonl(a.items)}
    spans = {k: defaultdict(list) for k in [f"{s:g}" for s in STOPS] + ["full"]}
    n = 0
    for pat in a.outputs:
        for path in sorted(glob.glob(pat)):
            for o in R.load_jsonl(path):
                n += 1
                for key in spans:
                    tk = o["tokens"] if key == "full" else o["tokens"][:R.stop_index(o["tokens"], float(key))[0]]
                    if not R.score(tk, items[o["id"]])["gate"]:
                        continue
                    parts = R.parse_parts(tk)
                    for inst, t in P3.INSTRUMENTS.items():
                        pitches = [x.pitch for prog in t["programs"] for x in parts.get(prog, ())]
                        if len(pitches) >= R.MIN_INSTRUMENT_NOTES:
                            spans[key][inst].append(float(np.percentile(pitches, 95) - np.percentile(pitches, 5)))
    stats = {"source": f"{' '.join(a.outputs)} ({n} samples), items {a.items}",
             "span_floor": {k: {g: round(float(np.quantile(v[g], .10)), 2) for g in P3.INSTRUMENTS} for k, v in spans.items()},
             "span": {k: {g: {"n": len(v[g]), **{str(q): round(float(np.quantile(v[g], q)), 2) for q in (.05, .1, .25, .5, .75)}}
                          for g in P3.INSTRUMENTS} for k, v in spans.items()}}
    (HERE / "part_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
