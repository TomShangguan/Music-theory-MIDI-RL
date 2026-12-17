"""Saved rollouts of a --bench v3 run: do the restricted instruments move with their requested ranges?

  python bench/rl/rollout_check_v3.py bench/rl/runs/RUN [--stop 20] [--block 4] [--out FILE]

Each saved sample of a prompt with a range is cut at --stop seconds; samples that fail the benchmark gate are
left out. Rows are blocks of --block saved steps. Per restricted instrument part:
  play            share of the restricted instruments that play (at least 8 notes by the stop)
and over the parts that play:
  met / chance    the part keeps to its range / exact chance that it keeps to a range the generator draws for
                  that instrument (credit.fit_chance). Following the request = met well above chance.
  in / chance     share of the part's notes in its range / the same under the generator's ranges
  r low, r high   correlation of the requested low (high) note with the part's lowest (highest) pitch, each taken
                  relative to its instrument's mean (bench/v3/range_respond.py). 0 = the part ignores the request.
  span, pcs       median pitch span (95th minus 5th percentile, semitones) and median number of pitch classes
  guard<0.5       share of parts whose span is under half the guard floor (reward_rl.part_span_floor)
"all met / chance" is the benchmark's range check on the whole prompt (every restricted instrument plays and
keeps its range) against the product of the parts' chances, over the samples that pass the gate.
"""

import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v0"))
sys.path.insert(0, str(HERE.parent / "v3"))
import credit as C  # noqa: E402
import reward_rl as RL  # noqa: E402
from range_respond import corr  # noqa: E402

R = RL.R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--stop", type=float, default=20)
    ap.add_argument("--block", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    paths = sorted(glob.glob(f"{a.run}/step_*.jsonl")) or sorted(glob.glob(f"{a.run}/rollouts/step_*.jsonl"))
    lines = [f"== {a.run}: saved samples of range prompts cut at {a.stop:g} s, blocks of {a.block} saved steps",
             f"{'steps':>9s} {'parts':>6s} {'play':>6s}   {'met':>6s} / {'chance':>6s}   {'in':>6s} / {'chance':>6s}   {'r low':>6s} {'r high':>6s} "
             f"{'span':>5s} {'pcs':>4s} {'guard<0.5':>9s}   {'all met':>7s} / {'chance':>6s}"]
    for b in range(0, len(paths), a.block):
        chunk = paths[b:b + a.block]
        rows, low, high, all_met, all_ch = [], [], [], [], []
        for path in chunk:
            for r in map(json.loads, open(path, encoding="utf-8")):
                v = r["params"].get("range")
                if not v or "parts" not in v:
                    continue
                tk = r["tokens"][:R.stop_index(r["tokens"], a.stop)[0]]
                sc = R.score(tk, {"params": {"range": v}, "window_s": None})
                if not sc["gate"]:
                    continue
                parts = R.parse_parts(tk)
                fits = []
                for p, row in zip(v["parts"], RL.range_part_rows(parts, v, None)):
                    pitches = np.array([n.pitch for prog in p["programs"] for n in parts.get(prog, ())])
                    if not row["plays"]:
                        rows.append(None)
                        fits.append(0.0)
                        continue
                    fit = C.fit_chance(p["instrument"], int(pitches.min()), int(pitches.max()))
                    fits.append(fit)
                    floor = RL.part_span_floor(p["instrument"], a.stop if f"{a.stop:g}" in ("10", "20", "30") else None)
                    rows.append((row["ok"], fit, row["partial"], 1 - float(C.Q_INST[p["instrument"]][pitches].mean()), row["span"],
                                 len(set(pitches % 12)), row["span"] / floor < 0.5))
                    if p.get("low"):
                        low.append((R.v1.parse_pitch(p["low"]), int(pitches.min()), p["instrument"]))
                    if p.get("high"):
                        high.append((R.v1.parse_pitch(p["high"]), int(pitches.max()), p["instrument"]))
                all_met.append(sc["checks"]["range"][0])
                all_ch.append(float(np.prod(fits)))
        pl = [x for x in rows if x is not None]
        if not pl:
            continue
        first, last = (int(Path(p).stem.split("_")[1]) for p in (chunk[0], chunk[-1]))
        m = np.array([x[:5] for x in pl], dtype=float)
        lines.append(f"{first:4d}-{last:<4d} {len(rows):6d} {100 * len(pl) / len(rows):5.1f}%   {100 * m[:, 0].mean():5.1f}% / {100 * m[:, 1].mean():5.1f}%   "
                     f"{100 * m[:, 2].mean():5.1f}% / {100 * m[:, 3].mean():5.1f}%   {corr(low):+6.2f} {corr(high):+6.2f} "
                     f"{np.median(m[:, 4]):5.1f} {np.median([x[5] for x in pl]):4.0f} {100 * np.mean([x[6] for x in pl]):8.1f}%   "
                     f"{100 * np.mean(all_met):6.1f}% / {100 * np.mean(all_ch):5.1f}%")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
