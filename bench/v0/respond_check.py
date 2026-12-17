"""Does a model's output move with the range it is asked for, and does a result depend on a wording it trained on?

  python bench/v0/respond_check.py --run NAME=OUT.jsonl [OUT2.jsonl ...] [--run NAME2=...] [--length 384]
      [--items bench/v0/main.jsonl]

Every sample is cut to its first N tokens. A sample that fails the gate fails a pass rate and is left out of
the pitch statistics.

Range. A pass needs every note inside the range, so a model that has started to follow the range sentence can
still sit at chance. Three softer signs, over the samples whose prompt states a range:
  r low / r high / r mid   correlation of the requested lowest note with the lowest note played, of the requested
                           highest note with the highest note played, and of the range's centre with the median pitch
  notes inside             mean share of notes inside the requested range, and inside another item's range
  span                     median distance from the lowest to the highest note played, and the share of samples that
                           span at most 35 semitones (the benchmark's widest range), next to the same for samples
                           whose prompt states no range

Wording. Each type has four wordings and the fourth is only in the benchmark, never in the fine-tuning data.
Pass rate of each type on the three seen wordings and on the held-out one.
"""

import argparse
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v1"))
import reward as R  # noqa: E402
from prompts import FAMILIES  # noqa: E402
from vocab import parse_pitch  # noqa: E402

HELD_OUT = 3


def work(job):
    """(gate, {type: pass}, lowest, highest, median pitch, share inside own range, share inside the other range)."""
    tokens, item, other, n = job
    tk = tokens[:n]
    r = R.score(tk, item)
    if not r["gate"]:
        return False, {f: False for f in item["params"]}, None, None, None, None, None
    notes, _, _, _ = R.parsed(tk, item)
    ps = np.array([x.pitch for x in notes])
    own = oth = None
    if "range" in item["params"]:
        v = item["params"]["range"]
        own = float(np.mean((ps >= parse_pitch(v["low"])) & (ps <= parse_pitch(v["high"]))))
        oth = float(np.mean((ps >= parse_pitch(other["low"])) & (ps <= parse_pitch(other["high"]))))
    return True, {f: c[0] for f, c in r["checks"].items()}, int(ps.min()), int(ps.max()), float(np.median(ps)), own, oth


def corr(x, y):
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 and np.std(x) > 0 and np.std(y) > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", nargs="+", required=True, metavar="NAME=OUT.jsonl")
    ap.add_argument("--items", default=str(HERE / "main.jsonl"))
    ap.add_argument("--length", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    items = {it["id"]: it for it in R.load_jsonl(a.items)}
    ranged = sorted(i for i, it in items.items() if "range" in it["params"])
    shuffled = ranged[:]
    random.Random(a.seed).shuffle(shuffled)
    other = {i: items[shuffled[(k + 1) % len(shuffled)]]["params"]["range"] for k, i in enumerate(shuffled)}
    print(f"first {a.length} tokens of every sample; items from {a.items}")
    for spec in a.run:
        name, first = spec[0].split("=", 1)
        outputs = [o for path in [first] + spec[1:] for o in R.load_jsonl(path)]
        jobs = [(o["tokens"], items[o["id"]], other.get(o["id"]), a.length) for o in outputs]
        with Pool(a.workers) as pool:
            res = pool.map(work, jobs, chunksize=64)
        asked, free, word = [], [], defaultdict(list)
        for o, (gate, checks, lo, hi, med, own, oth) in zip(outputs, res):
            it = items[o["id"]]
            for f, ok in checks.items():
                word[f, it["templates"][f] == HELD_OUT].append(ok)
            if not gate:
                continue
            if "range" in it["params"]:
                v = it["params"]["range"]
                asked.append((parse_pitch(v["low"]), parse_pitch(v["high"]), lo, hi, med, own, oth))
            else:
                free.append((lo, hi))
        A, F = np.array(asked, dtype=float), np.array(free, dtype=float)
        print(f"\n{name}: {len(outputs)} samples")
        print(f"  range asked, {len(A)} samples past the gate: r low {corr(A[:, 0], A[:, 2]):+.3f}, r high {corr(A[:, 1], A[:, 3]):+.3f}, "
              f"r mid {corr((A[:, 0] + A[:, 1]) / 2, A[:, 4]):+.3f}")
        print(f"    notes inside the requested range {100 * A[:, 5].mean():.1f}%, inside another item's range {100 * A[:, 6].mean():.1f}%")
        sa, sf = A[:, 3] - A[:, 2], F[:, 1] - F[:, 0]
        print(f"    span: median {np.median(sa):.0f} semitones, at most 35 in {100 * np.mean(sa <= 35):.1f}% of them; "
              f"no range asked ({len(F)} samples): median {np.median(sf):.0f}, at most 35 in {100 * np.mean(sf <= 35):.1f}%")
        print(f"  pass rate by wording        seen wordings      held-out wording")
        for f in FAMILIES:
            s, h = word[f, False], word[f, True]
            print(f"    {f:<12} {100 * np.mean(s):>10.1f}% of {len(s):<6} {100 * np.mean(h):>8.1f}% of {len(h)}")


if __name__ == "__main__":
    main()
