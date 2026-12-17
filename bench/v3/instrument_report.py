"""Benchmark v3, instrument following: does a sample play the instruments its caption names?

  python bench/v3/instrument_report.py --outputs "bench/oscar/outputs/RUN/out_*.jsonl" [MORE ...] --tag NAME
                                       [--items bench/v3/main.jsonl] [--stops 10 20 30] [--workers 8]

A separate score next to the pass rates: it needs no sentence in the prompt, so it is measured on every item
whose caption lists instruments (MidiCaps' instrument_summary, up to five names, drums included). At each stop
time (the sample cut as in by_time.py):
  all play   every named instrument has played at least 8 notes (the benchmark's presence rule)
  other      the same sample checked against another caption's list of the same length: chance
  share      mean share of the named instruments that play
  extra      mean number of instruments that play at least 8 notes without being named (a caption lists at most
             five, so real music has some too; shown for information, not part of the score)
by how many instruments the caption names. A sample that fails the gate (under 16 pitched notes, or more than
64 events at one onset) counts as playing nothing. A name stands for every program MidiCaps files under it
(instrument_table.json). The second table shows single instruments: played when named / when not named.

Use --items bench/v0/main.jsonl to score a v0 / v2 run on all of its 15,000 prompts.
"""

import argparse
import glob
import random
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v0"))
import instruments as I  # noqa: E402
import reward as R  # noqa: E402

CAPTIONS = HERE.parent / "oscar" / "captions" / "midicaps_test_stripped_qwen38_27b.jsonl"
TABLE = None


def setup():
    global TABLE
    TABLE = I.load_table()


def work(job):
    """Per stop (None = whole sample): the set of names playing, or None when the sample fails the gate."""
    tokens, stops = job
    out = []
    for s in stops:
        tk = tokens if s is None else tokens[:R.stop_index(tokens, s)[0]]
        gate = len(R.parse_tokens(tk)[0]) >= R.MIN_NOTES and R.max_onset_events(tk) <= R.MAX_ONSET_EVENTS
        out.append(I.playing(I.counts(tk), TABLE) if gate else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", required=True)
    ap.add_argument("--items", default=str(HERE / "main.jsonl"))
    ap.add_argument("--captions", default=str(CAPTIONS))
    ap.add_argument("--stops", type=float, nargs="+", default=[10, 20, 30])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag")
    a = ap.parse_args()
    setup()
    caps = {str(c["caption_id"]): c for c in R.load_jsonl(a.captions)}
    cap_of = {it["id"]: str(it["caption_id"]) for it in R.load_jsonl(a.items)}
    outputs = [o for pat in a.outputs for p in sorted(glob.glob(pat)) for o in R.load_jsonl(p) if o["id"] in cap_of]
    rows = [(o["tokens"], I.named(caps[cap_of[o["id"]]]), caps[cap_of[o["id"]]]["stripped"].lower()) for o in outputs]
    rows = [r for r in rows if r[1]]
    in_text = np.mean([n.lower() in text for _, names, text in rows for n in names])
    rng = random.Random(a.seed)
    lists = defaultdict(list)                                # number of names -> the lists captions give
    for _, names, _ in rows:
        lists[len(names)].append(names)
    others = [rng.choice(lists[len(names)]) for _, names, _ in rows]
    stops = list(a.stops) + [None]
    labels = [f"{s:g} s" for s in a.stops] + ["full"]
    with Pool(a.workers, initializer=setup) as pl:
        res = pl.map(work, [(r[0], stops) for r in rows], chunksize=50)

    lines = [f"{a.tag or a.outputs[0]}: {len(rows)} of {len(outputs)} samples have a caption that lists instruments "
             f"({100 * in_text:.1f}% of the listed names appear word for word in the caption text).",
             "", "By number of instruments the caption names: all play / other (chance) / mean share playing / extra instruments",
             f"{'named':>6s} {'samples':>8s}   " + "   ".join(f"{lab:^33s}" for lab in labels)]
    for k in (1, 2, 3, 4, 5, "any"):
        idx = [i for i, r in enumerate(rows) if k == "any" or len(r[1]) == k]
        if not idx:
            continue
        cells = []
        for j in range(len(stops)):
            allp = np.mean([res[i][j] is not None and set(rows[i][1]) <= res[i][j] for i in idx])
            oth = np.mean([res[i][j] is not None and set(others[i]) <= res[i][j] for i in idx])
            share = np.mean([0 if res[i][j] is None else len(set(rows[i][1]) & res[i][j]) / len(rows[i][1]) for i in idx])
            extra = np.mean([0 if res[i][j] is None else len(res[i][j] - set(rows[i][1])) for i in idx])
            cells.append(f"{100 * allp:5.1f}% / {100 * oth:4.1f}% / {100 * share:5.1f}% / {extra:4.2f}")
        lines.append(f"{str(k):>6s} {len(idx):8d}   " + "   ".join(cells))

    freq = Counter(n for _, names, _ in rows for n in names)
    lines += ["", "Single instruments (named in at least 1% of these captions): plays when named / when not named",
              f"{'instrument':24s} {'named':>6s}   " + "   ".join(f"{lab:^15s}" for lab in labels)]
    for name, c in freq.most_common():
        if c < 0.01 * len(rows):
            break
        yes = [i for i, r in enumerate(rows) if name in r[1]]
        no = [i for i, r in enumerate(rows) if name not in r[1]]
        cells = []
        for j in range(len(stops)):
            y = np.mean([res[i][j] is not None and name in res[i][j] for i in yes])
            n = np.mean([res[i][j] is not None and name in res[i][j] for i in no])
            cells.append(f"{100 * y:5.1f}% / {100 * n:5.1f}%")
        lines.append(f"{name:24s} {c:6d}   " + "   ".join(cells))
    text = "\n".join(lines)
    print(text)
    if a.tag:
        out = HERE / "results"
        out.mkdir(exist_ok=True)
        (out / f"{a.tag}_instruments.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
