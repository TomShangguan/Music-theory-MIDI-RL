"""How much of the real-clip pool is left for an SFT set built for benchmark v3? (CPU; plan stage, 2026-12-02)

  python bench/sft/instrument_yield.py SFT.jsonl CAPTIONS.jsonl MAX_ROWS

Reads the unedited rows of an SFT set (real clips: the opening of a MidiCaps file at the row's length) and
applies benchmark v3's own rules to each clip:
  instruments   kept when every instrument the caption lists plays at least 8 notes in the clip
                (bench/v3/instruments.py, all 101 names, drums included)
  range label   for a kept clip, each of the four range instruments (piano, acoustic guitar, electric guitar,
                bass) that is listed and plays can get a range sentence when one of the benchmark's ranges for
                it holds its part as it is: a window, a floor or a ceiling (bench/v3/prompts_v3.py)
Nothing is edited. Reports the share of clips kept by length and by number of listed instruments, and how many
range sentences a kept clip can carry.
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BENCH = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BENCH / "v3"))
sys.path.insert(0, str(BENCH / "v0"))
import instruments as I  # noqa: E402
import prompts_v3 as P3  # noqa: E402
import reward as R  # noqa: E402

PROG_GROUP = {p: g for g, t in P3.INSTRUMENTS.items() for p in t["programs"]}


def range_options(inst, lo, hi):
    """(windows, floors, ceilings) of the benchmark that hold a part with lowest note lo and highest note hi."""
    t = P3.INSTRUMENTS[inst]
    wins = sum(1 for w in range(t["widths"][0], t["widths"][1] + 1)
               for a in range(t["home"][0], t["home"][1] - w + 1) if a <= lo and hi <= a + w)
    floors = sum(1 for f in range(t["floor"][0], t["floor"][1] + 1) if f <= lo)
    ceils = sum(1 for c in range(t["ceiling"][0], t["ceiling"][1] + 1) if c >= hi) if t["ceiling"] else 0
    return wins, floors, ceils


def main():
    sft, captions, max_rows = sys.argv[1], sys.argv[2], int(sys.argv[3])
    table = I.load_table()
    caps = {}
    for line in open(captions, encoding="utf-8"):
        c = json.loads(line)
        caps[str(c["caption_id"])] = (I.named(c), P3.caption_groups(c))
    by = defaultdict(list)            # length -> [(listed, kept, groups named, groups labelable, kinds)]
    rows = skipped = 0
    with open(sft, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("edit") or str(r["caption_id"]) not in caps:
                skipped += 1
                continue
            names, groups = caps[str(r["caption_id"])]
            tk = r.get("tokens") or r.get("target")
            kept = set(names) <= I.playing(I.counts(tk), table)
            lab, kinds = 0, Counter()
            if kept and groups:
                parts = R.parse_parts(tk)
                for g in groups:
                    ps = [n.pitch for p in P3.INSTRUMENTS[g]["programs"] for n in parts.get(p, ())]
                    if len(ps) >= I.MIN_NOTES:
                        w, fl, ce = range_options(g, min(ps), max(ps))
                        lab += bool(w or fl or ce)
                        kinds.update({"window": bool(w), "floor": bool(fl), "ceiling": bool(ce), "parts": 1})
            by[r["length"]].append((len(names), kept, len(groups), lab, kinds))
            rows += 1
            if rows >= max_rows:
                break
    print(f"{sft}: {rows} unedited rows read ({skipped} skipped)")
    main_lengths = [L for L in sorted(by) if len(by[L]) >= 0.02 * rows]
    print("\nClips kept (every listed instrument plays at least 8 notes), by length and number of listed instruments")
    print(f"{'length':>7s} {'clips':>8s} {'kept':>7s}   " + "   ".join(f"{'k=' + str(k):>7s}" for k in range(6)))
    for L in main_lengths + ["all"]:
        rs = [x for LL in by for x in by[LL]] if L == "all" else by[L]
        cells = []
        for k in range(6):
            sel = [x[1] for x in rs if x[0] == k]
            cells.append(f"{100 * np.mean(sel):6.1f}%" if sel else f"{'-':>7s}")
        print(f"{str(L):>7s} {len(rs):8d} {100 * np.mean([x[1] for x in rs]):6.1f}%   " + "   ".join(cells))
    print("\nListed instruments per caption (share of clips): " + ", ".join(
        f"{k}: {100 * np.mean([x[0] == k for LL in by for x in by[LL]]):.1f}%" for k in range(6)))

    print("\nKept clips: how many of the four range instruments can carry a range sentence (a benchmark range holds the part)")
    print(f"{'length':>7s} {'kept':>8s} {'names one of four':>18s}   " + "   ".join(f"{str(k) + ' labels':>9s}" for k in range(5)) + f"   {'1 or more':>9s}")
    for L in main_lengths + ["all"]:
        rs = [x for LL in by for x in by[LL] if x[1]] if L == "all" else [x for x in by[L] if x[1]]
        cells = "   ".join(f"{100 * np.mean([x[3] == k for x in rs]):8.1f}%" for k in range(5))
        print(f"{str(L):>7s} {len(rs):8d} {100 * np.mean([x[2] > 0 for x in rs]):17.1f}%   {cells}   {100 * np.mean([x[3] > 0 for x in rs]):8.1f}%")
    tot = Counter()
    for LL in by:
        for x in by[LL]:
            tot.update(x[4])
    if tot["parts"]:
        print(f"\nOf {tot['parts']} parts of the four instruments in kept clips: a window holds {100 * tot['window'] / tot['parts']:.1f}%, "
              f"a floor {100 * tot['floor'] / tot['parts']:.1f}%, a ceiling {100 * tot['ceiling'] / tot['parts']:.1f}%")


if __name__ == "__main__":
    main()
