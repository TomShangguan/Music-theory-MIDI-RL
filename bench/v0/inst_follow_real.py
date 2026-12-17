"""Do real clips contain the instruments their caption names? (Oscar, CPU; companion of bench/v0/inst_follow.py.)

  python bench/v0/inst_follow_real.py SFT.jsonl CAPTIONS.jsonl MAX_ROWS

Reads the unedited rows of an SFT set (real clips: the first N tokens of a MidiCaps file, N = the row's length).
"Plays" = at least 8 notes of the group. Reports, for the 2,046-token clips, the same tables as inst_follow.py
(named / not named at 10 s, 30 s, whole clip; all named groups playing, by how many are named), and for every
clip length the share of clips in which all named groups play.
"""

import ast
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))    # on Oscar, run it from the code mirror's bench/v0
import inst_range_probe as IP  # noqa: E402
import reward as R  # noqa: E402

GROUPS = list(IP.GROUPS)
STOPS = (10, 30, None)
LABELS = ("10 s", "30 s", "full")


def counts(tk):
    n = defaultdict(int)
    for prog, notes in R.parse_parts(tk).items():
        if prog in IP.PROG:
            n[IP.PROG[prog]] += len(notes)
    return dict(n)


def main():
    sft, captions, max_rows = sys.argv[1], sys.argv[2], int(sys.argv[3])
    caps = {}
    for line in open(captions, encoding="utf-8"):
        c = json.loads(line)
        names = c.get("instrument_summary") or c.get("instruments") or []
        names = ast.literal_eval(names) if isinstance(names, str) else names
        caps[str(c["caption_id"])] = {IP.NAME_GROUP[x] for x in names if x in IP.NAME_GROUP}
    full, by_len = [], defaultdict(list)                 # full: (named, [counts per stop]); by_len: (named, counts)
    rows = skipped = 0
    with open(sft, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("edit") or str(r["caption_id"]) not in caps:
                skipped += 1
                continue
            tk = r.get("tokens") or r.get("target")
            named = caps[str(r["caption_id"])]
            whole = counts(tk)
            by_len[r["length"]].append((named, whole))
            if r["length"] == 2046:
                full.append((named, [counts(tk[:R.stop_index(tk, s)[0]]) for s in STOPS[:2]] + [whole]))
            rows += 1
            if rows >= max_rows:
                break
    print(f"{sft}: {rows} unedited rows read ({skipped} skipped), {len(full)} of them 2,046-token clips")

    N = len(full)
    print("\nReal 2,046-token clips. Group plays at least 8 notes before the stop: caption names it / does not name it")
    print(f"{'group':16s} {'named':>6s} {'not':>6s}   " + "   ".join(f"{lab:^15s}" for lab in LABELS))
    for g in GROUPS:
        yes = [i for i in range(N) if g in full[i][0]]
        no = [i for i in range(N) if g not in full[i][0]]
        cells = []
        for j in range(3):
            a = np.mean([full[i][1][j].get(g, 0) >= 8 for i in yes]) if yes else float("nan")
            b = np.mean([full[i][1][j].get(g, 0) >= 8 for i in no])
            cells.append(f"{100 * a:5.1f}% / {100 * b:5.1f}%")
        print(f"{g:16s} {len(yes):6d} {len(no):6d}   " + "   ".join(cells))

    print("\nReal 2,046-token clips. All named groups (of the 12) play at least 8 notes, by how many the caption names")
    print(f"{'named groups':>12s} {'clips':>8s}   " + "   ".join(f"{lab:>7s}" for lab in LABELS))
    for k in (1, 2, 3, 4):
        idx = [i for i in range(N) if len(full[i][0]) == k]
        if idx:
            print(f"{k:12d} {len(idx):8d}   " + "   ".join(
                f"{100 * np.mean([all(full[i][1][j].get(g, 0) >= 8 for g in full[i][0]) for i in idx]):6.1f}%" for j in range(3)))

    print("\nBy clip length: share of clips in which all named groups play at least 8 notes (clips naming k of the 12)")
    print(f"{'length':>7s} {'clips':>8s}   " + "   ".join(f"{'k=' + str(k):>7s}" for k in (1, 2, 3, 4)) + f"   {'any k':>7s}   each of the four when named: piano / ac. guitar / el. guitar / bass")
    for L in sorted(by_len):
        rs = by_len[L]
        cells = []
        for k in (1, 2, 3, 4):
            sel = [x for x in rs if len(x[0]) == k]
            cells.append(f"{100 * np.mean([all(c.get(g, 0) >= 8 for g in nm) for nm, c in sel]):6.1f}%" if sel else f"{'-':>7s}")
        sel = [x for x in rs if x[0]]
        anyk = 100 * np.mean([all(c.get(g, 0) >= 8 for g in nm) for nm, c in sel])
        four = " / ".join(f"{100 * np.mean([c.get(g, 0) >= 8 for nm, c in rs if g in nm]):5.1f}%" for g in GROUPS[:4])
        print(f"{L:7d} {len(rs):8d}   " + "   ".join(cells) + f"   {anyk:6.1f}%   {four}")


if __name__ == "__main__":
    main()
