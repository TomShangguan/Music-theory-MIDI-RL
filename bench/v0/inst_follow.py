"""Does a model play the instruments its caption names? CPU study on stored v0 samples (no generation).

  python bench/v0/inst_follow.py "bench/oscar/outputs/RUN/out_*.jsonl" TAG ["bench/oscar/outputs/OTHER/out_*.jsonl"]

With a third argument only the prompts the other run also has are used (a like-for-like comparison).

For 12 instrument groups (inst_range_probe.GROUPS): how often the group plays at least 8 notes (and at least 1)
before the stop when the caption names it, against when the caption does not name it. The gap is what the
caption controls. Also: solo captions (one pitched instrument named) and how much of the sample is that instrument.
"""

import glob
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "v0"))
import inst_range_probe as IP  # noqa: E402
import prompts as P  # noqa: E402
import reward as R  # noqa: E402

CAPTIONS = ROOT / "oscar" / "captions" / "midicaps_test_stripped_qwen38_27b.jsonl"
STOPS = (10, 30, None)
LABELS = ("10 s", "30 s", "full")
GROUPS = list(IP.GROUPS)


def work(tokens):
    """Per stop: ({group: notes}, pitched notes in all, pitched programs with at least 8 notes)."""
    out = []
    for s in STOPS:
        tk = tokens if s is None else tokens[:R.stop_index(tokens, s)[0]]
        parts = R.parse_parts(tk)
        n = defaultdict(int)
        total = 0
        for prog, notes in parts.items():
            if prog >= 128:
                continue
            total += len(notes)
            if prog in IP.PROG:
                n[IP.PROG[prog]] += len(notes)
        out.append((dict(n), total, sum(len(v) >= 8 for p, v in parts.items() if p < 128)))
    return out


def main():
    pattern, tag = sys.argv[1], sys.argv[2]
    caps = {str(c["caption_id"]): c for c in P.load_captions(str(CAPTIONS))}
    cap_of = {it["id"]: str(it["caption_id"]) for it in R.load_jsonl(str(ROOT / "v0" / "main.jsonl"))}
    outputs = [o for p in sorted(glob.glob(pattern)) for o in R.load_jsonl(p)]
    if len(sys.argv) > 3:
        keep = {o["id"] for p in sorted(glob.glob(sys.argv[3])) for o in R.load_jsonl(p)}
        outputs = [o for o in outputs if o["id"] in keep]
    named, intext, solo = [], [], []
    for o in outputs:
        c = caps[cap_of[o["id"]]]
        names = c.get("instrument_summary") or c.get("instruments") or []
        named.append({IP.NAME_GROUP[x] for x in names if x in IP.NAME_GROUP})
        text = c["stripped"].lower()
        intext.append({g for g, ns in IP.CAPTION_NAMES.items() if any(n.lower() in text for n in ns)})
        solo.append(c["n_pitched"] <= 1)
    with Pool(8) as pl:
        res = pl.map(work, [o["tokens"] for o in outputs], chunksize=50)
    N = len(outputs)
    agree = np.mean([named[i] == intext[i] for i in range(N)])
    print(f"{tag}: {N} stored samples. Caption's instrument list and caption text name the same groups in {100 * agree:.1f}% of samples.")
    print("\nGroup plays at least 8 notes before the stop: caption names it / caption does not name it")
    print(f"{'group':16s} {'named':>6s} {'not':>6s}   " + "   ".join(f"{lab:^15s}" for lab in LABELS) + "   at least 1 note, 30 s")
    for g in GROUPS:
        yes = [i for i in range(N) if g in named[i]]
        no = [i for i in range(N) if g not in named[i]]
        cells = []
        for j in range(len(STOPS)):
            a = np.mean([res[i][j][0].get(g, 0) >= 8 for i in yes]) if yes else float("nan")
            b = np.mean([res[i][j][0].get(g, 0) >= 8 for i in no])
            cells.append(f"{100 * a:5.1f}% / {100 * b:5.1f}%")
        a1 = np.mean([res[i][1][0].get(g, 0) >= 1 for i in yes]) if yes else float("nan")
        b1 = np.mean([res[i][1][0].get(g, 0) >= 1 for i in no])
        print(f"{g:16s} {len(yes):6d} {len(no):6d}   " + "   ".join(cells) + f"   {100 * a1:5.1f}% / {100 * b1:5.1f}%")

    print("\nSame, with 'named' taken from the caption text the model reads (30 s, at least 8 notes)")
    for g in GROUPS[:4]:
        yes = [i for i in range(N) if g in intext[i]]
        no = [i for i in range(N) if g not in intext[i]]
        a = np.mean([res[i][1][0].get(g, 0) >= 8 for i in yes])
        b = np.mean([res[i][1][0].get(g, 0) >= 8 for i in no])
        print(f"{g:16s} {len(yes):6d} {len(no):6d}   {100 * a:5.1f}% / {100 * b:5.1f}%")

    print("\nAll named groups (of the 12) play at least 8 notes, by how many the caption names")
    print(f"{'named groups':>12s} {'samples':>8s}   " + "   ".join(f"{lab:>7s}" for lab in LABELS))
    for k in (1, 2, 3, 4):
        idx = [i for i in range(N) if len(named[i]) == k]
        if idx:
            print(f"{k:12d} {len(idx):8d}   " + "   ".join(
                f"{100 * np.mean([all(res[i][j][0].get(g, 0) >= 8 for g in named[i]) for i in idx]):6.1f}%" for j in range(len(STOPS))))

    print("\nSolo captions that name exactly one of the 12 groups (30 s)")
    print(f"{'group':16s} {'samples':>8s} {'plays 8+':>9s} {'share of pitched notes':>23s} {'only pitched instrument':>24s} {'median instruments':>19s}")
    for g in GROUPS:
        idx = [i for i in range(N) if solo[i] and named[i] == {g}]
        if len(idx) < 20:
            continue
        plays = np.mean([res[i][1][0].get(g, 0) >= 8 for i in idx])
        share = np.mean([res[i][1][0].get(g, 0) / res[i][1][1] if res[i][1][1] else 0 for i in idx])
        only = np.mean([res[i][1][1] > 0 and res[i][1][0].get(g, 0) == res[i][1][1] for i in idx])
        med = np.median([res[i][1][2] for i in idx])
        print(f"{g:16s} {len(idx):8d} {100 * plays:8.1f}% {100 * share:22.1f}% {100 * only:23.1f}% {med:19.0f}")


if __name__ == "__main__":
    main()
