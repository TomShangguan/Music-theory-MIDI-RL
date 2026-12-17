"""What would a tolerant key rule ("at least T% of the notes are in the key") do on real clips? (CPU study, 2026-12-02)

  python bench/sft/key_tolerance.py SFT.jsonl META.json MAX_ROWS

Reads the unedited rows of an SFT set (real clips: the opening of a MidiCaps file) and MidiCaps' own key for
each file (META = MidiCaps' train.json). The share of a clip's pitched notes in a key counts notes, as the
benchmark's partial score for key does; a minor key is its natural minor scale (the notes of its relative major).
For the full-length clips with a MidiCaps key, at each threshold T:
  labelled key   the clip passes "at least T% in the key MidiCaps names"
  a fifth away   it passes for the key a fifth above or below (6 of 7 notes shared), mean of the two
  another key    it passes for one of the 11 other scales, drawn at random: chance
Then, for every clip and length, the share that some scale holds at each threshold: how many clips could carry a
key sentence in an SFT set.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_sft as B  # noqa: E402
import reward as R  # noqa: E402

MAJOR = (0, 2, 4, 5, 7, 9, 11)
SETS = [[(k + d) % 12 for d in MAJOR] for k in range(12)]        # scale number k = the major scale on pitch class k
THRESHOLDS = (100, 95, 90, 85, 80)


def shares(tokens):
    """Share of the pitched notes in each of the 12 scales, or None without notes."""
    notes = R.parse_tokens(tokens)[0]
    if len(notes) < R.MIN_NOTES:
        return None
    h = np.bincount(np.array([n.pitch for n in notes]) % 12, minlength=12)
    return np.array([h[s].sum() for s in SETS]) / h.sum()


def main():
    sft, meta_path, max_rows = sys.argv[1], sys.argv[2], int(sys.argv[3])
    key = {}
    for line in open(Path(meta_path).expanduser(), encoding="utf-8"):
        if line[:1] != "{":
            continue
        o = json.loads(line.rstrip().rstrip(","))
        k = B.parse_key(o.get("key"))
        if k:
            key[Path(o.get("location", "")).stem] = (k[0] + 3) % 12 if k[1] == "minor" else k[0]
    rng = random.Random(0)
    lab, fifth, other, best_is_label = [], [], [], []
    by_len = defaultdict(list)
    rows = 0
    with open(sft, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("edit"):
                continue
            s = shares(r["tokens"])
            if s is None:
                continue
            by_len[r["length"]].append(s.max())
            k = key.get(str(r["caption_id"]))
            if r["length"] == 2046 and k is not None:
                lab.append(s[k])
                fifth.append((s[(k + 7) % 12], s[(k + 5) % 12]))
                other.append(s[rng.choice([x for x in range(12) if x != k])])
                best_is_label.append(s[k] >= s.max() - 1e-12)
            rows += 1
            if rows >= max_rows:
                break
    lab, fifth, other = np.array(lab), np.array(fifth), np.array(other)
    print(f"{sft}: {rows} unedited rows read; {len(lab)} full-length clips with a MidiCaps key")
    print(f"share of notes in the labelled key: median {100 * np.median(lab):.1f}%, lower quartile {100 * np.percentile(lab, 25):.1f}%, "
          f"10th percentile {100 * np.percentile(lab, 10):.1f}%")
    print(f"the labelled key is the best-fitting scale (or ties for it) in {100 * np.mean(best_is_label):.1f}% of clips")
    print(f"\n{'at least':>9s} {'labelled key':>13s} {'a fifth away':>13s} {'another key':>12s}")
    for t in THRESHOLDS:
        x = t / 100 - 1e-9
        print(f"{t:8d}% {100 * np.mean(lab >= x):12.1f}% {100 * np.mean(fifth >= x):12.1f}% {100 * np.mean(other >= x):11.1f}%")
    print("\nClips for which some scale holds at least T% of the notes (could carry a key sentence), by length")
    print(f"{'length':>7s} {'clips':>8s} " + " ".join(f"{str(t) + '%':>7s}" for t in THRESHOLDS))
    for L in sorted(by_len):
        if len(by_len[L]) < 0.02 * rows:
            continue
        b = np.array(by_len[L])
        print(f"{L:7d} {len(b):8d} " + " ".join(f"{100 * np.mean(b >= t / 100 - 1e-9):6.1f}%" for t in THRESHOLDS))


if __name__ == "__main__":
    main()
