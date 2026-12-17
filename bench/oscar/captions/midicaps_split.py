"""Extract a MidiCaps split from train.json, optionally deduped and sampled. Same fields as midicaps_test.py.

  # test split (test_set == true), as midicaps_test.py writes it
  python midicaps_split.py ~/scratch/midicaps/train.json midicaps_test_raw.jsonl --split test
  # 10,000 train captions for the RL environment
  python midicaps_split.py ~/scratch/midicaps/train.json midicaps_train10k_raw.jsonl --split train --sample 10000 --seed 0
  # every other train caption, in random order (for the larger fine-tuning set)
  python midicaps_split.py ~/scratch/midicaps/train.json midicaps_train_rest_raw.jsonl --split train \
         --exclude midicaps_train10k_raw.jsonl --shuffle --seed 0

--split train takes the rows with test_set false, keeps the first row per caption_id (the file stem) and drops
every caption_id that also appears in the test split. --sample N then sorts by caption_id and draws N rows with
random.Random(seed).sample; they are written in draw order, so any prefix of the file is itself a random sample.
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path


def row(d):
    return {
        "caption_id": Path(d["location"]).stem,
        "location": d["location"],
        "original": d["caption"],
        "instrument_summary": d.get("instrument_summary"),
        "instrument_numbers_sorted": d.get("instrument_numbers_sorted"),
        "genre": d.get("genre"),
        "mood": d.get("mood"),
        "key": d.get("key"),
        "time_signature": d.get("time_signature"),
        "tempo": d.get("tempo"),
        "tempo_word": d.get("tempo_word"),
        "chord_summary": d.get("chord_summary"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--split", choices=["test", "train"], required=True)
    ap.add_argument("--sample", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--exclude", nargs="+", default=[], help="jsonl files whose caption_ids are left out (e.g. an earlier sample)")
    ap.add_argument("--shuffle", action="store_true",
                    help="sort by caption_id, then random.Random(seed).shuffle: any prefix of the file is a random sample")
    a = ap.parse_args()

    n = 0
    rows, test_ids = [], set()
    for line in open(a.src, encoding="utf-8"):
        d = json.loads(line)
        n += 1
        if d.get("test_set"):
            test_ids.add(Path(d["location"]).stem)
        if bool(d.get("test_set")) == (a.split == "test"):
            rows.append(row(d))
    print(f"{n} rows, {len(rows)} {a.split} rows, {len({r['caption_id'] for r in rows})} unique ids")

    if a.split == "train":
        seen, kept = set(), []
        for r in rows:
            if r["caption_id"] not in seen:
                seen.add(r["caption_id"])
                kept.append(r)
        n_dup = len(rows) - len(kept)
        rows = [r for r in kept if r["caption_id"] not in test_ids]
        print(f"dropped {n_dup} duplicate ids and {len(kept) - len(rows)} ids also in the test split -> {len(rows)} rows")

    if a.exclude:
        gone = {json.loads(line)["caption_id"] for p in a.exclude for line in open(p, encoding="utf-8") if line.strip()}
        before = len(rows)
        rows = [r for r in rows if r["caption_id"] not in gone]
        print(f"excluded {before - len(rows)} rows whose caption_id is in {a.exclude} ({len(gone)} ids) -> {len(rows)} rows")

    if a.shuffle:
        rows.sort(key=lambda r: r["caption_id"])
        random.Random(a.seed).shuffle(rows)
        print(f"shuffled with random.Random({a.seed}).shuffle, first ids {[r['caption_id'][:8] for r in rows[:3]]}")

    if a.sample:
        rows.sort(key=lambda r: r["caption_id"])
        rows = random.Random(a.seed).sample(rows, a.sample)
        print(f"sampled {len(rows)} with random.Random({a.seed}).sample, first ids {[r['caption_id'][:8] for r in rows[:3]]}")

    with open(a.dst, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("tempo_word:", Counter(r["tempo_word"] for r in rows).most_common())
    print("time_signature:", Counter(r["time_signature"] for r in rows).most_common(8))
    print("instrument_summary sizes:", sorted(Counter(len(r["instrument_summary"] or []) for r in rows).items()))


if __name__ == "__main__":
    main()
