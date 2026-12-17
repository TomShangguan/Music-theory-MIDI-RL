"""Extract the MidiCaps test split (test_set == true) from train.json.

  python midicaps_test.py ~/scratch/midicaps/train.json midicaps_test_raw.jsonl
"""

import json
import sys
from collections import Counter
from pathlib import Path

src, dst = sys.argv[1], sys.argv[2]
n = 0
tempo_words, ts = Counter(), Counter()
rows = []
for line in open(src, encoding="utf-8"):
    d = json.loads(line)
    n += 1
    if not d.get("test_set"):
        continue
    tempo_words[d.get("tempo_word")] += 1
    ts[d.get("time_signature")] += 1
    rows.append({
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
    })
with open(dst, "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
ids = Counter(r["caption_id"] for r in rows)
print(f"{n} rows, {len(rows)} test rows, {len(ids)} unique ids, dup ids {sum(v > 1 for v in ids.values())}")
print("tempo_word:", tempo_words.most_common())
print("time_signature:", ts.most_common())
n_instr = Counter(len(r["instrument_summary"] or []) for r in rows)
print("instrument_summary sizes:", sorted(n_instr.items()))
