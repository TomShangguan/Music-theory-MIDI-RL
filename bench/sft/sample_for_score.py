"""Sample training rows so the benchmark scorer (bench/v0/by_time.py) can score the training set like a model.

  python bench/sft/sample_for_score.py --data bench/sft/export/sft_v5.jsonl --out bench/oscar/outputs/train_sft_v5_2046
      [--length 2046] [--n 15000] [--seed 0]
Keeps train rows of one token length that carry at least one constraint (the benchmark has no caption-only item).
Writes items.jsonl (the rows without tokens), out_0of1.jsonl (id, tokens) and captions.jsonl (caption ids for the
scorer's single-line grouping, which is not used for these rows). Then:
  python bench/v0/by_time.py --tag NAME --items OUT/items.jsonl --outputs OUT/out_0of1.jsonl --captions OUT/captions.jsonl
"""
import argparse
import json
import random
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=int, default=2046)
    ap.add_argument("--n", type=int, default=15000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    keep = []
    with open(a.data, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            head = line[:400]                                  # id, split, combo, k, families come first
            if '"split": "train"' not in head or '"families": []' in head:
                continue
            r = json.loads(line)
            if r["length"] == a.length and r["families"]:
                keep.append(i)
    rng = random.Random(a.seed)
    chosen = set(rng.sample(keep, min(a.n, len(keep))))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n, seen = 0, set()
    with open(a.data, encoding="utf-8") as fh, open(out / "items.jsonl", "w", encoding="utf-8", newline="\n") as fi, \
            open(out / "out_0of1.jsonl", "w", encoding="utf-8", newline="\n") as fo, \
            open(out / "captions.jsonl", "w", encoding="utf-8", newline="\n") as fc:
        for i, line in enumerate(fh):
            if i not in chosen:
                continue
            r = json.loads(line)
            tokens = r.pop("tokens")
            fi.write(json.dumps(r) + "\n")
            fo.write(json.dumps({"id": r["id"], "sample": 0, "tokens": tokens, "n_tokens": len(tokens)}) + "\n")
            if r["caption_id"] not in seen:
                seen.add(r["caption_id"])
                fc.write(json.dumps({"caption_id": r["caption_id"], "stripped": r["caption"]}) + "\n")
            n += 1
    print(f"{len(keep)} train rows of length {a.length} with constraints; wrote {n} to {out}")


if __name__ == "__main__":
    main()
