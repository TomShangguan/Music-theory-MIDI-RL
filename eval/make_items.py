"""Pick N benchmark v3 items with distinct captions, spread over the constraint combinations,
and write them as gen_vllm.py inputs: caption only and caption + constraint.

  python make_items.py --items ~/vmtr/bench/v3/main.jsonl --n 2000 --out DIR

DIR/items_constraint.jsonl  the original items (prompt = caption + constraint sentences)
DIR/items_caption.jsonl     same items, id + "_cap", prompt = caption only
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(Path(a.items).expanduser())]
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    by_combo = defaultdict(list)
    for r in rows:
        by_combo[r["combo"]].append(r)
    combos = sorted(by_combo)

    seen, picked = set(), []
    while len(picked) < a.n and any(by_combo.values()):
        for c in combos:  # round robin over combinations, one distinct caption at a time
            while by_combo[c]:
                r = by_combo[c].pop()
                if r["caption_id"] not in seen:
                    seen.add(r["caption_id"])
                    picked.append(r)
                    break
            if len(picked) >= a.n:
                break

    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "items_constraint.jsonl", "w") as f:
        for r in picked:
            f.write(json.dumps(r) + "\n")
    with open(out / "items_caption.jsonl", "w") as f:
        for r in picked:
            f.write(json.dumps({"id": r["id"] + "_cap", "caption_id": r["caption_id"], "prompt": r["caption"]}) + "\n")
    counts = defaultdict(int)
    for r in picked:
        counts[r["combo"]] += 1
    print(f"picked {len(picked)} items, {len(seen)} distinct captions, from {len(rows)}")
    for c in combos:
        print(f"  {c}: {counts[c]}")


if __name__ == "__main__":
    main()
