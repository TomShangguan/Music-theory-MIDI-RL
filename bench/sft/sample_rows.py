"""Draw a seeded random sample of rows from a token file, a fixed number per split, without loading the file.

  python bench/sft/sample_rows.py TOKENS.jsonl --out SAMPLE.jsonl [--train 6400] [--val 640] [--seed 0]

One pass over the file (reservoir sampling per split); the kept rows are written in file order. A line's split is
taken from the text '"split": "val"' and checked again on the parsed rows that are kept. Prints how many rows each
split has in the whole file and the sample's mean row length, which estimates the tokens in one pass over the file.
"""

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=6400)
    ap.add_argument("--val", type=int, default=640)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    want = {"train": a.train, "val": a.val}
    rng = {s: random.Random(f"{a.seed}|{s}") for s in want}
    kept = {s: [] for s in want}
    seen = Counter()
    with open(Path(a.rows).expanduser(), "rb") as fh:
        for i, line in enumerate(fh):
            s = "val" if b'"split": "val"' in line else "train"
            seen[s] += 1
            if len(kept[s]) < want[s]:
                kept[s].append((i, line))
            else:
                j = rng[s].randrange(seen[s])
                if j < want[s]:
                    kept[s][j] = (i, line)
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    ids, labels, n = Counter(), Counter(), Counter()
    with open(out, "wb") as fo:
        for s in want:
            for i, line in kept[s]:
                if json.loads(line)["split"] != s:
                    sys.exit(f"line {i + 1}: split read as {s} from the text, but the row says otherwise")
        for i, line in sorted(kept["train"] + kept["val"]):
            r = json.loads(line)
            n[r["split"]] += 1
            ids[r["split"]] += len(r["input_ids"])
            labels[r["split"]] += len(r["input_ids"]) - r["n_prompt"]
            fo.write(line if line.endswith(b"\n") else line + b"\n")
    for s in want:
        if not n[s]:
            continue
        mean = ids[s] / n[s]
        print(f"{s}: {seen[s]} rows in the file, {n[s]} sampled; mean row {mean:.1f} ids "
              f"({labels[s] / n[s]:.1f} after the prompt); one pass over the file is about {mean * seen[s]:,.0f} ids")
    print(f"wrote {sum(n.values())} rows to {out}")


if __name__ == "__main__":
    main()
