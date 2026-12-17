"""Print a few rows of a build_sft.py file without their tokens.

  python bench/sft/peek_rows.py ROWS.jsonl [--n 6] [--seed 0] [--scan 20000]

Shows, from the first --scan rows, --n random rows of each kind: range-cut rows, rows whose range is not one of
the benchmark's own, other rows with a range, and rows without one although some other label is stated.
"""

import argparse
import json
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scan", type=int, default=20000)
    a = ap.parse_args()
    kinds = {"range-cut row": [], "range off the benchmark's grid": [], "range, not a cut row": [], "no range": []}
    with open(a.rows, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if i >= a.scan:
                break
            r = json.loads(line[:line.index(', "tokens"')] + "}")
            if "range" not in r["params"]:
                kind = "no range" if r["k"] else None
            elif not r["stats"]["range_in_grid"]:
                kind = "range off the benchmark's grid"
            else:
                kind = "range-cut row" if r.get("cut") else "range, not a cut row"
            if kind:
                kinds[kind].append(r)
    rng = random.Random(a.seed)
    for kind, rows in kinds.items():
        print(f"\n== {kind}: {len(rows)} of the first {a.scan} rows")
        for r in rng.sample(rows, min(a.n, len(rows))):
            s = r["stats"]
            print(f"{r['id']}  length {r['length']}  cut {r.get('cut')}  edit {r['edit']}  span {s['span']}  fits to {s.get('range_fit')}"
                  f"  true {','.join(s['true'])}\n   {r['prompt']}")


if __name__ == "__main__":
    main()
