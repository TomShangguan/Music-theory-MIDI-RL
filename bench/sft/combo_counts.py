"""Count the rows of a build_sft.py file by what is true for them and by what their prompt states.

  python bench/sft/combo_counts.py ROWS.jsonl --out COUNTS.json

One entry per (length, edit, cut, split, true types, polyphony limit, stated types) with its number of rows.
The polyphony limit is the tightest of the benchmark's limits that holds (1, 4 or 8), or null when none does.
Reads the rows without their tokens. combo_plan.py turns these counts into a plan for build_sft.py.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "v0"))
import prompts as P  # noqa: E402


def row_class(r):
    true = [f for f in P.FAMILIES if f in r["stats"]["true"]]
    limit = None
    if "polyphony" in true:
        limit = 1 if r["edit"] else next(x for x in P.POLYPHONY_LIMITS if r["stats"]["poly_worst"] <= x)
    return (r["length"], r["edit"] or "", r.get("cut") or "", r["split"], "+".join(true), limit, "+".join(r["families"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n = Counter()
    with open(a.rows, encoding="utf-8") as fh:
        for line in fh:
            n[row_class(json.loads(line[:line.rindex(', "tokens"')] + "}"))] += 1
    names = ["length", "edit", "cut", "split", "true", "limit", "stated"]
    out = [dict(zip(names, k), n=v) for k, v in sorted(n.items(), key=lambda kv: [str(x) for x in kv[0]])]
    Path(a.out).write_text(json.dumps({"rows": a.rows, "total": sum(n.values()), "classes": out}))
    print(f"{sum(n.values())} rows in {len(out)} classes -> {a.out}")


if __name__ == "__main__":
    main()
