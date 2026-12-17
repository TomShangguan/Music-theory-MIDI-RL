"""Join stripped-caption files into one, checking that no caption appears twice.

  python bench/sft/join_captions.py A.jsonl B.jsonl ... --out ALL.jsonl [--expect N]

Rows are written in the order given. Stops if a caption_id repeats, a row has no "stripped" text, or the total
is not --expect.
"""

import argparse
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--expect", type=int)
    a = ap.parse_args()
    seen, n = set(), 0
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fo:
        for path in a.files:
            k = 0
            for line in open(Path(path).expanduser(), encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                cid = str(r["caption_id"])
                if cid in seen:
                    sys.exit(f"caption {cid} appears twice (second time in {path})")
                if not (r.get("stripped") or "").strip():
                    sys.exit(f"caption {cid} in {path} has no stripped text")
                seen.add(cid)
                fo.write(line if line.endswith("\n") else line + "\n")
                k += 1
            print(f"{k:7d} captions from {path}")
            n += k
    print(f"{n:7d} captions in {out}")
    if a.expect is not None and n != a.expect:
        sys.exit(f"expected {a.expect} captions, found {n}")


if __name__ == "__main__":
    main()
