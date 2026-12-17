"""Does a model play one note at a time because the prompt asks for it, or because the caption is a solo caption?

  python bench/v0/limit1_check.py --run NAME=OUT.jsonl [OUT2.jsonl ...] [--run NAME2=...] [--lengths 192 384 768]
      [--items bench/v0/main.jsonl] [--captions bench/oscar/captions/midicaps_test_stripped_qwen38_27b.jsonl]

The benchmark gives every limit-1 item a solo caption (one pitched instrument), so a high limit-1 pass rate could
come from the caption alone. This checks every sample's first N tokens against a limit of 1 note per instrument,
whatever the prompt asked, and groups the samples by caption (solo or not) and by what the prompt said about
polyphony: limit 1, limit 4 or 8, or nothing. A sample that fails the gate fails. If the limit-1 sentence matters,
solo captions with the sentence pass far more often than solo captions without it.
"""

import argparse
import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompts as P  # noqa: E402
import reward as R  # noqa: E402

LIMIT1 = {"max": 1, "scope": "instrument"}


def work(job):
    tokens, item, lengths = job
    out = []
    for n in lengths:
        tk = tokens[:n]
        if not R.score(tk, item)["gate"]:
            out.append(False)
            continue
        # every sample is checked per instrument, also when its own prompt has no polyphony sentence
        notes, parts, _, _ = R.parsed(tk, {**item, "params": {"polyphony": LIMIT1}})
        out.append(bool(R.run_check("polyphony", LIMIT1, notes, parts)[0]))
    return out


def group(item, solo):
    m = item["params"].get("polyphony", {}).get("max")
    asked = "limit 1 asked" if m == 1 else "limit 4 or 8 asked" if m else "no polyphony sentence"
    return ("solo caption" if solo else "other caption"), asked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", nargs="+", required=True, metavar="NAME=OUT.jsonl")
    ap.add_argument("--items", default=str(HERE / "main.jsonl"))
    ap.add_argument("--captions", default=str(HERE.parent / "oscar" / "captions" / "midicaps_test_stripped_qwen38_27b.jsonl"))
    ap.add_argument("--lengths", type=int, nargs="+", default=[192, 384, 768])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    items = {it["id"]: it for it in R.load_jsonl(a.items)}
    solo = {str(c["caption_id"]): c["n_pitched"] <= 1 for c in P.load_captions(a.captions)}
    missing = sum(1 for it in items.values() if str(it["caption_id"]) not in solo)
    if missing:
        sys.exit(f"{missing} items have a caption that is not in {a.captions}")
    order = [("solo caption", "limit 1 asked"), ("solo caption", "limit 4 or 8 asked"), ("solo caption", "no polyphony sentence"),
             ("other caption", "limit 4 or 8 asked"), ("other caption", "no polyphony sentence")]
    for spec in a.run:
        name, first = spec[0].split("=", 1)
        outputs = [o for path in [first] + spec[1:] for o in R.load_jsonl(path)]
        jobs = [(o["tokens"], items[o["id"]], a.lengths) for o in outputs]
        with Pool(a.workers) as pool:
            res = pool.map(work, jobs, chunksize=64)
        by = defaultdict(list)
        for o, r in zip(outputs, res):
            it = items[o["id"]]
            by[group(it, solo[str(it["caption_id"])])].append(r)
        print(f"\n{name}: {len(outputs)} samples; share whose first N tokens have at most 1 note at a time per instrument")
        print(f"{'caption':<14} {'prompt':<22} {'samples':>8}" + "".join(f"{n:>8}" for n in a.lengths))
        for g in order + sorted(set(by) - set(order)):
            rows = by.get(g, [])
            if not rows:
                continue
            print(f"{g[0]:<14} {g[1]:<22} {len(rows):>8}" + "".join(f"{100 * sum(r[j] for r in rows) / len(rows):>7.1f}%" for j in range(len(a.lengths))))


if __name__ == "__main__":
    main()
