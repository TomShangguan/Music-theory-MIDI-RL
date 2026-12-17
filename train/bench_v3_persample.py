"""Benchmark v3, one row per sample: the teammate's by-time scorer's result for every sample at a few stop times.

The scorer (bench/v0/by_time.py) writes only means. Per sample, the report can also give the chance level of each
combination of constraints and paired 95% intervals between two models (resampling the prompts).

  python -B train/bench_v3_persample.py runs/bench_v3/v3_main_<model> [MORE_FOLDERS ...] [--stops 10 20 30]
      [--workers 4] [--out runs/bench_v3/persample] [--scores runs/bench_v3/scores]

Each folder holds one out_0of1.jsonl for all 15,000 prompts of bench/v3/main.jsonl. For it, this runs by_time.py's
own per-sample function (work) on the jobs by_time.py's main() builds: the same items, the same outputs in the same
order and the same chance values (random.Random(0), drawn in the same order), at the given stops plus the whole
sample ("full"). So the means of these rows are by_time.py's numbers. The script checks that against the scorer's
report <scores>/<tag>.json (from train/bench_v3_score.sh) with by_length.py's own summarize, and stops if any number
differs. Folder v3_main_<model> has tag v3_<model>. The bench code is imported read only (no .pyc written);
WORKERS pool processes (default 4); run it under nice.

Writes <out>/<tag>.jsonl, one line per sample, in the order of the outputs:
  {"id", "combo", "k", "poly": the requested polyphony limit or null, "solo": the caption names at most one pitched
   instrument, "stops": {"10": [gate, pitched notes, last onset s, all met, all met against the other values,
   {type: [met, partial, met against the other value]}, limit 4 met (polyphony prompts, else null),
   cut by the stop, events lost, single line], ..., "full": [...]}}
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
sys.dont_write_bytecode = True                  # the bench code is read only; also set in each worker (spawn)
sys.path.insert(0, str(BENCH / "v0"))
import by_time as BT  # noqa: E402
import prompts as P  # noqa: E402
import reward as R  # noqa: E402

CAPTIONS = BENCH / "oscar" / "captions" / "midicaps_test_stripped_qwen38_27b.jsonl"
ITEMS = BENCH / "v3" / "main.jsonl"


def same(a, b, path: str = "") -> list[str]:
    """Where two summaries differ (floats to 1e-12)."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}: keys {sorted(set(a) ^ set(b))}"] if set(a) != set(b) else []
        return out + [d for k in a if k in b for d in same(a[k], b[k], f"{path}/{k}")]
    if isinstance(a, float) or isinstance(b, float):
        ok = (a is None and b is None) or (a is not None and b is not None and
                                         (math.isclose(a, b, rel_tol=0, abs_tol=1e-12) or (math.isnan(a) and math.isnan(b))))
        return [] if ok else [f"{path}: {a} != {b}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def run(folder: Path, stops: list[float], workers: int, out_dir: Path, scores: Path):
    tag = "v3_" + folder.name.removeprefix("v3_main_")
    t0 = time.time()
    items = {it["id"]: it for it in R.load_jsonl(ITEMS)}
    solo = {str(c["caption_id"]): c["n_pitched"] <= 1 for c in P.load_captions(CAPTIONS)}
    outputs = [o for o in R.load_jsonl(folder / "out_0of1.jsonl") if o["id"] in items]
    rng = random.Random(0)                      # by_time.py's seed and draws
    pool = BT.chance_pools(items.values())
    st = list(stops) + [None]
    labels = [f"{s:g}" for s in stops] + ["full"]
    jobs = [(o["tokens"], items[o["id"]], {f: BT.chance_value(f, v, pool, rng) for f, v in items[o["id"]]["params"].items()}, st)
            for o in outputs]
    its = [j[1] for j in jobs]
    with Pool(workers) as pl:
        both = pl.map(BT.work, jobs, chunksize=50)

    # the check: by_time.py's own summary of these rows against its report
    d = BT.BL.summarize(its, [b[0] for b in both], labels)
    groups = [" / ".join(BT.line_group(it, solo[str(it["caption_id"])])) for it in its]
    for j, lab in enumerate(labels):
        ex = [b[1][j] for b in both]
        d[lab]["cut"] = float(np.mean([e[0] for e in ex]))                     # as by_time.py's main()
        d[lab]["lost_mean"] = float(np.mean([e[1] for e in ex]))
        d[lab]["line"] = {g: float(np.mean([e[2] for e, gg in zip(ex, groups) if gg == g])) for g in sorted(set(groups))}
        d[lab]["line_n"] = {g: groups.count(g) for g in sorted(set(groups))}
    ref = json.loads((scores / f"{tag}.json").read_text(encoding="utf-8"))
    if ref["samples"] != len(outputs):
        raise SystemExit(f"{tag}: {len(outputs)} samples, the report has {ref['samples']}")
    diffs = [x for lab in labels for x in same(d[lab], ref["stops"][lab], f"{tag}/{lab}")]
    if diffs:
        raise SystemExit("these rows do not give the scorer's numbers:\n  " + "\n  ".join(diffs[:20]))

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for it, (res, extra) in zip(its, both):
            row = {"id": it["id"], "combo": it["combo"], "k": it["k"],
                   "poly": it["params"].get("polyphony", {}).get("max"), "solo": solo[str(it["caption_id"])],
                   "stops": {lab: [r[0], r[1], r[2], r[3], r[4], {f: list(v) for f, v in r[5].items()}, r[6], *e]
                             for lab, r, e in zip(labels, res, extra)}}
            fh.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(f"{tag}: {len(outputs)} samples at {', '.join(labels)}; means equal {scores.name}/{tag}.json; "
          f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--stops", type=float, nargs="+", default=[10, 20, 30])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "bench_v3" / "persample")
    ap.add_argument("--scores", type=Path, default=ROOT / "runs" / "bench_v3" / "scores")
    a = ap.parse_args()
    for f in a.folders:
        if not (f / "out_0of1.jsonl").is_file():
            raise SystemExit(f"missing {f / 'out_0of1.jsonl'}")
    for f in a.folders:
        run(f.resolve(), a.stops, a.workers, a.out.resolve(), a.scores.resolve())


if __name__ == "__main__":
    main()
