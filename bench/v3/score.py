"""Benchmark v3: score a model's outputs. Pass rate by stop time, as in v2, on v3's items.

  python bench/v3/score.py --tag NAME --outputs "bench/oscar/outputs/V0_RUN/out_*.jsonl"
                                                "bench/oscar/outputs/V3_RANGE_RUN/out_*.jsonl"
      [--stops 5 10 15 20 30 45 60 90] [--workers 8]

A v3 result needs two sets of outputs from the same model: its v0 / v2 run (15,000 prompts; only the 7,000 of
the combinations without a range are used, the rest are skipped by id) and a run on bench/v3/main_range.jsonl
(the 8,000 prompts with a per-instrument range). Writes bench/v3/results/<tag>.txt and .json (by_time.py also
leaves its copy in bench/v0/results), <tag>_range.txt (the range by number of restricted instruments, instrument
and kind) and <tag>_instruments.txt (instrument following: do the instruments the caption names play).
"""

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V0 = HERE.parent / "v0"


def main():
    args = sys.argv[1:]
    if "--tag" not in args or "--outputs" not in args:
        sys.exit(__doc__)
    tag = args[args.index("--tag") + 1]
    i = args.index("--outputs") + 1
    outs = []
    while i < len(args) and not args[i].startswith("--"):
        outs.append(args[i])
        i += 1
    items = str(HERE / "main.jsonl")
    for cmd in ([sys.executable, str(V0 / "by_time.py"), *args, "--items", items],
                [sys.executable, str(HERE / "range_report.py"), "--outputs", *outs, "--items", items, "--tag", tag],
                [sys.executable, str(HERE / "instrument_report.py"), "--outputs", *outs, "--items", items, "--tag", tag]):
        done = subprocess.run(cmd)
        if done.returncode:
            sys.exit(done.returncode)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    for ext in ("txt", "json"):
        shutil.copyfile(V0 / "results" / f"{tag}_by_time.{ext}", out / f"{tag}.{ext}")
    print(f"wrote {out / (tag + '.txt')}, .json, {tag}_range.txt and {tag}_instruments.txt")


if __name__ == "__main__":
    main()
