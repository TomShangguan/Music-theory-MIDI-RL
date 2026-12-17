"""Benchmark v2: score a model's outputs. The result is the pass rate as a function of the stop time.

  python bench/v2/score.py --outputs "bench/oscar/outputs/RUN/out_*.jsonl" --tag RUN
      [--stops 5 10 15 20 30 45 60 90] [--items bench/v0/main.jsonl] [--workers 8] [--limit N]

v2 keeps v0's prompts, constraints, gate and checks (bench/v0/prompts.py, reward.py, main.jsonl) and changes
what is reported: every 2,046-token sample is cut at each stop time and scored, so there is no single headline
number (SPEC.md). The scoring itself is bench/v0/by_time.py; this runs it with v2's defaults and puts the
result in bench/v2/results/<tag>.txt and <tag>.json (by_time.py also leaves its copy in bench/v0/results,
where the comparison and chart scripts read it).
"""

import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V0 = HERE.parent / "v0"
MAIN_STOPS = (10, 20, 30)          # the stops to quote first; the RL reward averages the same three


def main():
    args = sys.argv[1:]
    if "--tag" not in args or "--outputs" not in args:
        sys.exit(__doc__)
    tag = args[args.index("--tag") + 1]
    done = subprocess.run([sys.executable, str(V0 / "by_time.py"), *args])
    if done.returncode:
        sys.exit(done.returncode)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    for ext in ("txt", "json"):
        shutil.copyfile(V0 / "results" / f"{tag}_by_time.{ext}", out / f"{tag}.{ext}")
    print(f"wrote {out / (tag + '.txt')} and .json")


if __name__ == "__main__":
    main()
