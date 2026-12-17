#!/usr/bin/env python3
"""Benchmark v3: paired 95% intervals between two models, prompt by prompt (made for the full-data SFT model and its
RL run, next to sft_v0 and its RL run).

  python3 scripts/46_bench_v3_paired.py NAME=TAG [NAME=TAG ...] --pair A:B [--pair C:D ...] \\
      [--persample DIR ...] [--scores DIR ...] [--stops 10 20 30 full] [--out FILE.md]

NAME=TAG: a model's name in the tables and its tag (v3_<model>, as train/bench_v3_score.sh names the reports).
Its rows come from train/bench_v3_persample.py (<persample dir>/<tag>.jsonl, the first dir that has it); at every
stop their means must be the scorer's own numbers (<scores dir>/<tag>.json: gate, all met and its chance level, by
number of constraints, by combination, by type), or the script stops. All models must answer the same prompts in the
same order. For each pair A:B: each model's rate (chance level in brackets: the same sample checked against another
prompt's values) and the mean per-prompt difference A - B in points with its 95% interval (the prompts resampled
1,000 times with replacement, seed 0, as paired() in train/rl_v3_report.py), for
  the gate passed at 20 s (a sample that fails it meets no constraint), and failed for having under 16 pitched notes;
  all met, at each stop;
  all met above chance: per prompt (met - met against the other values) of A minus the same of B, at each stop;
  at 20 s: all met with 1, 2, 3 or 4 constraints, each type alone (the prompts that have it), and each type alone
  above chance (the same per-prompt difference as above, for that type).
Standard library + numpy; reads only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FAMS = ("key", "range", "polyphony", "intervals")    # the scorer's order
BOOT = 1000
MIN_NOTES = 16          # the gate's least number of pitched notes (bench/v0/reward.py MIN_NOTES)


def find(dirs: list[Path], name: str) -> Path:
    for d in dirs:
        if (d / name).exists():
            return d / name
    sys.exit(f"[46] no {name} in {', '.join(map(str, dirs))}")


def load(tag: str, pdirs: list[Path], sdirs: list[Path], stops: list[str]) -> dict:
    """{ids, k, combo, stops: {stop: {all, other, type, type_other}}} as arrays in prompt order, checked against the
    scorer's report."""
    rep = json.loads(find(sdirs, f"{tag}.json").read_text(encoding="utf-8"))["stops"]
    rows = [json.loads(line) for line in open(find(pdirs, f"{tag}.jsonl"), encoding="utf-8") if line.strip()]
    k = np.array([r["k"] for r in rows])
    combo = np.array([r["combo"] for r in rows])
    out = {"ids": [r["id"] for r in rows], "k": k, "combo": combo, "stops": {}}
    same = lambda x, y: abs(x - y) < 1e-9  # noqa: E731
    for s in stops:
        st = [r["stops"][s] for r in rows]   # [gate, pitched, last onset, all met, all met (other), {type: [met, partial, other]}, ...]
        P = {"gate": np.array([x[0] for x in st], float),
             "few": np.array([(not x[0]) and x[1] < MIN_NOTES for x in st], float),
             "all": np.array([x[3] for x in st], float), "other": np.array([x[4] for x in st], float),
             "type": {f: np.array([np.nan if x[5].get(f) is None else float(x[5][f][0]) for x in st]) for f in FAMS},
             "type_other": {f: np.array([np.nan if x[5].get(f) is None else float(x[5][f][2]) for x in st]) for f in FAMS}}
        b = rep[s]
        ok = [same(P["gate"].mean(), b["gate"]), same(P["all"].mean(), b["pass"]), same(P["other"].mean(), b["pass_shuffled"])]
        ok += [same(P["all"][k == n].mean(), b["by_k"][str(n)]) and same(P["other"][k == n].mean(), b["by_k_shuffled"][str(n)])
               for n in (1, 2, 3, 4)]
        ok += [same(P["all"][combo == c].mean(), v) for c, v in b["by_combo"].items()]
        ok += [same(np.nanmean(P["type"][f]), b["type"][f]["pass"]) and same(np.nanmean(P["type_other"][f]), b["type"][f]["shuffled"])
               and int((~np.isnan(P["type"][f])).sum()) == b["type"][f]["n"] for f in FAMS]
        if not all(ok):
            sys.exit(f"[46] {tag}, stop {s}: the per-prompt rows do not give the scorer's numbers")
        out["stops"][s] = P
    return out


def paired(x: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """Mean per-prompt difference in points and its 95% interval (train/rl_v3_report.py's paired(), unchanged)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    means = np.concatenate([x[rng.integers(0, n, size=(min(200, BOOT - s), n))].mean(axis=1) for s in range(0, BOOT, 200)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return 100 * float(x.mean()), 100 * float(lo), 100 * float(hi)


def ci(d: tuple[float, float, float]) -> str:
    m, lo, hi = d
    star = "" if lo <= 0 <= hi else " *"
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]{star}"


def rate(met: np.ndarray, oth: np.ndarray) -> str:
    return f"{100 * np.nanmean(met):.1f} ({100 * np.nanmean(oth):.1f})"


def stop_name(s: str) -> str:
    return "whole sample" if s == "full" else f"{s} s"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("models", nargs="+", help="NAME=TAG")
    ap.add_argument("--pair", action="append", required=True, help="A:B, two NAMEs; the difference is A - B")
    ap.add_argument("--persample", nargs="+", type=Path,
                    default=[ROOT / "runs" / "bench_v3" / "persample", ROOT / "runs" / "bench_v3_full" / "persample"])
    ap.add_argument("--scores", nargs="+", type=Path,
                    default=[ROOT / "runs" / "bench_v3" / "scores", ROOT / "runs" / "bench_v3_full" / "scores"])
    ap.add_argument("--stops", nargs="+", default=["10", "20", "30", "full"])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    if "20" not in a.stops:
        sys.exit("[46] --stops must include 20")
    tags = dict(m.split("=", 1) for m in a.models)
    pairs = [tuple(p.split(":", 1)) for p in a.pair]
    for p in pairs:
        if len(p) != 2 or any(x not in tags for x in p):
            sys.exit(f"[46] --pair {':'.join(p)}: both names must be among {', '.join(tags)}")
    M = {name: load(tag, a.persample, a.scores, a.stops) for name, tag in tags.items()}
    first = next(iter(M.values()))
    for name, m in M.items():
        if m["ids"] != first["ids"]:
            sys.exit(f"[46] {name} does not answer the same prompts in the same order")

    L = ["# Benchmark v3: paired differences, prompt by prompt", "",
         f"{len(first['ids']):,} prompts. Rates in %, chance level in brackets (the same sample checked against another "
         "prompt's values of the same type). Differences in points with 95% intervals: the prompts resampled 1,000 "
         "times (seed 0); * = the interval excludes 0. Above chance: per prompt, (met - met against the other values) "
         "of one model minus the other's.", "",
         "Models: " + ", ".join(f"{n} = {t}" for n, t in tags.items()) + ".", ""]
    for A, B in pairs:
        L += [f"## {A} vs {B}", "", f"| | {A} | {B} | {A} − {B} |", "|---|---:|---:|---|"]
        ga, gb = M[A]["stops"]["20"]["gate"], M[B]["stops"]["20"]["gate"]
        L.append(f"| gate passed, 20 s | {100 * ga.mean():.1f} | {100 * gb.mean():.1f} | {ci(paired(ga - gb))} |")
        fa, fb = M[A]["stops"]["20"]["few"], M[B]["stops"]["20"]["few"]
        L.append(f"| gate failed with under {MIN_NOTES} pitched notes, 20 s | {100 * fa.mean():.1f} | {100 * fb.mean():.1f} | "
                 f"{ci(paired(fa - fb))} |")
        for s in a.stops:
            pa, pb = M[A]["stops"][s], M[B]["stops"][s]
            L.append(f"| all constraints met, {stop_name(s)} | {rate(pa['all'], pa['other'])} | "
                     f"{rate(pb['all'], pb['other'])} | {ci(paired(pa['all'] - pb['all']))} |")
        for s in a.stops:
            pa, pb = M[A]["stops"][s], M[B]["stops"][s]
            L.append(f"| above chance, {stop_name(s)} | {100 * (pa['all'] - pa['other']).mean():+.1f} | "
                     f"{100 * (pb['all'] - pb['other']).mean():+.1f} | "
                     f"{ci(paired((pa['all'] - pa['other']) - (pb['all'] - pb['other'])))} |")
        pa, pb = M[A]["stops"]["20"], M[B]["stops"]["20"]
        for n in (1, 2, 3, 4):
            m = first["k"] == n
            L.append(f"| 20 s, {n} constraint{'s' if n > 1 else ''} ({int(m.sum()):,} prompts) | "
                     f"{rate(pa['all'][m], pa['other'][m])} | {rate(pb['all'][m], pb['other'][m])} | "
                     f"{ci(paired(pa['all'][m] - pb['all'][m]))} |")
        for f in FAMS:
            m = ~np.isnan(pa["type"][f])
            L.append(f"| 20 s, {f} alone ({int(m.sum()):,} prompts) | {rate(pa['type'][f][m], pa['type_other'][f][m])} | "
                     f"{rate(pb['type'][f][m], pb['type_other'][f][m])} | {ci(paired(pa['type'][f][m] - pb['type'][f][m]))} |")
        for f in FAMS:
            m = ~np.isnan(pa["type"][f])
            xa, xb = pa["type"][f][m] - pa["type_other"][f][m], pb["type"][f][m] - pb["type_other"][f][m]
            L.append(f"| 20 s, {f} alone above chance | {100 * xa.mean():+.1f} | {100 * xb.mean():+.1f} | {ci(paired(xa - xb))} |")
        L.append("")
    text = "\n".join(L)
    print(text)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
        print(f"[46] wrote {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
