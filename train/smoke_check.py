#!/usr/bin/env python
"""S1 smoke test verdict (train/jobs/smoke.sbatch). No torch; reads the files the smoke job wrote.

  runs/smoke/<job>/a/   20 steps without interruption (train_log.jsonl, checkpoints.tsv)
  runs/smoke/<job>/b/   the same run stopped after step 10 (--stop-after 10), then resumed to step 20
  runs/smoke/<job>/     gen_*.jsonl + metrics_*.md for 5 val windows

PASS needs: (1) A trained steps 1..20 and its val loss fell by > 0.01 from step 0 (the original model) to step 20
(same 279 val windows both times); (2) B attempt 1 ends at step 10, attempt 2 resumes after step 10 and reaches
step 20; (3) every generation file has the expected lines ({"id", "sample", "gen_ids", "eos"}) and its metrics file
exists. Also reported (not pass/fail): A's train loss per step with its label tokens, B's val loss at step 10, and
how far B's losses are from A's at steps 1-10 (same fresh start) and 11-20 (after the resume).
Why not the train loss: batches are length-grouped, so the label tokens per window change from step to step and the
step losses are not comparable (the first smoke run, job 9250627, with S1's sorted order -- every 50 steps from the
longest windows to shorter ones -- saw the train loss rise 1.24 -> 1.49 over steps 1-20; since the S2 review the
steps come in random order).

Usage: python train/smoke_check.py runs/smoke/<job> [--steps 20] [--stop 10] [--windows 5] [--samples 4]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


MIN_VAL_DROP = 0.01


def records(run: Path) -> list[dict]:
    with (run / "train_log.jsonl").open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def losses(recs: list[dict], key: str = "loss") -> dict[int, dict[int, float]]:
    """{attempt: {step: value}} of the log lines that have ``key`` (train loss, eval_token_loss, label_tokens)."""
    out: dict[int, dict[int, float]] = defaultdict(dict)
    for r in recs:
        if key in r and "event" not in r:
            out[int(r["attempt"])][int(r["step"])] = float(r[key])
    return dict(out)


def max_diff(x: dict[int, float], y: dict[int, float], steps: range) -> float | None:
    d = [abs(x[s] - y[s]) for s in steps if s in x and s in y]
    return max(d) if d else None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S1 smoke test verdict")
    ap.add_argument("job_dir")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--stop", type=int, default=10)
    ap.add_argument("--windows", type=int, default=5)
    ap.add_argument("--samples", type=int, default=4)
    a = ap.parse_args(argv)
    d = Path(a.job_dir)
    ok = True
    out = []

    ra, rb = records(d / "a"), records(d / "b")
    la, va, ta = (losses(ra, k).get(1, {}) for k in ("loss", "eval_token_loss", "label_tokens"))
    steps = sorted(la)
    vb = losses(rb, "eval_token_loss").get(1, {})
    if steps != list(range(1, a.steps + 1)):
        out.append(f"FAIL (1) run A logged steps {steps[:3]}...{steps[-3:]}; expected 1..{a.steps}")
        ok = False
    elif 0 not in va or a.steps not in va:
        out.append(f"FAIL (1) run A has no val loss at step 0 and step {a.steps} (val steps: {sorted(va) or 'none'})")
        ok = False
    else:
        fell = va[a.steps] < va[0] - MIN_VAL_DROP
        ok &= fell
        mid = f" (B at step {a.stop}: {vb[a.stop]:.4f})" if a.stop in vb else ""
        out.append(f"{'PASS' if fell else 'FAIL'} (1) val loss falls: step 0 (original model) {va[0]:.4f} -> "
                   f"step {a.steps} {va[a.steps]:.4f}{mid}")
    if steps:
        first, last = steps[:3], steps[-3:]
        mean = lambda xs, m: sum(m[s] for s in xs) / len(xs)  # noqa: E731
        tok = (f" ({mean(first, ta):,.0f} -> {mean(last, ta):,.0f} label tokens per step)"
               if all(s in ta for s in first + last) else "")
        out.append(f"     train loss, info only (length-grouped batches): first 3 steps {mean(first, la):.3f} -> "
                   f"last 3 {mean(last, la):.3f}{tok}")
        out.append("     A: " + " ".join(f"{s}:{la[s]:.3f}" + (f"/{ta[s]:.0f}" if s in ta else "") for s in steps))

    lb = losses(rb)
    b1, b2 = lb.get(1, {}), lb.get(2, {})
    resumed = bool(b1) and bool(b2) and max(b1) == a.stop and min(b2) > a.stop and max(b2) == a.steps
    ok &= resumed
    out.append(f"{'PASS' if resumed else 'FAIL'} (2) resume: attempt 1 steps {min(b1, default=None)}..{max(b1, default=None)}, "
               f"attempt 2 steps {min(b2, default=None)}..{max(b2, default=None)}")
    d1 = max_diff(la, b1, range(1, a.stop + 1))
    d2 = max_diff(la, b2, range(a.stop + 1, a.steps + 1))
    fmt = lambda v: "n/a" if v is None else f"{v:.4f}"  # noqa: E731
    out.append(f"     |B - A| max: steps 1-{a.stop} {fmt(d1)} (same fresh start), steps {a.stop + 1}-{a.steps} "
               f"{fmt(d2)} (after resume; ~0 = same data order and RNG)")

    gens = sorted(d.glob("gen_*.jsonl"))
    if not gens:
        out.append(f"FAIL (3) no gen_*.jsonl in {d}")
        ok = False
    for g in gens:
        rows = [json.loads(line) for line in g.open() if line.strip()]
        want = a.windows * (a.samples if g.stem.endswith("_sample") else 1)
        shape = all({"id", "sample", "gen_ids", "eos"} <= set(r) for r in rows)
        eos = sum(1 for r in rows if r["eos"])
        good = len(rows) == want and shape
        ok &= good
        out.append(f"{'PASS' if good else 'FAIL'} (3) {g.name}: {len(rows)} lines (expected {want}), EOS {eos}, "
                   f"new tokens {min(len(r['gen_ids']) for r in rows) if rows else 0}-"
                   f"{max(len(r['gen_ids']) for r in rows) if rows else 0}")
    metrics = sorted(p.name for p in d.glob("metrics_*.md"))
    good = len(metrics) >= 2
    ok &= good
    out.append(f"{'PASS' if good else 'FAIL'} (3) metrics files: {', '.join(metrics) or 'none'}")
    out.append(f"SMOKE {'PASS' if ok else 'FAIL'}")
    print("\n".join(out))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
