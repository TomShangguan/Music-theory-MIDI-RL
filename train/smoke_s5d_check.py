#!/usr/bin/env python
"""Verdict of the S5d smoke job (train/jobs/smoke_s5d.sbatch, PLAN.md S5d):
    python train/smoke_s5d_check.py runs/smoke_s5d/<job id>
Part mix (a/, b/: sft_v0_r20 with passes, 30 steps; b stopped after 10 and resumed):
  A finished 30 steps; peak GPU memory leaves room on a 24 GB card; the three step-0 val losses (the original model)
  agree with those of the earlier single-file runs on the same rows (l1_full_shuf / l1_full, mt_full); after 30
  steps the L1 and MT val losses fall (the replay one is only reported); B's steps 11-30 repeat A's (loss within the
  run-to-run noise, label tokens equal) and so do its step-30 val losses; the generated L1 and MT windows were
  scored per token file; time per epoch of r10 and r20 estimated from A's seconds per step.
Part parity (fixed/, passes/: mt_v0_rest, the S4 mt_full run, first 20 steps): every step has the same label tokens
  in both and in mt_full's own train_log (logged every 10 steps there), and the same loss within the noise; the
  val losses at step 0 and 20 agree.
Prints <= 30 lines; exit 1 if a check fails. Needs numpy only (runs on OSCAR and on the Mac after a pull).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relabel import sftdata  # noqa: E402

TOL_STEP = 0.01  # train loss of the same step: identical runs differed by up to 0.0018 (S1, S3 smoke)
TOL_VAL = 0.003  # val loss after the same steps
TOL_VAL0 = 0.002  # val loss of the original model on the same rows (other batching, other GPU: ~0.0003 seen)
MEM_OK = 20.0  # GiB peak allocated: a 24 GB card has ~22 GiB; leave room for the allocator's cache
SFT = ["data/sft/l1_v0_rest.jsonl", "data/sft/mt_v0_rest.jsonl"]
REPLAY = {"r10": "data/sft/replay_r10.jsonl", "r20": "data/sft/replay_r20.jsonl"}
REF_STEP0 = {"l1v0rest": ("l1_full_shuf", "l1_full"), "mtv0rest": ("mt_full",)}  # runs with the same val rows


def read_log(d: Path) -> dict:
    """train_log.jsonl of a run: train lines by step (the last attempt wins), val lines by step, start/end events."""
    out = {"train": {}, "eval": {}, "start": [], "end": [], "args": {}}
    p = d / "train_log.jsonl"
    if p.exists():
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("event") == "start":
                out["start"].append(r)
            elif r.get("event") == "end":
                out["end"].append(r)
            elif "loss" in r:
                out["train"][int(r["step"])] = r
            elif any(k.endswith("token_loss") for k in r):
                out["eval"].setdefault(int(r["step"]), {}).update(r)
    if (d / "run_args.json").exists():
        out["args"] = json.loads((d / "run_args.json").read_text())
    return out


def val_of(rec: dict) -> dict[str, float]:
    """{tag or 'all': val loss} of a val line (eval_<tag>_token_loss, or eval_token_loss for one file)."""
    out = {}
    for k, v in rec.items():
        if k == "eval_token_loss":
            out["all"] = v
        elif k.startswith("eval_") and k.endswith("_token_loss"):
            out[k[5:-11]] = v
    return out


def step_diffs(x: dict, y: dict, steps) -> tuple[float, int, float]:
    """(max |loss difference|, steps whose label tokens differ, max relative grad-norm difference) over ``steps``."""
    dl = max(abs(x[s]["loss"] - y[s]["loss"]) for s in steps)
    bad = sum(x[s]["label_tokens"] != y[s]["label_tokens"] for s in steps)
    dg = max(abs(x[s]["grad_norm"] - y[s]["grad_norm"]) / max(abs(y[s]["grad_norm"]), 1e-9) for s in steps)
    return dl, bad, dg


def replay_tags(files: list[str]) -> set[str]:
    """Tags of the run's token files whose rows are replay rows (level of the first row)."""
    out = set()
    for f in files:
        path = Path(f) if Path(f).is_absolute() else ROOT / f
        if path.exists():
            with path.open(encoding="utf-8") as fh:
                if json.loads(fh.readline()).get("level") in sftdata.NO_EOS_LEVELS:
                    out.add(sftdata.data_tag(f))
    return out


def ref_step0(tag: str) -> list[tuple[str, float]]:
    out = []
    for run in REF_STEP0.get(tag, ()):
        ev = read_log(ROOT / "runs" / run)["eval"].get(0)
        if ev and "eval_token_loss" in ev:
            out.append((run, ev["eval_token_loss"]))
    return out


def epoch_times(coef: np.ndarray, files: list[str], epochs: int = 3, batch: int = 64) -> list[float]:
    """Seconds of every epoch's training steps predicted by ``coef`` (seconds = a x input tokens + b x label tokens
    + c per step) on the batches sft_lora.py makes from ``files`` (seed 0, shuffled order)."""
    rows = [r for f in files for r in sftdata.load_rows(ROOT / f, split="train")]
    lens = [len(r["input_ids"]) for r in rows]
    labs = [len(r["input_ids"]) - r["n_prompt"] for r in rows]
    out = []
    for e in range(epochs):
        bs = sftdata.shuffled_length_batches(lens, batch, seed=e)
        out.append(sum(float(coef @ [sum(lens[i] for i in b), sum(labs[i] for i in b), 1.0]) for b in bs))
    return out


def part_mix(j: Path, say, fail) -> None:
    a, b = read_log(j / "a"), read_log(j / "b")
    if 30 not in a["train"] or not a["end"]:
        fail(f"A did not finish 30 steps (last logged step {max(a['train'], default=0)})")
        return
    gpu = a["start"][-1]["env"].get("gpu")
    peak = max(e["peak_gib"] for e in a["end"] + b["end"])
    ok = peak <= MEM_OK
    say(f"mix A ({gpu}): 30 steps; peak GPU memory {peak:.1f} GiB (A and B) -> "
        + ("OK, fits a 24 GB card" if ok else f"TOO HIGH for a 24 GB card (> {MEM_OK:g} GiB): lower --micro-labels"))
    if not ok:
        fail("peak GPU memory")
    v0, v30 = val_of(a["eval"].get(0, {})), val_of(a["eval"].get(30, {}))
    refs, bad0 = [], 0
    for tag, v in v0.items():
        for run, r in ref_step0(tag):
            refs.append(f"{tag} vs {run} {v - r:+.4f}")
            bad0 += abs(v - r) > TOL_VAL0
    say("step-0 val (original model): " + ", ".join(f"{t} {v:.4f}" for t, v in v0.items())
        + (f"; same rows in earlier runs: {', '.join(refs)}" if refs else "") + f" -> {'OK' if not bad0 else 'DIFFER'}")
    if len(v0) != 3 or bad0:
        fail("step-0 val losses")
    rep = replay_tags(a["args"].get("data") or [])
    falls = bool(rep) and all(v30.get(t, 9e9) < v0[t] for t in v0 if t not in rep)
    say("val at step 30: " + ", ".join(f"{t} {v30[t]:.4f} ({v30[t] - v0[t]:+.4f})" for t in v0 if t in v30)
        + f" -> {'OK (L1 and MT fall)' if falls else 'L1 / MT val loss did not fall'}")
    if not falls:
        fail("val loss after 30 steps")
    if len(b["start"]) != 2 or 30 not in b["train"]:
        fail(f"B: expected 2 attempts reaching step 30 (attempts {len(b['start'])}, last step {max(b['train'], default=0)})")
    else:
        d1, _, _ = step_diffs(a["train"], b["train"], range(1, 11))
        d2, nb, g2 = step_diffs(a["train"], b["train"], range(11, 31))
        nb += step_diffs(a["train"], b["train"], range(1, 11))[1]
        vb = val_of(b["eval"].get(30, {}))
        dv = max((abs(vb[t] - v30[t]) for t in v30 if t in vb), default=float("inf"))
        ok = d2 <= TOL_STEP and nb == 0 and dv <= TOL_VAL
        say(f"B resumed at step 10: steps 11-30 max |Δ loss| {d2:.4f} (steps 1-10, same start: {d1:.4f}), grad norm "
            f"{g2:.1%}; label tokens of steps 1-30 {'equal' if nb == 0 else f'differ in {nb} steps'}; val at step "
            f"30 max |Δ| {dv:.4f} -> {'OK' if ok else 'MISMATCH'}")
        if not ok:
            fail("resume")
    mets = [j / "a" / f"metrics_{sftdata.data_tag(f)}.md" for f in SFT]
    ok = all(m.exists() for m in mets)
    say(f"generation from step 30 (5 windows each), scored per token file: {', '.join(m.name for m in mets)} -> "
        f"{'OK' if ok else 'MISSING'}")
    if not ok:
        fail("generation / scoring")
    pts = [(r["input_tokens"], r["label_tokens"], r["seconds"]) for s, r in sorted(a["train"].items())
           if s >= 2 and r.get("seconds")]  # step 1 also holds the Trainer's start-up
    x = np.array([[t, lab, 1.0] for t, lab, _ in pts], dtype=float)
    y = np.array([s for *_, s in pts], dtype=float)
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    if (coef < 0).any():  # too few or too noisy points for three terms: one rate
        coef = np.array([y.sum() / x[:, 0].sum(), 0.0, 0.0])
    vsec = [e.get("val_seconds") for e in a["eval"].values() if e.get("val_seconds")]
    vmean = sum(vsec) / len(vsec) / 60 if vsec else 0.0
    est = []
    for name, rep in REPLAY.items():
        ep = epoch_times(coef, SFT + [rep])
        tot = (sum(ep) / 60 + vmean * 4) / 60
        est.append(f"{name} {sum(ep) / 3 / 60:.0f} min/epoch, 3 epochs + 4 val ≈ {tot:.1f} h")
    say(f"speed (steps 2-30): {x[:, 0].sum() / y.sum():,.0f} input tokens/s; s/step ≈ {coef[0] * 1e3:.3f} ms/token "
        f"+ {coef[1] * 1e3:.3f} ms/label token + {coef[2]:.2f} s; val {vmean:.1f} min each time")
    say(f"estimated training on {gpu}: " + "; ".join(est))


def part_parity(j: Path, say, fail) -> None:
    f, q = read_log(j / "fixed"), read_log(j / "passes")
    if not (20 in f["train"] and 20 in q["train"]):
        fail("fixed / passes did not reach step 20")
        return
    gpu = q["start"][-1]["env"].get("gpu")
    dl, nb, dg = step_diffs(f["train"], q["train"], range(1, 21))
    ok = dl <= TOL_STEP and nb == 0
    say(f"parity on MT ({gpu}), fixed micro-batch vs passes, steps 1-20: max |Δ loss| {dl:.4f}, grad norm {dg:.1%}, "
        f"label tokens {'equal' if nb == 0 else f'differ in {nb} steps'} -> {'OK' if ok else 'MISMATCH'}")
    if not ok:
        fail("fixed vs passes")
    v = {s: (val_of(f["eval"].get(s, {})).get("all"), val_of(q["eval"].get(s, {})).get("all")) for s in (0, 20)}
    ok = all(x is not None and y is not None for x, y in v.values()) and abs(v[0][0] - v[0][1]) <= TOL_VAL0 \
        and abs(v[20][0] - v[20][1]) <= TOL_VAL
    say(f"val loss fixed / passes: step 0 {v[0][0]} / {v[0][1]}, step 20 {v[20][0]} / {v[20][1]} -> "
        f"{'OK' if ok else 'DIFFER'}")
    if not ok:
        fail("val loss fixed vs passes")
    ref = read_log(ROOT / "runs" / "mt_full")["train"]
    if all(s in ref for s in (1, 10, 20)):
        cells, bad = [], 0
        for lo, hi in ((1, 1), (2, 10), (11, 20)):
            for name, run in (("fixed", f), ("passes", q)):
                tok = sum(run["train"][s]["label_tokens"] for s in range(lo, hi + 1))
                loss = sum(run["train"][s]["loss"] for s in range(lo, hi + 1)) / (hi - lo + 1)
                bad += tok != ref[hi]["label_tokens"] or abs(loss - ref[hi]["loss"]) > TOL_STEP
                if name == "passes":
                    cells.append(f"{lo}-{hi}: {tok:,} tokens, loss {loss:.4f} vs {ref[hi]['loss']:.4f}")
        say(f"vs mt_full's train_log (A5000): {'; '.join(cells)} -> {'OK' if not bad else 'DIFFER'}")
        if bad:
            fail("vs mt_full")
    peaks = [e["peak_gib"] for e in q["end"]]
    say(f"peak GPU memory (passes): {max(peaks):.1f} GiB" if peaks else "no end event in passes/")


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print(__doc__)
        return 2
    j = Path(argv[0])
    fails: list[str] = []
    say = lambda s: print(f"[s5d] {s}")  # noqa: E731
    if (j / "a").exists():
        part_mix(j, say, fails.append)
    if (j / "fixed").exists() or (j / "passes").exists():
        part_parity(j, say, fails.append)
    if not (j / "a").exists() and not (j / "fixed").exists():
        fails.append(f"no a/ or fixed/ in {j}")
    print("[s5d] SMOKE PASS" if not fails else f"[s5d] SMOKE FAIL ({len(fails)}): " + "; ".join(fails))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
