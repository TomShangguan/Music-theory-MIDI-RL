"""Speed of the team trainer's probe runs, from each run's train_log.jsonl.

  python bench/sft/probe_report.py RUN_DIR ... [--epoch-tokens N --epoch-steps N]

The trainer (train/sft_lora.py of the team repo, passes mode, --logging-steps 1) writes one line per optimizer step
with the step's input tokens, label tokens and seconds. Step 1 is left out of the rates: it includes start-up and
is always the longest batch. With --epoch-tokens and --epoch-steps (the full set), the time of one pass over the
set is estimated two ways: tokens / rate, and a straight-line fit of seconds against tokens per step, which
separates a fixed cost per step from the cost per token.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def read(run):
    steps, val, end, args = [], [], None, {}
    f = run / "run_args.json"
    if f.exists():
        args = json.loads(f.read_text())
    log = run / "train_log.jsonl"
    if not log.exists():
        return args, steps, val, end
    for line in log.open(encoding="utf-8"):
        r = json.loads(line)
        if r.get("event") == "end":
            end = r
        elif "loss" in r and r.get("seconds") is not None and "input_tokens" in r:
            steps.append(r)
        elif "eval_token_loss" in r:
            val.append(r)
    return args, steps, val, end


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--epoch-tokens", type=float)
    ap.add_argument("--epoch-steps", type=float)
    a = ap.parse_args()
    for d in a.runs:
        run = Path(d).expanduser()
        args, steps, val, end = read(run)
        print(f"{run.name}: passes of at most {args.get('micro_tokens')} tokens and {args.get('micro_labels')} label tokens")
        timed = [s for s in steps if s["step"] > 1]
        if not timed:
            print(f"  no timed steps ({len(steps)} log lines); the run failed or ran out of memory at step 1")
            continue
        tok = np.array([s["input_tokens"] for s in timed], float)
        lab = np.array([s["label_tokens"] for s in timed], float)
        sec = np.array([s["seconds"] for s in timed], float)
        rate = tok.sum() / sec.sum()
        print(f"  steps timed {len(timed)} (steps {timed[0]['step']}-{timed[-1]['step']}); "
              f"mean {tok.mean():,.0f} input tokens and {sec.mean():.1f} s per step")
        print(f"  {rate:,.0f} input tokens/s, {lab.sum() / sec.sum():,.0f} label tokens/s; "
              f"{1e8 / rate / 3600:.1f} h per 100 million input tokens")
        first = [s for s in steps if s["step"] == 1]
        if first:
            print(f"  step 1 (longest batch, with start-up): {first[0]['input_tokens']:,} tokens in {first[0]['seconds']:.1f} s")
        if len(timed) >= 4 and np.ptp(tok) > 0:
            b, c = np.polyfit(tok, sec, 1)
            print(f"  fit: {c:.2f} s per step + {b * 1e3:.3f} s per 1,000 tokens "
                  f"(largest miss {np.abs(sec - (b * tok + c)).max():.1f} s)")
            if a.epoch_tokens and a.epoch_steps:
                print(f"  one pass over the set: {a.epoch_tokens / rate / 3600:.1f} h by rate, "
                      f"{(c * a.epoch_steps + b * a.epoch_tokens) / 3600:.1f} h by fit")
        elif a.epoch_tokens:
            print(f"  one pass over the set: {a.epoch_tokens / rate / 3600:.1f} h by rate")
        print(f"  train loss: first {steps[0]['loss']:.3f}, last {steps[-1]['loss']:.3f}")
        if end:
            print(f"  peak GPU memory {end.get('peak_gib')} GiB; {end.get('steps')} steps in {end.get('seconds')} s")
        else:
            print("  no end line: the run was stopped before its last step")
        for v in val:
            secs = v.get("val_seconds")
            rate_v = f", {v['eval_label_tokens'] / secs:,.0f} label tokens/s" if secs else ""
            print(f"  val loss at step {v['step']}: {v['eval_token_loss']:.4f} over {v['eval_label_tokens']:,} "
                  f"label tokens in {secs} s{rate_v}")


if __name__ == "__main__":
    main()
