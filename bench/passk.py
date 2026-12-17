"""pass@k for MIDI-LLM on a few single-constraint prompts.

  python bench/passk.py gen     # sample N outputs per prompt (resumable)
  python bench/passk.py score   # unbiased pass@k + GRPO-signal diagnostics

pass@k uses the unbiased estimator of Chen et al. (2021):
  pass@k = 1 - C(n - c, k) / C(n, k)
with n samples of which c pass. Length and structure are left out: the
model has no end token, so they depend on the token budget, not the prompt.
"""

import json
import sys
import time
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
OUT = ROOT / "passk_outputs"
N, BATCH, MAX_NEW = 256, 32, 512
KS = [1, 2, 4, 8, 16, 256]
GROUP = 8  # GRPO group size used by MusicRLVR

# One prompt per family, choosing the loosest standard value so the test is
# as easy as the benchmark allows.
PROMPTS = {
    "key":    {"key": ["C", "major"]},
    "final":  {"final": "C"},
    "range":  {"range": ["G3", "A5"]},
    "rhythm": {"rhythm": [0.25, 0.5, 1.0]},
    "leap":   {"leap": 12},
}


def prompt_text(params):
    sys.path.insert(0, str(ROOT))
    from build_items import render
    return render(params, "caption")


def watchdog(min_free_gib):
    """Kill this process if free system RAM drops below min_free_gib.

    A run with a CPU job and a large GPU batch at once exhausted system
    memory and froze Windows; exiting early is better than a hard reset.
    """
    import os
    import threading
    import psutil

    def loop():
        while True:
            free = psutil.virtual_memory().available / 2**30
            if free < min_free_gib:
                print(f"WATCHDOG: free RAM {free:.1f} GiB < {min_free_gib}, exiting", flush=True)
                os._exit(3)
            time.sleep(1)

    threading.Thread(target=loop, daemon=True).start()


def gen(device="cpu", batch=BATCH, min_free_gib=8.0):
    import psutil
    import torch
    from anticipation.convert import events_to_midi
    from generate import load, generate

    watchdog(min_free_gib)
    torch.set_num_threads(8)
    OUT.mkdir(exist_ok=True)
    tok, model = load(torch.bfloat16)
    model = model.to(device)
    for name, params in PROMPTS.items():
        text = prompt_text(params)
        missing = [i for i in range(N) if not (OUT / f"{name}_s{i}.tokens.json").exists()]
        for b in range(0, len(missing), batch):
            idx = missing[b: b + batch]
            t0 = time.time()
            for i, seq in zip(idx, generate(tok, model, [text], len(idx), MAX_NEW, 1.0, 0.98)):
                stem = OUT / f"{name}_s{i}"
                try:
                    events_to_midi(seq).save(f"{stem}.mid")
                except Exception as e:
                    Path(f"{stem}.mid.err").write_text(repr(e))
                Path(f"{stem}.tokens.json").write_text(json.dumps(seq))
            mem = f"RAM free {psutil.virtual_memory().available / 2**30:.1f} GiB"
            if device != "cpu":
                mem += f", VRAM peak {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB"
            print(f"{name} {N - len(missing) + b + len(idx)}/{N} {time.time() - t0:.0f}s "
                  f"({len(idx) * MAX_NEW / (time.time() - t0):.0f} tok/s) {mem}", flush=True)


def graded(name, a, v):
    """Partial-credit reward in [0, 1], in the spirit of MusicRLVR's graded credit."""
    import verify
    from music21 import pitch
    mel = [p for _, _, p in a["mel"]]
    if name == "range":
        lo, hi = pitch.Pitch(v[0]).midi, pitch.Pitch(v[1]).midi
        return float(np.mean([lo <= n.pitch <= hi for n in a["notes"]]))
    if name == "leap":
        return float(np.mean(np.abs(np.diff(mel)) <= v))
    if name == "rhythm":
        return float(verify.check_rhythm(a, v)[1].split()[0])
    return float(verify.CHECKS[name](a, v)[0])


def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1.0 - comb(n - c, k) / comb(n, k)


def score():
    import verify
    report = {}
    for name, params in PROMPTS.items():
        v = params[name]
        passes, grades = [], []
        for i in range(N):
            mid = OUT / f"{name}_s{i}.mid"
            if not (OUT / f"{name}_s{i}.tokens.json").exists():
                continue
            try:
                a = verify.analyse(mid) if mid.exists() else None
            except Exception:
                a = None
            ok = a is not None and bool(verify.CHECKS[name](a, v)[0])
            passes.append(ok)
            grades.append(graded(name, a, v) if a is not None else 0.0)
        n, c = len(passes), int(sum(passes))
        if n == 0:
            continue
        g = np.array(grades[: n - n % GROUP]).reshape(-1, GROUP)
        b = np.array(passes[: n - n % GROUP]).reshape(-1, GROUP)
        report[name] = {
            "prompt": prompt_text(params), "n": n, "c": c,
            "pass@k": {k: pass_at_k(n, c, k) for k in KS if k <= n},
            "binary_zero_var_groups": float(np.mean(b.std(1) == 0)),
            "graded_mean": float(np.mean(grades)), "graded_max": float(np.max(grades)),
            "graded_zero_var_groups": float(np.mean(g.std(1) < 1e-9)),
        }
    (ROOT / "passk_results.json").write_text(json.dumps(report, indent=1))
    print(f"{'family':8s} {'n':>4s} {'c':>4s} " + " ".join(f"{'@' + str(k):>7s}" for k in KS)
          + f" {'0var-bin':>9s} {'grade':>6s} {'0var-grd':>9s}")
    for name, r in report.items():
        row = " ".join(f"{r['pass@k'].get(k, float('nan')):7.3f}" for k in KS)
        print(f"{name:8s} {r['n']:4d} {r['c']:4d} {row} {r['binary_zero_var_groups']:9.2f} "
              f"{r['graded_mean']:6.2f} {r['graded_zero_var_groups']:9.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "gen":
        # passk.py gen [device] [batch]
        gen(sys.argv[2] if len(sys.argv) > 2 else "cpu", int(sys.argv[3]) if len(sys.argv) > 3 else BATCH)
    else:
        score()
