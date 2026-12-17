"""Summarize results.json into the tables used in the write-up."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

FAMS = ["key", "length", "range", "final", "rhythm", "leap", "structure"]
root = Path(__file__).parent
rows = json.load(open(root / "results.json"))


def rate(rs, f=None):
    if not rs:
        return float("nan")
    if f is None:
        return np.mean([r["all"] for r in rs])
    return np.mean([r["gate"] and r["checks"][f][0] for r in rs])


def sel(**kw):
    return [r for r in rows if all((r[k] in v) if isinstance(v, (set, tuple)) else r[k] == v for k, v in kw.items())]


def pass_at_k(rs):
    by = defaultdict(list)
    for r in rs:
        by[r["id"]].append(r["all"])
    return np.mean([any(v) for v in by.values()]) if by else float("nan")


print("== Per-family pass rate, Single split (per sample) ==")
print(f"{'family':10s} {'caption':>8s} {'paper':>8s} {'chance':>8s} {'cap-crop':>8s}")
for f in FAMS:
    c = sel(style="caption", split="single", mode="raw")
    c = [r for r in c if r["families"] == [f]]
    p = [r for r in sel(style="paper", split="single", mode="raw") if r["families"] == [f]]
    ch = [r for r in sel(style="caption_control", split="single") if r["families"] == [f]]
    cc = [r for r in sel(style="caption", split="single", mode="cropped") if r["families"] == [f]]
    print(f"{f:10s} {rate(c, f):8.3f} {rate(p, f):8.3f} {rate(ch, f):8.3f} {rate(cc, f):8.3f}")

print("\n== Per-family pass rate pooled over all caption items (any k) ==")
for f in FAMS:
    c = [r for r in sel(style="caption", mode="raw") if f in r["families"]]
    ch = [r for r in sel(style="caption_control") if f in r["families"]]
    print(f"{f:10s} n={len(c):4d}  rate {rate(c, f):.3f}  chance {rate(ch, f):.3f}")

print("\n== All-satisfied rate by split (caption style) ==")
print(f"{'split':8s} {'raw':>7s} {'pass@4':>7s} {'cropped':>8s} {'chance':>7s}")
for s in ("single", "k2", "k3", "k4"):
    raw = sel(style="caption", split=s, mode="raw")
    cr = sel(style="caption", split=s, mode="cropped")
    ch = sel(style="caption_control", split=s)
    print(f"{s:8s} {rate(raw):7.3f} {pass_at_k(raw):7.3f} {rate(cr):8.3f} {rate(ch):7.3f}")
mixed = sel(style="caption", mode="raw")
print(f"{'all':8s} {rate(mixed):7.3f} {pass_at_k(mixed):7.3f} {rate(sel(style='caption', mode='cropped')):8.3f} {rate(sel(style='caption_control')):7.3f}")
p = sel(style="paper", mode="raw")
print(f"paper-style single: raw {rate(p):.3f}  pass@4 {pass_at_k(p):.3f}")

print("\n== Output diagnostics (caption + paper, raw) ==")
gen = [r for r in rows if r["mode"] == "raw" and not r["style"].endswith("control")]
ok = [r for r in gen if r["gate"]]
print(f"samples {len(gen)}, gate pass {len(ok) / len(gen):.3f}")
print(f"mean polyphony (share of onsets with >1 note): {np.mean([r['poly_frac'] for r in ok]):.3f}")
print(f"monophonic outputs (poly < 5%): {np.mean([r['poly_frac'] < 0.05 for r in ok]):.3f}")
bpm = np.array([r["bpm"] for r in ok])
print(f"estimated BPM within 5% of 120: {np.mean(np.abs(bpm / 120 - 1) <= 0.05):.3f}  (median {np.median(bpm):.1f})")
print(f"median grid fit: {np.median([r['grid_fit'] for r in ok]):.2f}")
for f in ("length",):
    det = [r["checks"][f][1] for r in ok if f in r["checks"]]
    print(f"length details (first 12): {det[:12]}")
