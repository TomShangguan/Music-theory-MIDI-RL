"""Pitch span per instrument in the start model's benchmark samples (cut at 30 s): how wide does one part play,
against the whole sample? Parts with at least 8 notes. Span = 95th minus 5th percentile, and full = max minus min."""
import json
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, "bench/v0")
import reward as R  # noqa: E402

GM = {0: "acoustic grand piano", 1: "bright piano", 2: "electric grand", 4: "electric piano 1", 5: "electric piano 2",
      6: "harpsichord", 11: "vibraphone", 16: "drawbar organ", 19: "church organ", 24: "nylon guitar",
      25: "steel guitar", 26: "jazz guitar", 27: "clean electric guitar", 28: "muted guitar", 29: "overdriven guitar",
      30: "distortion guitar", 32: "acoustic bass", 33: "finger bass", 34: "pick bass", 35: "fretless bass",
      38: "synth bass 1", 39: "synth bass 2", 40: "violin", 41: "viola", 42: "cello", 45: "pizzicato strings",
      46: "harp", 48: "string ensemble 1", 49: "string ensemble 2", 50: "synth strings 1", 52: "choir aahs",
      56: "trumpet", 57: "trombone", 60: "french horn", 61: "brass section", 65: "alto sax", 66: "tenor sax",
      68: "oboe", 71: "clarinet", 73: "flute", 80: "square lead", 81: "saw lead", 88: "new age pad", 89: "warm pad"}

rows = [json.loads(line)["tokens"] for p in sys.argv[1:] for line in open(p)]
per = defaultdict(list)          # program -> (p5, p95, lo, hi, n)
whole = []
for tk in rows:
    tk = tk[:R.stop_index(tk, 30)[0]]
    parts = R.parse_parts(tk)
    allp = []
    for prog, ns in parts.items():
        if prog == R.DRUMS:
            continue
        p = np.array([n.pitch for n in ns])
        allp.extend(p.tolist())
        if len(p) >= 8:
            per[prog].append((np.percentile(p, 5), np.percentile(p, 95), p.min(), p.max(), len(p)))
    if len(allp) >= 16:
        whole.append((np.percentile(allp, 5), np.percentile(allp, 95), min(allp), max(allp)))
w = np.array(whole)
print(f"{len(rows)} samples; whole sample ({len(w)}): median p5 {np.median(w[:, 0]):.0f}, p95 {np.median(w[:, 1]):.0f}, "
      f"span p5-p95 median {np.median(w[:, 1] - w[:, 0]):.0f}, full span median {np.median(w[:, 3] - w[:, 2]):.0f}")
print(f"{'program':>4s} {'name':24s} {'parts':>6s} {'p5':>5s} {'p95':>5s} {'span':>5s} {'span q10':>9s} {'span q90':>9s} {'full':>5s} "
      f"{'full<=12':>9s} {'full<=24':>9s} {'full<=36':>9s}")
tot = sum(len(v) for v in per.values())
for prog, v in sorted(per.items(), key=lambda kv: -len(kv[1]))[:28]:
    a = np.array(v)
    span, full = a[:, 1] - a[:, 0], a[:, 3] - a[:, 2]
    print(f"{prog:4d} {GM.get(prog, '?'):24s} {len(a):6d} {np.median(a[:, 0]):5.0f} {np.median(a[:, 1]):5.0f} "
          f"{np.median(span):5.0f} {np.quantile(span, 0.1):9.0f} {np.quantile(span, 0.9):9.0f} {np.median(full):5.0f} "
          f"{100 * np.mean(full <= 12):8.0f}% {100 * np.mean(full <= 24):8.0f}% {100 * np.mean(full <= 36):8.0f}%")
a = np.array([x for v in per.values() for x in v])
full = a[:, 3] - a[:, 2]
print(f"all {tot} parts: span p5-p95 median {np.median(a[:, 1] - a[:, 0]):.0f}, full span median {np.median(full):.0f}; "
      f"full span <= 12: {100 * np.mean(full <= 12):.0f}%, <= 24: {100 * np.mean(full <= 24):.0f}%, <= 36: {100 * np.mean(full <= 36):.0f}%")
