"""Probe: can MIDI-LLM produce one exact note or chord named in the text?

  python bench/probe.py gen cuda:1
  python bench/probe.py score

Each target is asked for in two phrasings, 128 samples each, with a short
budget (60 tokens = 20 notes): the model has no end token, so we judge the
opening of the output. The control (no target named) gives chance rates.
If text maps one-to-one onto notes, the first note/chord should change with
the requested target; if not, it will look the same as the control.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from passk import watchdog  # noqa: E402

ROOT = Path(__file__).parent
OUT = ROOT / "probe_outputs"
N, BATCH, MAX_NEW = 128, 32, 60

NOTES = {"A3": 57, "C4": 60, "F#4": 66, "E5": 76}
CHORDS = {"C major": {0, 4, 7}, "A minor": {9, 0, 4}, "F# major": {6, 10, 1}, "G7": {7, 11, 2, 5}}
PHRASES = {
    "note": ["A single piano note: {t}.", "A solo piano plays only the note {t}, held for one bar."],
    "chord": ["A single piano chord: {t}.", "A solo piano plays only a {t} chord, held for one bar."],
}


def prompts():
    p = {"control": "A single piano note or chord."}
    for kind, targets in (("note", NOTES), ("chord", CHORDS)):
        for t in targets:
            for j, ph in enumerate(PHRASES[kind]):
                p[f"{kind}|{t}|p{j}"] = ph.format(t=t)
    return p


def gen(device):
    import torch
    from anticipation.convert import events_to_midi
    from generate import load, generate

    watchdog(8.0)
    OUT.mkdir(exist_ok=True)
    tok, model = load(torch.bfloat16)
    model = model.to(device)
    for name, text in prompts().items():
        stem = name.replace("|", "_").replace(" ", "").replace("#", "s")
        if (OUT / f"{stem}.json").exists():
            continue
        t0, seqs = time.time(), []
        for _ in range(0, N, BATCH):
            seqs += generate(tok, model, [text], BATCH, MAX_NEW, 1.0, 0.98)
        (OUT / f"{stem}.json").write_text(json.dumps({"name": name, "prompt": text, "seqs": seqs}))
        print(f"{name}: {time.time() - t0:.0f}s", flush=True)


def opening(seq):
    """(first onset group pitches, all pitches) of the pitched notes."""
    import pretty_midi
    import tempfile
    from anticipation.convert import events_to_midi
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "x.mid"
        try:
            events_to_midi(seq).save(str(f))
            pm = pretty_midi.PrettyMIDI(str(f))
        except Exception:
            return None
    notes = sorted((n for i in pm.instruments if not i.is_drum for n in i.notes), key=lambda n: n.start)
    if not notes:
        return None
    first = [n.pitch for n in notes if n.start - notes[0].start <= 0.03]
    return first, [n.pitch for n in notes]


def score():
    rows = {json.loads(f.read_text())["name"]: json.loads(f.read_text()) for f in sorted(OUT.glob("*.json"))}
    ctrl = [opening(s) for s in rows["control"]["seqs"]]
    ctrl = [c for c in ctrl if c]

    def note_metrics(ops, midi):
        return {"first exact": np.mean([o[0] == [midi] for o in ops]),
                "first contains": np.mean([midi in o[0] for o in ops]),
                "first pc": np.mean([midi % 12 in {p % 12 for p in o[0]} for o in ops]),
                "all exact": np.mean([set(o[1]) == {midi} for o in ops])}

    def chord_metrics(ops, pcs):
        return {"first = chord": np.mean([{p % 12 for p in o[0]} == pcs for o in ops]),
                "first contains": np.mean([pcs <= {p % 12 for p in o[0]} for o in ops]),
                "all in chord": np.mean([{p % 12 for p in o[1]} <= pcs for o in ops]),
                "all = chord": np.mean([{p % 12 for p in o[1]} == pcs for o in ops])}

    report = {}
    for name, r in rows.items():
        if name == "control":
            continue
        kind, t, ph = name.split("|")
        ops = [o for o in (opening(s) for s in r["seqs"]) if o]
        if kind == "note":
            m, c = note_metrics(ops, NOTES[t]), note_metrics(ctrl, NOTES[t])
        else:
            m, c = chord_metrics(ops, CHORDS[t]), chord_metrics(ctrl, CHORDS[t])
        firsts = Counter(tuple(sorted(o[0])) for o in ops).most_common(3)
        report[name] = {"prompt": r["prompt"], "n": len(ops), "metrics": m, "control": c,
                        "mean_first_size": float(np.mean([len(o[0]) for o in ops])),
                        "top_first_onsets": [[list(k), v] for k, v in firsts]}
    (ROOT / "probe_results.json").write_text(json.dumps(report, indent=1, default=float))
    for name, r in report.items():
        ms = "  ".join(f"{k} {v:.2f} (ctrl {r['control'][k]:.2f})" for k, v in r["metrics"].items())
        print(f"{name:22s} n={r['n']:3d}  {ms}")
        print(f"{'':22s} first-onset size {r['mean_first_size']:.1f}; top first onsets {r['top_first_onsets']}")
    cfirst = Counter(tuple(sorted(o[0])) for o in ctrl).most_common(3)
    print(f"control top first onsets {cfirst}")


if __name__ == "__main__":
    gen(sys.argv[2]) if sys.argv[1] == "gen" else score()
