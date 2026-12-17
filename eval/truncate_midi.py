"""Cut every MIDI in a folder to its first T seconds, for several T, and record each file's length.

  python truncate_midi.py RUN_DIR --kinds caption constraint --durations 10 20 30 60

Reads  RUN_DIR/midi_orig_<kind>/*.mid             the decoded files (moved there from midi_full_<kind> on
                                                   the first run)
Writes RUN_DIR/midi_full_<kind>/<same name>.mid    the whole piece, rewritten the same way as the cuts
       RUN_DIR/midi_t<T>_<kind>/<same name>.mid    notes starting before T, ends clipped at T
       RUN_DIR/lengths.csv                         file, kind, length_s (end of the last note), n_notes
Every duration, 'full' included, is written by the same pretty_midi path, so the files differ only in
which notes they hold: CLaMP 3 reads the MIDI encoding (tempo, tracks, ticks), and an original file
next to rewritten cuts would mix that difference into the curve.
A file shorter than T is still written (it equals the whole piece); lengths.csv lets the analysis
mark or drop those samples for that T.
"""

import argparse
import csv
from pathlib import Path

import pretty_midi


def cut(pm, t):
    out = pretty_midi.PrettyMIDI(resolution=pm.resolution, initial_tempo=120.0)
    for inst in pm.instruments:
        notes = [pretty_midi.Note(n.velocity, n.pitch, n.start, min(n.end, t)) for n in inst.notes if n.start < t]
        if notes:
            new = pretty_midi.Instrument(program=inst.program, is_drum=inst.is_drum, name=inst.name)
            new.notes = notes
            out.instruments.append(new)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--kinds", nargs="+", default=["caption", "constraint"])
    ap.add_argument("--durations", nargs="+", type=float, default=[10, 20, 30, 60])
    a = ap.parse_args()
    run = Path(a.run_dir).expanduser()

    rows, bad = [], 0
    for kind in a.kinds:
        src = run / f"midi_orig_{kind}"
        if not src.exists():
            (run / f"midi_full_{kind}").rename(src)
        outs = {t: run / f"midi_t{int(t)}_{kind}" for t in a.durations}
        outs[float("inf")] = run / f"midi_full_{kind}"
        for d in outs.values():
            d.mkdir(exist_ok=True)
        for path in sorted(src.glob("*.mid")):
            try:
                pm = pretty_midi.PrettyMIDI(str(path))
            except Exception as e:  # report, keep going
                bad += 1
                print(f"SKIP {path.name}: {type(e).__name__}: {e}")
                continue
            notes = [n for i in pm.instruments for n in i.notes]
            length = max((n.end for n in notes), default=0.0)
            rows.append({"file": path.stem, "kind": kind, "length_s": round(length, 3), "n_notes": len(notes)})
            for t, d in outs.items():
                cut(pm, t).write(str(d / path.name))
        print(f"{kind}: {sum(r['kind'] == kind for r in rows)} files cut to {a.durations} and rewritten whole")
    with open(run / "lengths.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "kind", "length_s", "n_notes"])
        w.writeheader()
        w.writerows(rows)
    print(f"lengths -> {run / 'lengths.csv'}, unreadable {bad}")


if __name__ == "__main__":
    main()
