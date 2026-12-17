"""Example clips for listening: real clips whose notes mostly, but not all, fit one scale.

  python bench/sft/key_examples.py --stats ~/scratch/midi_rl_oscar/sft/yield/yield_train10k.jsonl \
      --captions bench/oscar/captions/midicaps_train10k_stripped_qwen38_27b.jsonl --midi-root ~/scratch/midicaps/midi \
      --meta ~/scratch/midicaps/train.json --out ~/scratch/midi_rl_oscar/sft/examples/key_90_95 \
      [--length 682] [--share 0.90 0.95] [--n 3] [--seed 0]

Picks --n clips at random (fixed seed) among those whose best-fitting scale holds a share of the notes inside
--share (low included, high excluded) at --length events, and writes for each:
  N_<id>_clip.mid      the measured clip: the file's opening from its first note, in AMT's 10 ms timing at a
                       fixed 120 bpm (the source's tempo map and bar lines are not kept); one track per
                       instrument, named after it; the drum track (channel 10) is not part of the key measure
  N_<id>_outside.mid   only the notes outside the best-fitting scale, at the same times as in the clip
  N_<id>_source.mid    the whole source file, unchanged
and examples.txt: the scale found, MidiCaps' own key label, and every note outside the scale.
"""

import argparse
import gzip
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from label_yield import KEY_SETS, SCALES, clip_tokens, measure, pitch_name  # noqa: E402
import reward  # noqa: E402  (label_yield puts bench/v0 on the path)

PC = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def load(path):
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def scale_name(sc):
    return " / ".join(f"{t} {m}" for t, m in sorted(KEY_SETS[sc], key=lambda k: (k[1] != "major", k[0])))


def ranked(pcs):
    """Scales by how many of the notes they hold, best first: [(notes inside, scale)]."""
    return sorted(((sum(pcs[i] for i in sc), sc) for sc in SCALES), key=lambda x: -x[0])


GM = ("Acoustic Grand Piano;Bright Acoustic Piano;Electric Grand Piano;Honky-tonk Piano;Electric Piano 1;Electric Piano 2;Harpsichord;Clavinet;"
      "Celesta;Glockenspiel;Music Box;Vibraphone;Marimba;Xylophone;Tubular Bells;Dulcimer;"
      "Drawbar Organ;Percussive Organ;Rock Organ;Church Organ;Reed Organ;Accordion;Harmonica;Tango Accordion;"
      "Acoustic Guitar (nylon);Acoustic Guitar (steel);Electric Guitar (jazz);Electric Guitar (clean);Electric Guitar (muted);Overdriven Guitar;Distortion Guitar;Guitar Harmonics;"
      "Acoustic Bass;Electric Bass (finger);Electric Bass (pick);Fretless Bass;Slap Bass 1;Slap Bass 2;Synth Bass 1;Synth Bass 2;"
      "Violin;Viola;Cello;Contrabass;Tremolo Strings;Pizzicato Strings;Orchestral Harp;Timpani;"
      "String Ensemble 1;String Ensemble 2;Synth Strings 1;Synth Strings 2;Choir Aahs;Voice Oohs;Synth Voice;Orchestra Hit;"
      "Trumpet;Trombone;Tuba;Muted Trumpet;French Horn;Brass Section;Synth Brass 1;Synth Brass 2;"
      "Soprano Sax;Alto Sax;Tenor Sax;Baritone Sax;Oboe;English Horn;Bassoon;Clarinet;"
      "Piccolo;Flute;Recorder;Pan Flute;Blown Bottle;Shakuhachi;Whistle;Ocarina;"
      "Lead 1 (square);Lead 2 (sawtooth);Lead 3 (calliope);Lead 4 (chiff);Lead 5 (charang);Lead 6 (voice);Lead 7 (fifths);Lead 8 (bass + lead);"
      "Pad 1 (new age);Pad 2 (warm);Pad 3 (polysynth);Pad 4 (choir);Pad 5 (bowed);Pad 6 (metallic);Pad 7 (halo);Pad 8 (sweep);"
      "FX 1 (rain);FX 2 (soundtrack);FX 3 (crystal);FX 4 (atmosphere);FX 5 (brightness);FX 6 (goblins);FX 7 (echoes);FX 8 (sci-fi);"
      "Sitar;Banjo;Shamisen;Koto;Kalimba;Bagpipe;Fiddle;Shanai;"
      "Tinkle Bell;Agogo;Steel Drums;Woodblock;Taiko Drum;Melodic Tom;Synth Drum;Reverse Cymbal;"
      "Guitar Fret Noise;Breath Noise;Seashore;Bird Tweet;Telephone Ring;Helicopter;Applause;Gunshot").split(";")   # General MIDI programs 0-127
assert len(GM) == 128


def program_name(p):
    return GM[p]


def named(mid):
    """Name each track after its instrument, so a DAW shows what it is; the drum track is MIDI channel 10."""
    import mido
    for tr in mid.tracks:
        ch = next((m.channel for m in tr if hasattr(m, "channel")), None)
        prog = next((m.program for m in tr if m.type == "program_change"), None)
        if ch is not None:
            name = "Drums (channel 10, not pitched)" if ch == 9 else GM[prog] if prog is not None else "unknown"
            tr.insert(0, mido.MetaMessage("track_name", name=name, time=0))
    return mid


def pitched(tokens):
    """(index of the triple, onset s, duration s, program, pitch) for every pitched note event."""
    out = []
    for k in range(0, len(tokens) - 2, 3):
        t, d, nt = tokens[k:k + 3]
        if nt == reward.REST:
            continue
        inst, pitch = divmod(nt - reward.NOTE_OFFSET, 128)
        if inst != reward.DRUMS:
            out.append((k, (t - reward.TIME_OFFSET) / 100, max(d - reward.DUR_OFFSET, 1) / 100, inst, pitch))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", required=True)
    ap.add_argument("--captions", required=True)
    ap.add_argument("--midi-root", required=True)
    ap.add_argument("--meta")
    ap.add_argument("--out", required=True)
    ap.add_argument("--length", type=int, default=682)
    ap.add_argument("--share", type=float, nargs=2, default=(0.90, 0.95))
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    from anticipation import ops
    from anticipation.convert import events_to_midi, midi_to_events

    key = str(a.length)
    cands = {}
    for r in sorted((r for r in load(a.stats) if "error" not in r and key in r["len"]), key=lambda r: r["id"]):
        m = r["len"][key]
        if m["gate"] and "pcs" in m and a.share[0] <= ranked(m["pcs"])[0][0] / sum(m["pcs"]) < a.share[1]:
            cands[r["id"]] = m
    picked = random.Random(a.seed).sample(sorted(cands), a.n)
    caps = {c["caption_id"]: c for c in map(json.loads, open(a.captions, encoding="utf-8")) if c["caption_id"] in picked}
    meta = {}
    if a.meta:
        for line in open(Path(a.meta).expanduser(), encoding="utf-8"):
            if any(i in line for i in picked):
                o = json.loads(line)
                meta[Path(o["location"]).stem] = o

    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.midi_root).expanduser()
    lines = [f"{a.n} clips picked at random (seed {a.seed}) from {len(cands)} clips of {a.length} events ({3 * a.length} tokens)"
             f" whose best-fitting scale holds {a.share[0]:.0%} to under {a.share[1]:.0%} of the notes.",
             "Times are seconds from the clip's first note, as in N_<id>_clip.mid. A scale is a set of 7 notes, so a major key"
             " and its relative minor are the same scale here."]
    for n, cid in enumerate(picked, 1):
        src = root / caps[cid]["location"]
        tokens = clip_tokens(str(src))[:3 * a.length]
        row = measure(tokens)
        assert row["pcs"] == cands[cid]["pcs"], "the clip no longer matches the scan"
        order = ranked(row["pcs"])
        (inside, sc), (inside2, sc2) = order[0], order[1]
        total = sum(row["pcs"])
        notes = pitched(tokens)
        bad = [x for x in notes if x[4] % 12 not in sc]
        keep = {x[0] for x in bad}
        stem = f"{n}_{cid[:8]}"
        named(events_to_midi(list(tokens))).save(str(out / f"{stem}_clip.mid"))
        named(events_to_midi([tok for k in range(0, len(tokens) - 2, 3) if k in keep for tok in tokens[k:k + 3]])).save(str(out / f"{stem}_outside.mid"))
        shutil.copyfile(src, out / f"{stem}_source.mid")
        back = measure(ops.pad(midi_to_events(str(out / f"{stem}_clip.mid"))))      # what a DAW will read from the clip file
        t0 = min(ops.pad(midi_to_events(str(src)))[0::3]) / 100
        m = meta.get(cid, {})
        per_inst, bad_inst = Counter(x[3] for x in notes), Counter(x[3] for x in bad)
        lines += ["", f"=== {n}. {stem}  ({caps[cid]['location']})",
                  f"caption: {caps[cid]['original']}",
                  f"MidiCaps metadata: key {m.get('key')}, tempo {m.get('tempo')}, chords {m.get('chord_summary')}, whole file {m.get('duration')} s",
                  f"clip: {a.length} events, {total} pitched notes, last onset {row['last_onset_s']} s; it starts {t0:.2f} s into the source file",
                  f"best-fitting scale: {scale_name(sc)}  ->  {inside}/{total} notes inside = {inside / total:.1%}",
                  f"next best scale:    {scale_name(sc2)}  ->  {inside2}/{total} = {inside2 / total:.1%}",
                  f"outside notes by pitch class: " + ", ".join(f"{PC[i]} x{row['pcs'][i]}" for i in range(12) if i not in sc and row["pcs"][i]),
                  f"all notes by pitch class:     " + ", ".join(f"{PC[i]} {row['pcs'][i]}" for i in range(12)),
                  "outside notes by instrument:  " + ", ".join(f"{program_name(p)} {bad_inst[p]} of {per_inst[p]}" for p in sorted(per_inst)),
                  f"clip file read back: pitch-class counts {'match' if back.get('pcs') == row['pcs'] else 'DIFFER: ' + str(back.get('pcs'))}",
                  f"every note outside the scale ({len(bad)} note events; the count above merges the same pitch at the same onset on two instruments):"]
        lines += [f"  {t:7.2f} s  {pitch_name(p):4s} {dur:5.2f} s  {program_name(inst)}" for _, t, dur, inst, p in bad]
    (out / "examples.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(line for line in lines if not line.startswith("  ")))


if __name__ == "__main__":
    main()
