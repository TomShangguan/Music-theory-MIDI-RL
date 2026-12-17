"""Smoke test for the midi-data environment. CPU only, downloads nothing.

Builds a tiny 3-bar MIDI in C major (a C4-C5 scale in quarter notes, then a
C major triad held for a whole bar), then checks that each library in
requirements-data.txt can read it, and that anticipation (MIDI-LLM's
tokenizer) turns it into 3 tokens per note and back.

Run from the CSCI2470 folder:
    python scripts/check_env.py
"""
import os
import shutil
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version

SCALE = [60, 62, 64, 65, 67, 69, 71, 72]  # C4..C5, quarter notes, bars 1-2
CHORD = [60, 64, 67]                       # C E G, whole note, bar 3
N_NOTES = len(SCALE) + len(CHORD)
TPB = 480                                  # ticks per beat
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")  # <repo>/data


def ver(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return "not installed"


def check_python(_path, _tmp):
    got = sys.version_info[:2]
    assert got == (3, 11), f"expected Python 3.11, got {got[0]}.{got[1]}"
    return f"Python {sys.version.split()[0]} at {sys.executable}"


def make_midi(path, _tmp):
    import mido

    mid = mido.MidiFile(ticks_per_beat=TPB)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr.append(mido.Message("program_change", program=0, channel=0, time=0))
    for p in SCALE:
        tr.append(mido.Message("note_on", note=p, velocity=80, time=0))
        tr.append(mido.Message("note_off", note=p, velocity=0, time=TPB))
    for p in CHORD:
        tr.append(mido.Message("note_on", note=p, velocity=80, time=0))
    for i, p in enumerate(CHORD):
        tr.append(mido.Message("note_off", note=p, velocity=0, time=4 * TPB if i == 0 else 0))
    tr.append(mido.MetaMessage("end_of_track", time=0))
    mid.save(path)
    return f"mido {ver('mido')}: wrote test MIDI ({N_NOTES} notes, 3 bars, 120 BPM)"


def check_symusic(path, _tmp):
    from symusic import Score

    n = sum(len(t.notes) for t in Score(path).tracks)
    assert n == N_NOTES, f"expected {N_NOTES} notes, got {n}"
    return f"symusic {ver('symusic')}: {n} notes"


def check_pretty_midi(path, _tmp):
    import pretty_midi

    pm = pretty_midi.PrettyMIDI(path)
    n = sum(len(i.notes) for i in pm.instruments)
    assert n == N_NOTES, f"expected {N_NOTES} notes, got {n}"
    downbeats = [round(float(x), 2) for x in pm.get_downbeats()]
    assert downbeats[:3] == [0.0, 2.0, 4.0], f"unexpected downbeats {downbeats}"
    return f"pretty_midi {ver('pretty_midi')}: {n} notes, bars start at {downbeats[:3]} s"


def check_miditoolkit(path, _tmp):
    import miditoolkit

    n = sum(len(i.notes) for i in miditoolkit.MidiFile(path).instruments)
    assert n == N_NOTES, f"expected {N_NOTES} notes, got {n}"
    return f"miditoolkit {ver('miditoolkit')}: {n} notes"


def check_music21(path, _tmp):
    from music21 import converter

    key = converter.parse(path).analyze("key")
    got = f"{key.tonic.name} {key.mode}"
    assert got == "C major", f"expected C major, got {got}"
    return f"music21 {ver('music21')}: key = {got}"


def check_anticipation(path, tmp):
    import mido
    import anticipation.config as cfg
    from anticipation.convert import events_to_midi, midi_to_events

    events = midi_to_events(path)
    assert len(events) == 3 * N_NOTES, f"expected {3 * N_NOTES} tokens (3 per note), got {len(events)}"
    out = os.path.join(tmp, "roundtrip.mid")
    events_to_midi(events).save(out)
    n = sum(1 for m in mido.MidiFile(out) if m.type == "note_on" and m.velocity > 0)
    assert n == N_NOTES, f"round trip gave {n} notes, expected {N_NOTES}"
    res = getattr(cfg, "TIME_RESOLUTION", "?")
    return f"anticipation {ver('anticipation')}: {len(events)} tokens, round trip OK (time resolution {res}/s)"


def check_tabular(_path, _tmp):
    import numpy
    import pandas
    import pyarrow
    import tqdm  # noqa: F401

    return f"numpy {numpy.__version__}, pandas {pandas.__version__}, pyarrow {pyarrow.__version__}, tqdm {ver('tqdm')}"


def check_hf(_path, _tmp):
    import huggingface_hub

    cli = shutil.which("hf")
    assert cli, "the `hf` command is not on PATH (is the midi-data env active?)"
    return f"huggingface-hub {huggingface_hub.__version__}, CLI at {cli}"


def check_data_dir(_path, _tmp):
    assert os.path.isdir(DATA_DIR), f"{DATA_DIR} does not exist yet"
    free_gb = shutil.disk_usage(DATA_DIR).free / 1e9
    return f"{DATA_DIR} exists, {free_gb:.0f} GB free"


# Checks that read the test MIDI; skipped if mido failed to write it.
NEEDS_MIDI = {"symusic", "pretty_midi", "miditoolkit", "music21", "anticipation"}

CHECKS = [
    ("python", check_python),
    ("mido", make_midi),
    ("symusic", check_symusic),
    ("pretty_midi", check_pretty_midi),
    ("miditoolkit", check_miditoolkit),
    ("music21", check_music21),
    ("anticipation", check_anticipation),
    ("numpy/pandas/pyarrow", check_tabular),
    ("huggingface-hub", check_hf),
    ("data folder", check_data_dir),
]


def main():
    failed = 0
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "c_major.mid")
        for name, fn in CHECKS:
            if name in NEEDS_MIDI and not os.path.exists(path):
                print(f"[SKIP] {name}: test MIDI was not created")
                failed += 1
                continue
            try:
                print(f"[ OK ] {name}: {fn(path, tmp)}")
            except Exception as e:  # report every failure, keep going
                print(f"[FAIL] {name}: {type(e).__name__}: {e}")
                failed += 1
    print()
    print("All checks passed." if not failed else f"{failed} check(s) failed.")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
