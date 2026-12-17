"""Self-tests for the v1 benchmark.  python bench/v1/test_v1.py

1. Every item's witness survives a MIDI round trip with times rounded to
   10 ms (AMT resolution) and still passes every check.
2. Mutations that break one constraint make exactly that check fail.
3. Small hand-made cases for the tricky rules (target lookback, overlap tolerance).
"""

import json
import random
import sys
import tempfile
from pathlib import Path

import pretty_midi

sys.path.insert(0, str(Path(__file__).parent))
import check  # noqa: E402
from check import Note  # noqa: E402
from items import witness  # noqa: E402
from vocab import BEAT_S, DUR_TYPES, matching_durations, parse_pitch, scale_pcs  # noqa: E402

ITEMS = [json.loads(l) for l in open(Path(__file__).parent / "items.jsonl", encoding="utf-8")]


def to_midi(notes, path):
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(0)
    for n in notes:  # quantize to 10 ms like AMT
        inst.notes.append(pretty_midi.Note(100, n.pitch, round(n.start * BEAT_S, 2), round(n.end * BEAT_S, 2)))
    pm.instruments.append(inst)
    pm.write(str(path))


def test_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        for it in ITEMS:
            p = Path(d) / f"{it['id']}.mid"
            to_midi(witness(it["params"], it["n_bars"]), p)
            r = check.score_file(p, it)
            assert r["all"], (it["id"], r)
    print(f"roundtrip: {len(ITEMS)} witnesses pass after MIDI + 10 ms rounding")


def mutate(fam, notes, v, rng):
    """Return notes that violate constraint `fam`."""
    notes = [Note(n.start, n.end, n.pitch) for n in notes]
    i = rng.randrange(len(notes))
    if fam == "key":
        pcs = set(scale_pcs(v["tonic"], v["mode"]))
        n = notes[i]
        n.pitch += 1 if (n.pitch + 1) % 12 not in pcs else -1
    elif fam == "range":
        notes[i].pitch = parse_pitch(v["high"]) + 1
    elif fam == "target":
        b = v["period"] - 1   # first checkpoint bar: make its last onset a different pitch class
        last = max((n for n in notes if b * 4 <= n.start < (b + 1) * 4), key=lambda n: n.start)
        last.pitch += 1
    elif fam == "rhythm":
        n = notes[i]
        if v["mode"] == "allowed":
            d0 = n.end - n.start
            f = next(f for f in (0.8, 0.9, 1.1, 1.2, 0.7, 1.3)
                     if not matching_durations(d0 * f) & set(v["types"]))
            n.end = n.start + d0 * f
        else:
            n = notes[0]   # starts at 0, so the cut cannot exempt it
            n.end = n.start + DUR_TYPES[v["types"][0]]
    elif fam == "polyphony":
        n = notes[i]
        notes += [Note(n.start, n.end, n.pitch + 1 + k) for k in range(v["max"])]
    elif fam == "intervals":
        n = notes[i]
        notes.append(Note(n.start, n.end, n.pitch + v["semitones"][0]))
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def test_mutations():
    rng = random.Random(1)
    count = 0
    for it in ITEMS:
        base = witness(it["params"], it["n_bars"])
        for fam, v in it["params"].items():
            notes = mutate(fam, base, v, rng)
            res = check.score_notes(check.crop(notes, it["n_bars"]), it)
            assert not res[fam][0], (it["id"], fam, res[fam])
            count += 1
    print(f"mutations: {count} single-constraint violations all caught")


def test_rules():
    item = {"n_bars": 2, "params": {}}
    tq = check.tol_q(BEAT_S)
    # target lookback: bar ends on a rest -> use the last onset's sonority
    notes = [Note(0, 1, 60), Note(1, 2, 64), Note(4, 8, 67)]
    assert check.final_sonority(notes, 0, tq) == [64]
    # a held note counts at the last onset
    notes = [Note(0, 4, 60), Note(3, 4, 64)]
    assert check.final_sonority(notes, 0, tq) == [60, 64]
    # a bar with no onset uses what is sounding at the barline
    notes = [Note(0, 8, 62)]
    assert check.final_sonority(notes, 1, tq) == [62]
    # a 20 ms legato overlap is not simultaneous; 40 ms is
    v = {"semitones": [1]}
    ok, _, _ = check.check_intervals([Note(0, 1 + 0.02 / BEAT_S, 60), Note(1, 2, 61)], v, beat_s=BEAT_S)
    assert ok
    ok, _, _ = check.check_intervals([Note(0, 1 + 0.04 / BEAT_S, 60), Note(1, 2, 61)], v, beat_s=BEAT_S)
    assert not ok
    # a note cut by the bar limit is exempt from the rhythm check
    cut = check.crop([Note(0, 1, 60), Note(7, 9.3, 60)], 2)
    ok, _, _ = check.check_rhythm(cut, {"mode": "allowed", "types": ["1/4"]}, beat_s=BEAT_S)
    assert ok and cut[-1].truncated
    # the gate: fewer notes than bars
    assert check.score_notes([Note(0, 1, 60)], item) is None
    print("rules: ok")


if __name__ == "__main__":
    test_roundtrip()
    test_mutations()
    test_rules()
