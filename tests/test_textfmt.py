"""Tests for relabel/textfmt.py (T3). Run: python -m pytest tests/ -q"""

import math
import random
from fractions import Fraction

import pytest

from relabel.textfmt import (
    DRUMS,
    INSTRUMENT_FAMILIES,
    N_TEMPLATES,
    Note,
    instrument_name,
    name_to_pitch,
    notes_to_text,
    parse_body,
    pitch_to_name,
    quantize,
    text_to_notes,
)

SPEC_EXAMPLE = "Bar 1: C4@1 (1), E4@2 (1), G4@3 (2). Bar 2: rest."


def meta(n_bars=2, tpq=480, program=0, bpm=120, is_drum=False):
    return {"program": program, "bpm": bpm, "n_bars": n_bars, "tpq": tpq, "is_drum": is_drum}


def body_of(text):
    return text[text.index("Bar 1:"):]


# ----------------------------------------------------------------------------- pitch / instrument


@pytest.mark.parametrize(
    "pitch,name",
    [(0, "C-1"), (1, "C#-1"), (11, "B-1"), (12, "C0"), (21, "A0"), (59, "B3"), (60, "C4"),
     (61, "C#4"), (69, "A4"), (70, "A#4"), (108, "C8"), (127, "G9")],
)
def test_pitch_names(pitch, name):
    assert pitch_to_name(pitch) == name
    assert name_to_pitch(name) == pitch


def test_pitch_names_all_roundtrip():
    names = [pitch_to_name(p) for p in range(128)]
    assert len(set(names)) == 128
    assert [name_to_pitch(n) for n in names] == list(range(128))
    assert not any("b" in n for n in names)  # sharps only


@pytest.mark.parametrize("bad", ["Db4", "H4", "c4", "C", "G#9", "C-2", "C 4", "E#4"])
def test_bad_pitch_names(bad):
    with pytest.raises(ValueError):
        name_to_pitch(bad)


@pytest.mark.parametrize("bad", [-1, 128])
def test_pitch_out_of_range(bad):
    with pytest.raises(ValueError):
        pitch_to_name(bad)


def test_instrument_families():
    assert len(INSTRUMENT_FAMILIES) == 16
    expected = {0: "piano", 7: "piano", 8: "chromatic percussion", 24: "guitar", 32: "bass",
                33: "bass", 40: "strings", 48: "ensemble", 56: "brass", 64: "reed", 72: "pipe",
                80: "synth lead", 88: "synth pad", 96: "synth effects", 104: "ethnic",
                112: "percussive", 127: "sound effects"}
    for program, name in expected.items():
        assert instrument_name(program) == name
    for program in range(128):
        assert instrument_name(program, is_drum=True) == DRUMS == "drums"
    with pytest.raises(ValueError):
        instrument_name(128)


# ----------------------------------------------------------------------------- spec example / templates


def test_spec_example_roundtrip():
    tpq = 480
    notes = [(67, 2 * tpq, 2 * tpq), (60, 0, tpq), (64, tpq, tpq)]  # unsorted input
    text = notes_to_text(notes, meta(n_bars=2, tpq=tpq), 0)
    assert text == "Play these notes on piano, 4/4 at 120 BPM, 2 bars. " + SPEC_EXAMPLE
    assert text_to_notes(text, tpq) == sorted(notes, key=lambda n: (n[1], n[0]))
    assert text_to_notes(SPEC_EXAMPLE) == [Note(60, 0, 4), Note(64, 4, 4), Note(67, 8, 8)]


def test_all_templates_share_body_and_parse():
    notes = [(60, 0, 480), (64, 480, 480), (67, 960, 960)]
    texts = [notes_to_text(notes, meta(), t) for t in range(N_TEMPLATES)]
    assert 3 <= N_TEMPLATES <= 5
    assert len(set(texts)) == N_TEMPLATES
    for text in texts:
        assert text.endswith(SPEC_EXAMPLE)
        assert text.count("Bar 1:") == 1
        assert text_to_notes(text, 480) == notes
        assert "piano" in text and "120" in text and "4/4" in text


def test_template_header_fields():
    one_bar = notes_to_text([], meta(n_bars=1, program=33, bpm=97.0), 0)
    assert one_bar == "Play these notes on bass, 4/4 at 97 BPM, 1 bar. Bar 1: rest."
    assert notes_to_text([], meta(n_bars=4, bpm=116.99999), 1).startswith("A 4-bar piano part in 4/4, tempo 117.")
    assert "drums" in notes_to_text([], meta(program=5, is_drum=True), 2)
    assert "117.6 BPM" in notes_to_text([], meta(bpm=117.6), 3)


@pytest.mark.parametrize("tid", [-1, N_TEMPLATES])
def test_bad_template_id(tid):
    with pytest.raises(ValueError):
        notes_to_text([], meta(), tid)


# ----------------------------------------------------------------------------- edge cases


def test_chord_same_position_sorted_by_pitch():
    tpq = 96
    notes = [(67, 0, tpq), (60, 0, tpq), (64, 0, tpq), (48, tpq // 2, tpq // 4)]
    text = notes_to_text(notes, meta(n_bars=1, tpq=tpq), 0)
    assert body_of(text) == "Bar 1: C4@1 (1), E4@1 (1), G4@1 (1), C3@1.5 (0.25)."
    assert text_to_notes(text, tpq) == [(60, 0, 96), (64, 0, 96), (67, 0, 96), (48, 48, 24)]


def test_empty_bars():
    tpq = 480
    notes = [(62, 4 * tpq + tpq // 4, tpq // 2)]  # only in bar 2, beat 1.25
    text = notes_to_text(notes, meta(n_bars=3, tpq=tpq), 1)
    assert body_of(text) == "Bar 1: rest. Bar 2: D4@1.25 (0.5). Bar 3: rest."
    assert text_to_notes(text, tpq) == notes
    assert parse_body(text)[0] == 3


def test_all_empty_window():
    text = notes_to_text([], meta(n_bars=4), 4)
    assert body_of(text) == "Bar 1: rest. Bar 2: rest. Bar 3: rest. Bar 4: rest."
    assert parse_body(text) == (4, [])


def test_note_crossing_bar_line_listed_at_onset():
    tpq = 480
    notes = [(60, 3 * tpq, 2 * tpq)]  # bar 1 beat 4, 2 beats -> sounds into bar 2
    text = notes_to_text(notes, meta(n_bars=2, tpq=tpq), 0)
    assert body_of(text) == "Bar 1: C4@4 (2). Bar 2: rest."
    assert text_to_notes(text, tpq) == notes


def test_long_note_over_several_bars():
    tpq = 480
    notes = [(60, tpq // 2, 9 * tpq)]  # beat 1.5, 9 beats, in a 3-bar window
    text = notes_to_text(notes, meta(n_bars=3, tpq=tpq), 0)
    assert body_of(text) == "Bar 1: C4@1.5 (9). Bar 2: rest. Bar 3: rest."
    assert text_to_notes(text, tpq) == notes


def test_truncated_at_window_end():
    tpq = 480
    notes = [(60, 7 * tpq, 3 * tpq), (64, 7 * tpq + 3 * tpq // 4, 10 * tpq)]
    text = notes_to_text(notes, meta(n_bars=2, tpq=tpq), 0)
    assert body_of(text) == "Bar 1: rest. Bar 2: C4@4 (1), E4@4.75 (0.25)."
    assert text_to_notes(text, tpq) == [(60, 7 * tpq, tpq), (64, 7 * tpq + 360, 120)]


def test_extreme_pitches():
    tpq = 480
    notes = [(0, 0, tpq), (127, 0, tpq), (127, 4 * tpq, tpq // 4)]
    text = notes_to_text(notes, meta(n_bars=2, tpq=tpq), 0)
    assert body_of(text) == "Bar 1: C-1@1 (1), G9@1 (1). Bar 2: G9@1 (0.25)."
    assert text_to_notes(text, tpq) == notes
    for bad in (-1, 128):
        with pytest.raises(ValueError):
            notes_to_text([(bad, 0, tpq)], meta(), 0)


def test_every_grid_position_and_last_slot():
    tpq = 4  # 1 tick = 1/16
    notes = [(60 + i % 12, i, 1) for i in range(16)]
    text = notes_to_text(notes, meta(n_bars=1, tpq=tpq), 0)
    positions = [item.split("@")[1].split(" ")[0] for item in body_of(text)[7:-1].split(", ")]
    assert positions == ["1", "1.25", "1.5", "1.75", "2", "2.25", "2.5", "2.75",
                         "3", "3.25", "3.5", "3.75", "4", "4.25", "4.5", "4.75"]
    assert text_to_notes(text) == notes


# ----------------------------------------------------------------------------- quantize rules


def test_quantize_rounds_to_nearest_sixteenth_ties_up():
    tpq = 480  # 1/16 = 120 ticks, half = 60
    q = quantize([(60, 59, 120), (62, 60, 120), (64, 179, 1)], tpq, 1)
    assert q == [(60, 0, 120), (62, 120, 120), (64, 120, 120)]


def test_quantize_min_duration_and_zero_length():
    tpq = 480
    assert quantize([(60, 0, 0), (62, 0, 10), (64, 0, 59), (65, 0, 61)], tpq, 1) == [
        (60, 0, 120), (62, 0, 120), (64, 0, 120), (65, 0, 120)]
    assert quantize([(60, 0, 179)], tpq, 1) == [(60, 0, 120)]
    assert quantize([(60, 0, 180)], tpq, 1) == [(60, 0, 240)]


def test_quantize_window_bounds():
    tpq = 480
    bar = 4 * tpq
    notes = [(60, -61, 500), (61, -60, 500), (62, 2 * bar - 61, 500), (63, 2 * bar - 60, 10)]
    # -61 rounds to step -1 (dropped); -60 ties up to 0 (kept); 2*bar-61 -> last step (kept, cut);
    # 2*bar-60 rounds to the window end (dropped)
    assert quantize(notes, tpq, 2) == [(61, 0, 480), (62, 2 * bar - 120, 120)]


def test_quantize_same_pitch_same_onset_keeps_longest():
    q = quantize([(60, 0, 120), (60, 10, 480), (60, -10, 240), (64, 0, 120)], 480, 1)
    assert q == [(60, 0, 480), (64, 0, 120)]


def test_quantize_same_pitch_overlap_cut_at_next_onset():
    q = quantize([(60, 0, 960), (60, 240, 240), (62, 0, 960), (62, 960, 480)], 480, 1)
    assert q == [(60, 0, 240), (62, 0, 960), (60, 240, 240), (62, 960, 480)]


def test_quantize_non_multiple_of_four_tpq():
    # tpq = 95: 1/16 = 23.75 ticks
    q = quantize([(60, 95, 95), (62, 12, 1)], 95, 1, out_tpq=480)
    assert q == [(62, 120, 120), (60, 480, 480)]
    with pytest.raises(ValueError):
        quantize([(60, 0, 95)], 95, 1)  # output grid would not fall on whole ticks
    text = notes_to_text([(60, 95, 95)], meta(n_bars=1, tpq=95), 0)  # rendering is fine
    assert body_of(text) == "Bar 1: C4@2 (1)."


def test_quantize_accepts_extra_fields_and_namedtuple():
    assert quantize([(60, 0, 480, 100)], 480, 1) == [Note(60, 0, 480)]
    assert quantize([Note(60, 0, 480)], 480, 1, out_tpq=4) == [(60, 0, 4)]


# ----------------------------------------------------------------------------- parser


def test_parser_ignores_any_prefix_and_whitespace():
    want = text_to_notes(SPEC_EXAMPLE)
    assert text_to_notes("Some header. 3 bars, 1.5 beats. " + SPEC_EXAMPLE) == want
    assert text_to_notes("Bar 1:C4@1(1) ,E4 @ 2 (1),  G4@3 (2.00).\nBar 2:  rest. ") == want
    assert text_to_notes(SPEC_EXAMPLE, tpq=480) == [(60, 0, 480), (64, 480, 480), (67, 960, 960)]


@pytest.mark.parametrize(
    "bad",
    [
        "no body here",
        "Bar 2: rest.",                                  # does not start at 1
        "Bar 1: rest. Bar 3: rest.",                     # gap
        "Bar 1: rest. Bar 1: rest.",                     # repeated
        "Bar 1: rest",                                   # missing period
        "Bar 1: .",                                      # empty bar must say rest
        "Bar 1: rest, C4@1 (1).",
        "Bar 1: Db4@1 (1).",                             # flats not allowed
        "Bar 1: C4@5 (1).",                              # beat 5 does not exist in 4/4
        "Bar 1: C4@0.75 (0.25).",
        "Bar 1: C4@1.1 (1).",                            # off the 1/16 grid
        "Bar 1: C4@1 (0.3).",
        "Bar 1: C4@1 (0).",
        "Bar 1: C4@4 (2).",                              # runs past a 1-bar window
        "Bar 1: C4@1 (1) E4@2 (1).",                     # missing comma
        "Bar 1: C4@1 (1),.",
        "Bar 1: G#9@1 (1).",                             # pitch 128
        "Bar 1: rest. trailing junk",
    ],
)
def test_parser_rejects(bad):
    with pytest.raises(ValueError):
        text_to_notes(bad)


@pytest.mark.parametrize("bad_tpq", [0, 6, 95])
def test_parser_rejects_bad_tpq(bad_tpq):
    with pytest.raises(ValueError):
        text_to_notes(SPEC_EXAMPLE, bad_tpq)


# ----------------------------------------------------------------------------- randomized property


def ref_quantize(notes, tpq, n_bars, out_tpq):
    """Independent re-implementation of the quantize rules (Fractions, per-pitch grouping)."""
    window = 16 * n_bars

    def step(tick):
        return math.floor(Fraction(4 * tick, tpq) + Fraction(1, 2))

    best = {}
    for p, s, d, *_ in notes:
        qs = step(s)
        if 0 <= qs < window:
            qe = min(max(step(s + d), qs + 1), window)
            best[(p, qs)] = max(best.get((p, qs), 0), qe)
    out = []
    for p in sorted({p for p, _ in best}):
        onsets = sorted(qs for pp, qs in best if pp == p)
        for i, qs in enumerate(onsets):
            qe = best[(p, qs)]
            if i + 1 < len(onsets):
                qe = min(qe, onsets[i + 1])
            out.append((p, qs, qe - qs))
    k = out_tpq // 4
    return sorted(((p, s * k, d * k) for p, s, d in out), key=lambda n: (n[1], n[0], n[2]))


TPQS = [1, 3, 4, 7, 8, 24, 95, 96, 100, 120, 192, 384, 480, 960]


def random_case(rng):
    tpq = rng.choice(TPQS)
    n_bars = rng.randint(1, 4)
    window = n_bars * 4 * tpq
    notes = []
    for _ in range(rng.choice([0, 1, 3, 10, 30, 60])):
        if rng.random() < 0.3 and notes:  # chord tone / repeated onset
            start = rng.choice(notes)[1]
        elif rng.random() < 0.4:  # on a 1/16 grid point (ticks may be fractional for odd tpq)
            start = round(rng.randint(-2, n_bars * 16 + 2) * tpq / 4)
        else:  # anywhere, including before / after the window
            start = rng.randint(-tpq, window + tpq)
        r = rng.random()
        if r < 0.1:
            dur = 0
        elif r < 0.5:
            dur = rng.randint(1, max(1, tpq // 2))
        else:
            dur = rng.randint(1, window + tpq)
        pitch = rng.choice([0, 127, rng.randint(0, 127), rng.randint(36, 84), rng.randint(36, 84)])
        notes.append((pitch, start, dur))
    program = rng.randint(0, 127)
    bpm = rng.choice([120, 90.0, rng.uniform(30, 240)])
    out_tpq = tpq if tpq % 4 == 0 else rng.choice([4, 96, 480])
    return notes, meta(n_bars=n_bars, tpq=tpq, program=program, bpm=bpm,
                       is_drum=rng.random() < 0.1), out_tpq


@pytest.mark.parametrize("seed", range(10))
def test_random_roundtrip(seed):
    rng = random.Random(seed)
    for _ in range(300):
        notes, m, out_tpq = random_case(rng)
        tpq, n_bars = m["tpq"], m["n_bars"]
        q = quantize(notes, tpq, n_bars, out_tpq=out_tpq)
        assert q == ref_quantize(notes, tpq, n_bars, out_tpq)

        # quantized notes are clean: on grid, inside the window, no same-pitch overlap
        step = out_tpq // 4
        end = n_bars * 4 * out_tpq
        for p, s, d in q:
            assert s % step == 0 and d % step == 0 and d >= step and 0 <= s and s + d <= end
        last_end = {}
        for p, s, d in q:
            assert last_end.get(p, -1) <= s
            last_end[p] = s + d
        assert quantize(q, out_tpq, n_bars) == q  # idempotent

        bodies = set()
        for tid in range(N_TEMPLATES):
            text = notes_to_text(notes, m, tid)
            assert text_to_notes(text, out_tpq) == q  # the acceptance property
            n, steps = parse_body(text)
            assert n == n_bars
            # canonical: re-rendering the parsed notes reproduces the text exactly
            assert notes_to_text(steps, {**m, "tpq": 4}, tid) == text
            bodies.add(body_of(text))
        assert len(bodies) == 1


def test_docs_examples_are_valid():
    """Every example text in docs/text_format.md parses and is in canonical form."""
    from pathlib import Path

    from relabel.textfmt import TEMPLATES, render_body

    doc = Path(__file__).resolve().parents[1] / "docs" / "text_format.md"
    if not doc.exists():
        pytest.skip("docs/text_format.md not present")
    lines = [ln for ln in doc.read_text(encoding="utf-8").splitlines() if "Bar 1:" in ln and "@" in ln]
    assert len(lines) >= N_TEMPLATES
    prefixes = [t.split("{")[0] for t in TEMPLATES]
    for line in lines:
        n_bars, steps = parse_body(line)
        assert body_of(line) == render_body(steps, n_bars)
        assert line == SPEC_EXAMPLE or any(p and line.startswith(p) for p in prefixes) or line[0].isdigit()


# ----------------------------------------------------------------------------- MIDI file round trip


def test_quantized_notes_survive_a_midi_file(tmp_path):
    """What T4 will do: quantized notes -> .mid (symusic) -> read back -> same notes."""
    symusic = pytest.importorskip("symusic")
    rng = random.Random(123)
    tpq = 480
    for i in range(30):
        notes, m, _ = random_case(rng)
        q = quantize(notes, m["tpq"], m["n_bars"], out_tpq=tpq)
        score = symusic.Score(tpq)
        track = symusic.Track(name="", program=m["program"], is_drum=m["is_drum"])
        for p, s, d in q:
            track.notes.append(symusic.Note(s, d, p, 80))
        score.tracks.append(track)
        path = tmp_path / f"{i}.mid"
        score.dump_midi(str(path))
        back = symusic.Score(str(path))
        assert back.ticks_per_quarter == tpq
        got = [(n.pitch, n.time, n.duration) for t in back.tracks for n in t.notes]
        assert quantize(got, tpq, m["n_bars"]) == q
        assert sorted(got, key=lambda n: (n[1], n[0], n[2])) == q
