"""Tests for relabel/sftfmt.py (S0, SFT token format). Run: python -m pytest tests/ -q"""

import json
from pathlib import Path

import mido
import pytest
from anticipation.vocab import AUTOREGRESS, DUR_OFFSET, NOTE_OFFSET, REST

from relabel import sftfmt
from relabel.mtfmt import text_to_parts
from relabel.sfteval import ENote, ids_to_notes
from relabel.sftfmt import (
    BOS,
    EOS,
    IGNORE_INDEX,
    LLAMA_VOCAB_SIZE,
    MAX_LEN,
    MIDI_BOS,
    PAD,
    SYSTEM,
    build_example,
    labels_for,
    midi_ids,
    prompt_ids,
    prompt_text,
)
from relabel.textfmt import text_to_notes
from relabel.tokens import find_tokenizer

ROOT = Path(__file__).resolve().parents[1]
V = LLAMA_VOCAB_SIZE


class _Enc:
    def __init__(self, ids):
        self.ids = ids


class CharTok:
    """Stand-in for tokenizers.Tokenizer: one id per character; the default call adds BOS like Llama 3.2."""

    def encode(self, s, add_special_tokens=True):
        return _Enc(([BOS] if add_special_tokens else []) + [1 + ord(c) % 5000 for c in s])


class ListTok:
    """Stand-in for a transformers tokenizer: encode returns a plain list."""

    def encode(self, s, add_special_tokens=True):
        return ([BOS] if add_special_tokens else []) + [1 + ord(c) % 5000 for c in s]


def write_mid(path, parts, bpm=120, tpq=480):
    """parts: {program: [(pitch, start_tick, dur_tick), ...]}, one channel per program (0, 1, ...)."""
    mid = mido.MidiFile(type=1, ticks_per_beat=tpq)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    events = []
    for ch, (program, notes) in enumerate(sorted(parts.items())):
        tr.append(mido.Message("program_change", channel=ch, program=program, time=0))
        for p, s, d in notes:
            events.append((s, 1, ch, p))
            events.append((s + d, 0, ch, p))
    events.sort(key=lambda e: (e[0], e[1], e[2], e[3]))  # note-offs before note-ons at the same tick
    now = 0
    for t, on, ch, p in events:
        tr.append(mido.Message("note_on" if on else "note_off", channel=ch, note=p, velocity=80, time=t - now))
        now = t
    mid.save(str(path))
    return str(path)


# --------------------------------------------------------------------------- constants


def test_constants():
    assert LLAMA_VOCAB_SIZE == 128_256
    assert (BOS, EOS, PAD) == (128_000, 128_001, 128_009)
    assert AUTOREGRESS == 55_026 and MIDI_BOS == 183_282 == V + AUTOREGRESS
    assert MAX_LEN == 2048 and IGNORE_INDEX == -100
    assert SYSTEM.endswith("description: ") and SYSTEM.startswith("You are a world-class composer.")


def test_system_matches_plan():
    plan = ROOT / "PLAN.md"
    if not plan.exists():
        pytest.skip("PLAN.md not present")
    assert SYSTEM in plan.read_text(encoding="utf-8")


def test_prompt_text_adds_one_space():
    assert prompt_text("Play C4.") == SYSTEM + "Play C4. "


# --------------------------------------------------------------------------- prompt / example structure


@pytest.mark.parametrize("tok", [CharTok(), ListTok()])
def test_prompt_ids_structure(tok):
    ids = prompt_ids("abc", tok)
    assert ids[0] == BOS and ids[-1] == MIDI_BOS
    assert ids[1:-1] == [1 + ord(c) % 5000 for c in SYSTEM + "abc "]
    assert BOS not in ids[1:]  # BOS added exactly once


def test_build_example_and_labels(tmp_path):
    notes = [(60, 0, 480), (64, 480, 240), (67, 960, 960)]
    path = write_mid(tmp_path / "a.mid", {33: notes})
    ids, n_prompt = build_example("Bass line.", path, CharTok())
    assert ids[:n_prompt] == prompt_ids("Bass line.", CharTok())
    target = ids[n_prompt:]
    assert len(target) == 3 * len(notes) + 1 and target[-1] == EOS and EOS not in target[:-1]
    assert all(V <= x < V + REST for x in target[:-1])
    labels = labels_for(ids, n_prompt)
    assert labels[:n_prompt] == [IGNORE_INDEX] * n_prompt and labels[n_prompt:] == target
    assert sum(1 for x in labels if x != IGNORE_INDEX) == 3 * len(notes) + 1


def test_midi_ids_values(tmp_path):
    # 120 BPM, tpq 480: one beat = 0.5 s = 50 x 10 ms
    path = write_mid(tmp_path / "b.mid", {33: [(60, 0, 480), (62, 720, 240)]})
    assert midi_ids(path) == [V + 0, V + DUR_OFFSET + 50, V + NOTE_OFFSET + 33 * 128 + 60,
                              V + 75, V + DUR_OFFSET + 25, V + NOTE_OFFSET + 33 * 128 + 62]


def test_midi_ids_accepts_path_objects(tmp_path):
    path = write_mid(tmp_path / "c.mid", {0: [(60, 0, 480)]})
    assert midi_ids(Path(path)) == midi_ids(path)


def test_pad_rest_inserts_and_decoder_drops_rests(tmp_path):
    # two notes 3 s apart (120 BPM: 6 beats) -> REST at 1 s and 2 s
    path = write_mid(tmp_path / "d.mid", {0: [(60, 0, 480), (62, 6 * 480, 480)]})
    plain, padded = midi_ids(path), midi_ids(path, pad_rest=True)
    rests = [i for i in range(2, len(padded), 3) if padded[i] == V + REST]
    assert len(padded) == len(plain) + 6 and len(rests) == 2
    assert [padded[i - 2] - V for i in rests] == [100, 200]
    dec_plain = ids_to_notes(plain + [EOS], 120, 2)
    dec_pad = ids_to_notes(padded + [EOS], 120, 2)
    assert dec_pad.valid and dec_pad.n_rest == 2 and dec_pad.notes == dec_plain.notes


def test_labels_for_rejects_bad_n_prompt():
    with pytest.raises(ValueError):
        labels_for([1, 2, 3], 0)
    with pytest.raises(ValueError):
        labels_for([1, 2, 3], 4)


def test_target_order_is_anticipation_order(tmp_path):
    # chord at the same time over two programs: time ascending, ties by (program, pitch)
    path = write_mid(tmp_path / "e.mid", {40: [(72, 0, 480)], 0: [(64, 0, 480), (60, 0, 480)]})
    notes = [(x - V - NOTE_OFFSET) for x in midi_ids(path)[2::3]]
    assert notes == sorted(notes)


# --------------------------------------------------------------------------- real tokenizer (if cached)

TOK_PATH = find_tokenizer()
needs_tok = pytest.mark.skipif(TOK_PATH is None, reason="Llama 3.2 tokenizer.json not in the HF cache")


@needs_tok
def test_real_tokenizer_matches_default_call():
    tok = sftfmt.load_tokenizer(TOK_PATH)
    text = "A 2-bar piano part in 4/4, tempo 120. Notes: Bar 1: C4@1 (1). Bar 2: rest."
    ids = prompt_ids(text, tok)
    assert ids == tok.encode(SYSTEM + text + " ").ids + [MIDI_BOS]  # default call adds BOS
    assert len(tok.encode(SYSTEM, add_special_tokens=False).ids) == 18
    assert tok.decode(ids[1:-1]) == SYSTEM + text + " "


@needs_tok
def test_real_tokenizer_pieces_differ_from_whole():
    # why the prompt is tokenized as one string: the system prompt's trailing space merges into the next word
    tok = sftfmt.load_tokenizer(TOK_PATH)
    text = "Instruments: piano. Bar 1: C4@1 (1)."
    whole = tok.encode(SYSTEM + text + " ", add_special_tokens=False).ids
    pieces = sum((tok.encode(s, add_special_tokens=False).ids for s in (SYSTEM, text, " ")), [])
    assert whole != pieces


# --------------------------------------------------------------------------- real windows (if present)


def _first_rows(name, n):
    path = ROOT / "data" / "out" / f"{name}.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for _, line in zip(range(n), fh)]


@pytest.mark.parametrize("rec", _first_rows("l1_v0", 3) + _first_rows("mt_v0", 3), ids=lambda r: r["id"])
def test_real_window_target_decodes_to_text(rec):
    ids, n_prompt = build_example(rec["text"], ROOT / rec["midi_path"], CharTok())
    target = ids[n_prompt:]
    assert len(target) == rec["n_midi_tokens"] + 1
    dec = ids_to_notes(target, rec["attrs"]["bpm"], rec["n_bars"])
    assert dec.valid
    if rec["level"] == "L1":
        prog = rec["attrs"]["program"]
        want = sorted(ENote(n.start, n.dur, n.pitch, prog) for n in text_to_notes(rec["text"]))
    else:
        want = sorted(ENote(n.start, n.dur, n.pitch, p) for p, ns in text_to_parts(rec["text"]).items() for n in ns)
    assert sorted(dec.notes) == want
