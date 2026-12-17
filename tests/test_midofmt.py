"""Tests for relabel/midofmt.py (PLAN.md T6): small code-generated MIDI files round-trip exactly."""

from __future__ import annotations

import io
from pathlib import Path

import mido
import pytest

from relabel.midofmt import (
    TPB_PREFIX,
    kept_messages,
    midi_to_bytes,
    midi_to_mido_text,
    mido_text_to_midi,
    split_prefix,
)

ROOT = Path(__file__).resolve().parents[1]
TS = mido.MetaMessage("time_signature", numerator=4, denominator=4, clocks_per_click=24,
                      notated_32nd_notes_per_beat=8, time=0)
TEMPO = mido.MetaMessage("set_tempo", tempo=500000, time=0)
PROG = mido.Message("program_change", channel=0, program=33, time=0)


def make_midi(msgs, tpb=480, extra_meta=True) -> mido.MidiFile:
    """One-track type-1 file; optionally with a track name and end_of_track (both dropped by the text)."""
    track = mido.MidiTrack()
    if extra_meta:
        track.append(mido.MetaMessage("track_name", name="bass", time=0))
    track.extend(msgs)
    if extra_meta:
        track.append(mido.MetaMessage("end_of_track", time=1))
    return mido.MidiFile(type=1, ticks_per_beat=tpb, tracks=[track])


def on(note, t, vel=80, ch=0):
    return mido.Message("note_on", channel=ch, note=note, velocity=vel, time=t)


def off(note, t, vel=80, ch=0):
    return mido.Message("note_off", channel=ch, note=note, velocity=vel, time=t)


def strs(msgs):
    return [str(m) for m in msgs]


def abs_notes(mid: mido.MidiFile):
    """(pitch, start, dur) from absolute ticks, FIFO pairing per (channel, pitch); note_on vel 0 = off."""
    t, open_, out = 0, {}, []
    for msg in mid.tracks[0]:
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0:
            open_.setdefault((msg.channel, msg.note), []).append(t)
        elif msg.type in ("note_off", "note_on"):
            start = open_[(msg.channel, msg.note)].pop(0)
            out.append((msg.note, start, t - start))
    return sorted(out, key=lambda x: (x[1], x[0]))


def round_trip(mid: mido.MidiFile) -> tuple[str, mido.MidiFile]:
    text = midi_to_mido_text(mid)
    back = mido_text_to_midi(text)
    assert strs(back.tracks[0]) == strs(kept_messages(mid.tracks[0]))
    assert back.ticks_per_beat == mid.ticks_per_beat
    # also through real file bytes
    again = mido.MidiFile(file=io.BytesIO(midi_to_bytes(back)))
    assert strs(kept_messages(again.tracks[0])) == strs(back.tracks[0])
    assert midi_to_mido_text(again) == text
    return text, back


# --------------------------------------------------------------------------- round trips

def test_note_off_melody_exact_text():
    mid = make_midi([TS, TEMPO, PROG, on(48, 720), off(48, 480), on(52, 0), off(52, 240)])
    text, back = round_trip(mid)
    assert text == "\n".join([
        "ticks_per_beat=480",
        "MetaMessage('time_signature', numerator=4, denominator=4, clocks_per_click=24, "
        "notated_32nd_notes_per_beat=8, time=0)",
        "MetaMessage('set_tempo', tempo=500000, time=0)",
        "program_change channel=0 program=33 time=0",
        "note_on channel=0 note=48 velocity=80 time=720",
        "note_off channel=0 note=48 velocity=80 time=480",
        "note_on channel=0 note=52 velocity=80 time=0",
        "note_off channel=0 note=52 velocity=80 time=240",
    ])
    assert abs_notes(back) == [(48, 720, 480), (52, 1200, 240)]


def test_note_on_velocity_zero_kept_as_is():
    mid = make_midi([TS, TEMPO, PROG, on(60, 0), on(60, 480, vel=0), on(62, 0), on(62, 240, vel=0)])
    text, back = round_trip(mid)
    assert "note_on channel=0 note=60 velocity=0 time=480" in text
    assert "note_off" not in text
    assert [m.type for m in back.tracks[0][3:]] == ["note_on"] * 4
    assert abs_notes(back) == [(60, 0, 480), (62, 480, 240)]


def test_mixed_note_off_styles():
    mid = make_midi([TS, TEMPO, PROG, on(60, 0), off(60, 240), on(64, 0), on(64, 240, vel=0)])
    text, back = round_trip(mid)
    assert text.count("note_off") == 1 and "note=64 velocity=0" in text
    assert abs_notes(back) == [(60, 0, 240), (64, 240, 240)]


def test_chord_simultaneous_onsets():
    chord = [on(60, 120), on(64, 0), on(67, 0), off(60, 960), off(64, 0), off(67, 0)]
    mid = make_midi([TS, TEMPO, PROG] + chord)
    text, back = round_trip(mid)
    assert abs_notes(back) == [(60, 120, 960), (64, 120, 960), (67, 120, 960)]
    assert text.count("time=0") == 3 + 4  # 3 header messages + 2 chord onsets + 2 chord offsets


def test_tempo_and_time_signature_values():
    ts = mido.MetaMessage("time_signature", numerator=3, denominator=8, clocks_per_click=12,
                          notated_32nd_notes_per_beat=8, time=0)
    tempo = mido.MetaMessage("set_tempo", tempo=461538, time=0)
    tempo2 = mido.MetaMessage("set_tempo", tempo=600000, time=960)
    mid = make_midi([ts, tempo, PROG, on(40, 0), off(40, 960), tempo2, on(41, 0), off(41, 120)], tpb=96)
    text, back = round_trip(mid)
    assert text.startswith("ticks_per_beat=96\n")
    metas = [m for m in back.tracks[0] if m.is_meta]
    assert [(m.type, m.time) for m in metas] == [("time_signature", 0), ("set_tempo", 0), ("set_tempo", 960)]
    assert (metas[0].numerator, metas[0].denominator, metas[0].clocks_per_click) == (3, 8, 12)
    assert [m.tempo for m in metas[1:]] == [461538, 600000]
    assert abs_notes(back) == [(40, 0, 960), (41, 1920, 120)]


def test_other_channel_messages_kept():
    msgs = [TS, TEMPO, mido.Message("program_change", channel=3, program=0, time=0),
            mido.Message("control_change", channel=3, control=64, value=127, time=0),
            on(50, 10, ch=3), mido.Message("pitchwheel", channel=3, pitch=-200, time=5), off(50, 100, ch=3)]
    text, back = round_trip(make_midi(msgs))
    assert "control_change channel=3 control=64 value=127 time=0" in text
    assert "pitchwheel channel=3 pitch=-200 time=5" in text


def test_dropped_meta_delta_carried_forward():
    """A dropped meta with a non-zero delta: its delta moves to the next kept message (absolute ticks kept)."""
    msgs = [TS, TEMPO, PROG, on(60, 0), mido.MetaMessage("marker", text="x", time=100), off(60, 380),
            mido.MetaMessage("text", text="y", time=20), mido.MetaMessage("lyrics", text="z", time=30), on(62, 50),
            off(62, 480)]
    text, back = round_trip(make_midi(msgs))
    assert "marker" not in text and "track_name" not in text and "end_of_track" not in text
    assert "note_off channel=0 note=60 velocity=80 time=480" in text
    assert "note_on channel=0 note=62 velocity=80 time=100" in text
    assert abs_notes(back) == [(60, 0, 480), (62, 580, 480)]


def test_from_path_and_full_prompt(tmp_path):
    mid = make_midi([TS, TEMPO, PROG, on(48, 0), off(48, 480)])
    p = tmp_path / "x.mid"
    mid.save(p)
    body = midi_to_mido_text(p)
    assert body == midi_to_mido_text(mid)
    prompt = "Play these notes on bass, 4/4 at 120 BPM, 1 bar. " + body
    pre, b = split_prefix(prompt)
    assert pre == "Play these notes on bass, 4/4 at 120 BPM, 1 bar. " and b == body
    assert strs(mido_text_to_midi(prompt).tracks[0]) == strs(mido_text_to_midi(body).tracks[0])


def test_empty_track_and_no_metas():
    text, back = round_trip(make_midi([], extra_meta=False))
    assert text == "ticks_per_beat=480" and len(back.tracks[0]) == 0
    text, _ = round_trip(make_midi([on(1, 0), off(1, 1)], tpb=1, extra_meta=False))
    assert text.splitlines()[0] == "ticks_per_beat=1"


# --------------------------------------------------------------------------- errors

def test_multi_track_rejected():
    mid = make_midi([TS, TEMPO])
    mid.tracks.append(mido.MidiTrack([on(60, 0), off(60, 1)]))
    with pytest.raises(ValueError, match="single-track"):
        midi_to_mido_text(mid)


GOOD = "ticks_per_beat=480\nMetaMessage('set_tempo', tempo=500000, time=0)\nnote_on channel=0 note=48 velocity=80 time=0"


@pytest.mark.parametrize("bad", [
    "",                                                         # no ticks_per_beat
    "note_on channel=0 note=48 velocity=80 time=0",             # no ticks_per_beat
    "ticks_per_beat=0",                                         # out of range
    "ticks_per_beat=48x0",
    "ticks_per_beat=480\n",                                     # trailing empty line (strict)
    "ticks_per_beat=480\nticks_per_beat=480",
    "ticks_per_beat=480\nMetaMessage('end_of_track', time=0)",  # meta not in the format
    "ticks_per_beat=480\nMetaMessage('track_name', name='x', time=0)",
    "ticks_per_beat=480\nMetaMessage('set_tempo', time=0)",     # missing field
    "ticks_per_beat=480\nMetaMessage('set_tempo', tempo=500000, tempo=1, time=0)",
    "ticks_per_beat=480\nMetaMessage('set_tempo', tempo=500000, time=-1)",
    "ticks_per_beat=480\nMetaMessage('set_tempo', time=0, tempo=500000)",  # not canonical order
    "ticks_per_beat=480\nMetaMessage(\"set_tempo\", tempo=500000, time=0)",
    "ticks_per_beat=480\nnote_on channel=0 note=48 velocity=80 time=0 ",   # trailing space
    "ticks_per_beat=480\nnote_on  channel=0 note=48 velocity=80 time=0",
    "ticks_per_beat=480\nnote_on note=48 time=0",               # missing fields (strict)
    "ticks_per_beat=480\nnote_on channel=0 note=48 velocity=80 time=7.5",
    "ticks_per_beat=480\nnote_on channel=0 note=48 velocity=80 time=-5",
    "ticks_per_beat=480\nnote_on channel=0 note=200 velocity=80 time=0",
    "ticks_per_beat=480\nnote_on channel=16 note=48 velocity=80 time=0",
    "ticks_per_beat=480\nfoo channel=0 time=0",
    "ticks_per_beat=480\nBar 1: C4@1 (1).",
])
def test_bad_text_raises_value_error(bad):
    with pytest.raises(ValueError):
        mido_text_to_midi(bad)


def test_lenient_mode():
    text = "x ticks_per_beat=480\n  note_on note=48 time=0 \n\nnote_off note=48 time=480.0\n"
    back = mido_text_to_midi(text, strict=False)
    assert strs(back.tracks[0]) == ["note_on channel=0 note=48 velocity=64 time=0",
                                    "note_off channel=0 note=48 velocity=64 time=480"]
    with pytest.raises(ValueError):
        mido_text_to_midi(text)
    with pytest.raises(ValueError):
        mido_text_to_midi("ticks_per_beat=480\nnote_on note=48 time=1.5", strict=False)
    assert len(mido_text_to_midi(GOOD).tracks[0]) == 2


# --------------------------------------------------------------------------- a real window (if present)

WIN = sorted((ROOT / "data" / "windows" / "l1").glob("*.mid"))[:3] if (ROOT / "data" / "windows" / "l1").is_dir() else []


@pytest.mark.skipif(not WIN, reason="no window .mid files")
@pytest.mark.parametrize("path", WIN, ids=lambda p: p.stem)
def test_real_window_round_trip(path):
    mid = mido.MidiFile(path)
    text, back = round_trip(mid)
    assert text.startswith(TPB_PREFIX + "480\n")
    assert abs_notes(back) == abs_notes(mid)
    # only end_of_track is dropped in the L1 windows
    assert len(back.tracks[0]) == len(mid.tracks[0]) - 1 and mid.tracks[0][-1].type == "end_of_track"
