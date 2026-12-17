"""mido text format: a single-track MIDI file written as one mido message per line, and parsed back.

PLAN.md T6 ("mido 序列化版"). The same L1 windows as ``relabel.textfmt``, only the body is different:
instead of ``Bar 1: C4@1 (1), ...`` the body is the file's own message list as mido prints it.

Body
----
::

    ticks_per_beat=480
    MetaMessage('time_signature', numerator=4, denominator=4, clocks_per_click=24, notated_32nd_notes_per_beat=8, time=0)
    MetaMessage('set_tempo', tempo=500000, time=0)
    program_change channel=0 program=0 time=0
    note_on channel=0 note=48 velocity=80 time=720
    note_off channel=0 note=48 velocity=80 time=480
    ...

* Line 1 is ``ticks_per_beat=<tpq>``; then one line per message, in track order, joined with ``"\\n"``.
* Plain (channel / system) messages are written as mido's own ``str(msg)`` and parsed with
  ``mido.Message.from_str``. Note-offs are written exactly as in the file (``note_off`` or
  ``note_on velocity=0``), never rewritten.
* Of the meta messages only ``time_signature`` and ``set_tempo`` are kept, written as mido's own
  ``str(msg)`` (``MetaMessage('set_tempo', tempo=500000, time=0)``) and read back by a small parser here.
  All other meta messages (``end_of_track``, ``track_name``, ...) are dropped.
* ``time`` is the delta in ticks from the previous message, as in the file. When a dropped meta
  message carries a non-zero delta, that delta is added to the next kept message, so every kept
  message keeps its absolute tick (the final ``end_of_track``'s delta is lost; it carries no note).
  In the L1 windows the only dropped message is the final ``end_of_track``, so every ``time`` is the
  file's own value.
* v0 is single-track: a file with more than one track raises ``ValueError`` (a multi-track version
  needs a track separator; not defined yet).

Parsing
-------
``mido_text_to_midi(text)`` reads from the first ``ticks_per_beat=`` on, so the full prompt (template
prefix + body) can be passed, like ``textfmt.text_to_notes``. With ``strict=True`` (default) every line
must be exactly what ``str(msg)`` prints for the parsed message (one canonical text per MIDI) and
``time`` must be a non-negative integer; ``strict=False`` accepts whatever ``mido.Message.from_str``
accepts (missing fields take mido's defaults). Every malformed input raises ``ValueError``.

The result is a type-1 ``mido.MidiFile`` with one track; mido appends ``end_of_track`` when it is saved.
"""

from __future__ import annotations

import io
import os
import re
from typing import Iterable, Union

import mido

__all__ = [
    "KEPT_META",
    "TPB_PREFIX",
    "midi_to_mido_text",
    "mido_text_to_midi",
    "split_prefix",
    "kept_messages",
    "midi_to_bytes",
]

#: meta message type -> its attributes in mido's ``str()`` order (``time`` last)
KEPT_META: dict[str, tuple[str, ...]] = {
    "time_signature": ("numerator", "denominator", "clocks_per_click", "notated_32nd_notes_per_beat"),
    "set_tempo": ("tempo",),
}
TPB_PREFIX = "ticks_per_beat="

_TPB_RE = re.compile(r"ticks_per_beat=(\d+)\Z")
_META_RE = re.compile(r"MetaMessage\('([a-z_]+)'((?:, [a-z0-9_]+=-?\d+)*)\)\Z")
_ARG_RE = re.compile(r", ([a-z0-9_]+)=(-?\d+)")

MidiLike = Union[str, os.PathLike, mido.MidiFile]


# --------------------------------------------------------------------------- MIDI -> text

def _load(src: MidiLike) -> mido.MidiFile:
    if isinstance(src, mido.MidiFile):
        return src
    return mido.MidiFile(os.fspath(src))


def kept_messages(track: Iterable[mido.Message]) -> list:
    """The messages the text keeps, with dropped meta deltas carried into the next kept message."""
    out, carry = [], 0
    for msg in track:
        if msg.is_meta and msg.type not in KEPT_META:
            carry += msg.time
            continue
        out.append(msg.copy(time=msg.time + carry) if carry else msg)
        carry = 0
    return out


def midi_to_mido_text(src: MidiLike) -> str:
    """Body text of a single-track MIDI file (path or ``mido.MidiFile``); see the module docstring."""
    mid = _load(src)
    if len(mid.tracks) != 1:
        raise ValueError(f"midofmt v0 is single-track; file has {len(mid.tracks)} tracks")
    lines = [f"{TPB_PREFIX}{int(mid.ticks_per_beat)}"]
    for msg in kept_messages(mid.tracks[0]):
        line = str(msg)
        if "\n" in line:
            raise ValueError(f"message prints over several lines: {line!r}")
        lines.append(line)
    return "\n".join(lines)


# --------------------------------------------------------------------------- text -> MIDI

def split_prefix(text: str) -> tuple[str, str]:
    """(prefix, body): body starts at the first ``ticks_per_beat=``; ValueError if there is none."""
    i = text.find(TPB_PREFIX)
    if i < 0:
        raise ValueError(f"no {TPB_PREFIX!r} line in text")
    return text[:i], text[i:]


def _parse_meta(line: str, strict: bool) -> mido.MetaMessage:
    m = _META_RE.match(line)
    if not m:
        raise ValueError(f"bad meta message line: {line!r}")
    mtype = m.group(1)
    if mtype not in KEPT_META:
        raise ValueError(f"meta type {mtype!r} is not part of the format (only {sorted(KEPT_META)})")
    args = _ARG_RE.findall(m.group(2))
    keys = [k for k, _ in args]
    want = list(KEPT_META[mtype]) + ["time"]
    if sorted(keys) != sorted(want) or len(set(keys)) != len(keys):
        raise ValueError(f"{mtype} needs exactly the fields {want}, got {keys}: {line!r}")
    vals = {k: int(v) for k, v in args}
    if vals["time"] < 0:
        raise ValueError(f"negative time: {line!r}")
    try:
        msg = mido.MetaMessage(mtype, **vals)
    except (ValueError, TypeError) as ex:
        raise ValueError(f"invalid {mtype}: {ex}: {line!r}") from None
    if strict and str(msg) != line:
        raise ValueError(f"not in canonical form (expected {str(msg)!r}): {line!r}")
    return msg


def _parse_plain(line: str, strict: bool) -> mido.Message:
    try:
        msg = mido.Message.from_str(line)
    except Exception as ex:  # noqa: BLE001  -- mido raises ValueError/TypeError/KeyError/...
        raise ValueError(f"bad message line ({type(ex).__name__}: {ex}): {line!r}") from None
    if strict:
        if type(msg.time) is not int or msg.time < 0:
            raise ValueError(f"time must be a non-negative integer: {line!r}")
        if str(msg) != line:
            raise ValueError(f"not in canonical form (expected {str(msg)!r}): {line!r}")
    elif msg.time < 0 or msg.time != int(msg.time):
        raise ValueError(f"time must be a non-negative integer: {line!r}")
    else:
        msg = msg.copy(time=int(msg.time))
    return msg


def mido_text_to_midi(text: str, *, strict: bool = True) -> mido.MidiFile:
    """Parse a body (or a full prompt containing one) into a type-1, one-track ``mido.MidiFile``."""
    _, body = split_prefix(text)
    lines = body.split("\n")
    m = _TPB_RE.match(lines[0])
    if not m:
        raise ValueError(f"first body line must be 'ticks_per_beat=<int>', got {lines[0]!r}")
    tpb = int(m.group(1))
    if tpb <= 0 or tpb >= 1 << 15:
        raise ValueError(f"ticks_per_beat out of range: {tpb}")
    track = mido.MidiTrack()
    for n, line in enumerate(lines[1:], 2):
        if not strict:
            line = line.strip()
            if not line:
                continue
        if line.startswith("MetaMessage("):
            track.append(_parse_meta(line, strict))
        elif line.startswith("ticks_per_beat"):
            raise ValueError(f"line {n}: second ticks_per_beat line")
        else:
            track.append(_parse_plain(line, strict))
    return mido.MidiFile(type=1, ticks_per_beat=tpb, tracks=[track])


def midi_to_bytes(mid: mido.MidiFile) -> bytes:
    """Standard MIDI file bytes of ``mid`` (e.g. for ``symusic.Score.from_midi``)."""
    buf = io.BytesIO()
    mid.save(file=buf)
    return buf.getvalue()
