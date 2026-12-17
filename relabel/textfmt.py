"""L1 text format: render a quantized single-track window as exact text, and parse it back.

This module is the single source of truth for the L1 format (PLAN.md section 1,
"乐理约定" and "L1 文本格式"). It is pure stdlib so the benchmark verifiers can reuse it.

Note representation
-------------------
A note is ``Note(pitch, start, dur)`` (plain ``(pitch, start, dur)`` tuples work too; inputs
may carry extra trailing fields such as velocity, which are ignored -- L1 text has no velocity):

* ``pitch`` -- MIDI pitch 0..127 (60 = C4).
* ``start`` -- onset in ticks, **relative to the window start** (tick 0 = bar 1, beat 1).
* ``dur``   -- duration in ticks.

Ticks are at the resolution ``tpq`` (ticks per quarter note = per beat; all windows are 4/4).
From a symusic track (tick mode) whose window starts at tick ``ws``::

    notes = [(n.pitch, n.time - ws, n.duration) for n in track.notes]

Notes outside the window can be passed as well; ``quantize`` drops them.

Grid
----
Internally everything is on a 1/16-note grid ("steps"): 4 steps per beat, 16 per bar.
``quantize`` defines exactly what the text says; ``text_to_notes(notes_to_text(x, meta, t),
tpq) == quantize(x, tpq, n_bars)`` holds for every input.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Iterable, Mapping, NamedTuple

__all__ = [
    "Note",
    "NOTE_NAMES",
    "INSTRUMENT_FAMILIES",
    "DRUMS",
    "TEMPLATES",
    "N_TEMPLATES",
    "STEPS_PER_BEAT",
    "BEATS_PER_BAR",
    "STEPS_PER_BAR",
    "pitch_to_name",
    "name_to_pitch",
    "instrument_name",
    "quantize",
    "notes_to_text",
    "text_to_notes",
    "parse_body",
    "render_body",
]

STEPS_PER_BEAT = 4  # 1/16-note grid, 0.25 beat
BEATS_PER_BAR = 4  # v0: 4/4 only
STEPS_PER_BAR = STEPS_PER_BEAT * BEATS_PER_BAR

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_NAME_TO_PC = {n: i for i, n in enumerate(NOTE_NAMES)}

# GM program // 8 -> family name (lowercase English, PLAN.md section 1).
INSTRUMENT_FAMILIES = (
    "piano",
    "chromatic percussion",
    "organ",
    "guitar",
    "bass",
    "strings",
    "ensemble",
    "brass",
    "reed",
    "pipe",
    "synth lead",
    "synth pad",
    "synth effects",
    "ethnic",
    "percussive",
    "sound effects",
)
DRUMS = "drums"

# Outer templates. Only the prefix varies; the body ({body}) is always the last thing.
# Fields: inst, bpm, n (number of bars), bars ("bar"/"bars"), body.
TEMPLATES = (
    "Play these notes on {inst}, 4/4 at {bpm} BPM, {n} {bars}. {body}",
    "A {n}-bar {inst} part in 4/4, tempo {bpm}. Notes: {body}",
    "Instrument: {inst}. Time signature: 4/4. Tempo: {bpm} BPM. Length: {n} {bars}. {body}",
    "Write {n} {bars} for {inst} in 4/4 at {bpm} BPM using exactly these notes: {body}",
    "{bpm} BPM, 4/4, {inst}, {n} {bars}. {body}",
)
N_TEMPLATES = len(TEMPLATES)


class Note(NamedTuple):
    pitch: int
    start: int
    dur: int


# --------------------------------------------------------------------------- pitch / instrument


def pitch_to_name(pitch: int) -> str:
    """60 -> 'C4', 61 -> 'C#4', 0 -> 'C-1', 127 -> 'G9'. Sharps only."""
    pitch = int(pitch)
    if not 0 <= pitch <= 127:
        raise ValueError(f"pitch out of range 0..127: {pitch}")
    return f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


_PITCH_RE = re.compile(r"(C#?|D#?|E|F#?|G#?|A#?|B)(-?\d+)")


def name_to_pitch(name: str) -> int:
    """'C4' -> 60, 'C#-1' -> 1, 'G9' -> 127. Flats are rejected."""
    m = _PITCH_RE.fullmatch(name)
    if m is None:
        raise ValueError(f"bad note name: {name!r}")
    pitch = _NAME_TO_PC[m.group(1)] + 12 * (int(m.group(2)) + 1)
    if not 0 <= pitch <= 127:
        raise ValueError(f"note name out of MIDI range: {name!r}")
    return pitch


def instrument_name(program: int, is_drum: bool = False) -> str:
    """GM program (0..127) -> family name; any drum track -> 'drums'."""
    if is_drum:
        return DRUMS
    program = int(program)
    if not 0 <= program <= 127:
        raise ValueError(f"program out of range 0..127: {program}")
    return INSTRUMENT_FAMILIES[program // 8]


# --------------------------------------------------------------------------- quantization


def _tick_to_step(tick: int, tpq: int) -> int:
    """Nearest 1/16 step, ties rounded up (exact integer arithmetic, works for any tpq)."""
    # step = tick * STEPS_PER_BEAT / tpq ; round half up = floor(x + 1/2)
    return (2 * STEPS_PER_BEAT * tick + tpq) // (2 * tpq)


def _quantize_steps(notes: Iterable, tpq: int, n_bars: int) -> list[Note]:
    """Quantize to the step grid; returns Note(pitch, start_step, dur_step) sorted."""
    if tpq <= 0:
        raise ValueError(f"tpq must be positive: {tpq}")
    if n_bars < 1:
        raise ValueError(f"n_bars must be >= 1: {n_bars}")
    window = n_bars * STEPS_PER_BAR

    # 1) snap onset and offset; min length 1 step; keep onsets inside the window; clip offsets.
    by_key: dict[tuple[int, int], int] = {}
    for n in notes:
        pitch, start, dur = int(n[0]), int(n[1]), int(n[2])  # extra fields (velocity) ignored
        if not 0 <= pitch <= 127:
            raise ValueError(f"pitch out of range 0..127: {pitch}")
        if dur < 0:
            raise ValueError(f"negative duration: {n}")
        s = _tick_to_step(start, tpq)
        if not 0 <= s < window:
            continue
        e = max(_tick_to_step(start + dur, tpq), s + 1)
        e = min(e, window)
        # 2) same pitch and same onset -> keep the longest
        key = (pitch, s)
        if by_key.get(key, 0) < e:
            by_key[key] = e

    # 3) same pitch overlapping -> cut the earlier note at the next onset (MIDI-safe pairing)
    out: list[Note] = []
    last: dict[int, int] = {}  # pitch -> index in out of the latest note with that pitch
    for (pitch, s), e in sorted(by_key.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        j = last.get(pitch)
        if j is not None and out[j].start + out[j].dur > s:
            prev = out[j]
            out[j] = Note(pitch, prev.start, s - prev.start)
        last[pitch] = len(out)
        out.append(Note(pitch, s, e - s))
    out.sort(key=lambda n: (n.start, n.pitch, n.dur))
    return out


def _check_out_tpq(tpq: int) -> None:
    if tpq <= 0 or tpq % STEPS_PER_BEAT:
        raise ValueError(
            f"output tpq must be a positive multiple of {STEPS_PER_BEAT} so the 1/16 grid "
            f"falls on whole ticks; got {tpq} (pass out_tpq=480, for example)"
        )


def quantize(notes: Iterable, tpq: int, n_bars: int, out_tpq: int | None = None) -> list[Note]:
    """Exactly the notes the L1 text describes, in ticks at ``out_tpq`` (default ``tpq``).

    Rules, in order:
      1. onset and offset (start + dur) are rounded to the nearest 1/16 note (ties up);
         duration is at least one 1/16 (0.25 beat);
      2. notes whose rounded onset is outside [0, n_bars bars) are dropped;
         offsets past the window end are cut to the window end;
      3. same pitch + same onset -> only the longest is kept;
      4. same pitch overlapping -> the earlier note ends at the later onset;
      5. sorted by (start, pitch, dur).
    """
    out_tpq = tpq if out_tpq is None else out_tpq
    _check_out_tpq(out_tpq)
    k = out_tpq // STEPS_PER_BEAT
    return [Note(p, s * k, d * k) for p, s, d in _quantize_steps(notes, tpq, n_bars)]


# --------------------------------------------------------------------------- rendering


def _fmt_quarters(steps: int) -> str:
    """Steps (1/4 beat) -> beats as a short decimal: 1 -> '0.25', 4 -> '1', 6 -> '1.5'."""
    q, r = divmod(steps, STEPS_PER_BEAT)
    return f"{q}{('', '.25', '.5', '.75')[r]}"


def _fmt_bpm(bpm: float) -> str:
    """120.0 -> '120', 116.99999 -> '117', 117.6 -> '117.6' (2 decimals max)."""
    s = f"{float(bpm):.2f}".rstrip("0").rstrip(".")
    return s


def render_body(step_notes: list[Note], n_bars: int) -> str:
    """Body text from already-quantized notes in steps (output of ``_quantize_steps``)."""
    bars: list[list[str]] = [[] for _ in range(n_bars)]
    for p, s, d in step_notes:
        b, pos = divmod(s, STEPS_PER_BAR)
        bars[b].append(f"{pitch_to_name(p)}@{_fmt_quarters(pos + STEPS_PER_BEAT)} ({_fmt_quarters(d)})")
    return " ".join(f"Bar {i + 1}: {', '.join(items) if items else 'rest'}." for i, items in enumerate(bars))


def notes_to_text(notes: Iterable, meta: Mapping, template_id: int) -> str:
    """Render one window as L1 text.

    ``meta`` keys: ``program`` (GM 0..127), ``bpm``, ``n_bars``, ``tpq``, optional ``is_drum``.
    ``notes`` are (pitch, start, dur) in ticks relative to the window start; they are
    quantized here (``quantize`` rules), so raw notes are fine.
    """
    if not 0 <= template_id < N_TEMPLATES:
        raise ValueError(f"template_id must be in 0..{N_TEMPLATES - 1}: {template_id}")
    n_bars = int(meta["n_bars"])
    body = render_body(_quantize_steps(notes, int(meta["tpq"]), n_bars), n_bars)
    return TEMPLATES[template_id].format(
        inst=instrument_name(meta["program"], bool(meta.get("is_drum", False))),
        bpm=_fmt_bpm(meta["bpm"]),
        n=n_bars,
        bars="bar" if n_bars == 1 else "bars",
        body=body,
    )


# --------------------------------------------------------------------------- parsing

_BODY_START_RE = re.compile(r"(?<![A-Za-z])Bar\s+1\s*:")
_BAR_SPLIT_RE = re.compile(r"(?<![A-Za-z])Bar\s+(\d+)\s*:")
_NUM = r"\d+(?:\.\d+)?"
_NOTE_RE = re.compile(rf"([A-G]#?-?\d+)\s*@\s*({_NUM})\s*\(\s*({_NUM})\s*\)")


def _to_steps(num: str, what: str, item: str) -> int:
    x = Fraction(num) * STEPS_PER_BEAT
    if x.denominator != 1:
        raise ValueError(f"{what} not on the 1/16 grid in {item!r}")
    return int(x)


def parse_body(text: str, tpq: int = STEPS_PER_BEAT) -> tuple[int, list[Note]]:
    """Parse the ``Bar 1: ... Bar n: ...`` body (anything before ``Bar 1:`` is ignored).

    Returns ``(n_bars, notes)`` with notes in ticks at ``tpq`` (default 4: 1 tick = 1/16),
    sorted by (start, pitch, dur). Raises ValueError on anything malformed.
    """
    _check_out_tpq(tpq)
    m = _BODY_START_RE.search(text)
    if m is None:
        raise ValueError("no 'Bar 1:' found")
    parts = _BAR_SPLIT_RE.split(text[m.start():])
    # parts = ['', '1', ' content. ', '2', ' content.', ...]
    if parts[0].strip():
        raise ValueError(f"unexpected text before 'Bar 1:': {parts[0]!r}")
    bar_nums = [int(x) for x in parts[1::2]]
    contents = [c.strip() for c in parts[2::2]]
    n_bars = len(bar_nums)
    if bar_nums != list(range(1, n_bars + 1)):
        raise ValueError(f"bars must be numbered 1..n in order, got {bar_nums}")
    window = n_bars * STEPS_PER_BAR

    k = tpq // STEPS_PER_BEAT
    notes: list[Note] = []
    for b, content in enumerate(contents):
        if not content.endswith("."):
            raise ValueError(f"bar {b + 1} does not end with '.': {content!r}")
        content = content[:-1].strip()
        if content == "rest":
            continue
        for item in content.split(","):
            item = item.strip()
            nm = _NOTE_RE.fullmatch(item)
            if nm is None:
                raise ValueError(f"bad note in bar {b + 1}: {item!r}")
            pitch = name_to_pitch(nm.group(1))
            pos = _to_steps(nm.group(2), "position", item) - STEPS_PER_BEAT
            dur = _to_steps(nm.group(3), "duration", item)
            if not 0 <= pos < STEPS_PER_BAR:
                raise ValueError(f"position must be in [1, {BEATS_PER_BAR + 1}) in {item!r}")
            if dur < 1:
                raise ValueError(f"duration must be >= 0.25 in {item!r}")
            start = b * STEPS_PER_BAR + pos
            if start + dur > window:
                raise ValueError(f"note runs past the end of the {n_bars}-bar window: {item!r}")
            notes.append(Note(pitch, start * k, dur * k))
    notes.sort(key=lambda n: (n.start, n.pitch, n.dur))
    return n_bars, notes


def text_to_notes(text: str, tpq: int = STEPS_PER_BEAT) -> list[Note]:
    """Notes described by an L1 text (any template), in ticks at ``tpq``; see ``parse_body``."""
    return parse_body(text, tpq)[1]
