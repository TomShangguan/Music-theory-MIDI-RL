"""Multi-track text format: several non-drum parts of one window as exact bar-major text.

PLAN.md T11 (design defaults in "多轨版：T11 → T12"). Built on ``relabel.textfmt``: the note
grammar (``C4@1 (1)``), pitch names, grid and quantization are exactly L1's; only the layout
and the instrument names are new. Pure stdlib, like textfmt.

Parts
-----
``parts`` is either a mapping ``{program: [Note, ...]}`` or an iterable of ``(program, notes)``
pairs (one pair per source track). Notes are textfmt notes: ``(pitch, start, dur)`` in ticks
relative to the window start (extra fields such as velocity are ignored). Parts with the same
program are **merged into one part** before quantization (MIDI-LLM's anticipation tokens only
record the program, so two same-program tracks cannot be told apart). Drum tracks must be left
out by the caller (multi-track v0 has no drums). Parts that end up with no note inside the
window are dropped -- in ``quantize_parts`` and in the text alike.

Body (the only thing the parser reads)::

    Bar 1: acoustic grand piano: C4@1 (1), E4@2 (1); electric bass (finger): C2@1 (2). Bar 2: rest.

* bars ``Bar 1`` .. ``Bar n``; in each bar, the parts with at least one onset in that bar, in
  ascending program order, as ``<gm name>: <notes>``, separated by ``; ``; the bar ends with ``.``;
* ``<notes>`` is exactly an L1 bar (``textfmt``): ``pitch@beat (dur)`` sorted by (beat, pitch),
  joined by ``, ``; a note is written in the bar of its onset and may last past the bar line;
* a part with no new onset in a bar is left out of that bar; a bar where no part has a new onset
  is ``rest`` (even if notes from earlier bars are still sounding).

Guarantee: ``text_to_parts(parts_to_text(x, meta, t), out_tpq) ==
quantize_parts(x, meta["tpq"], meta["n_bars"], out_tpq)`` for every input with at least one note
in the window.
"""

from __future__ import annotations

from typing import Iterable, Mapping

from relabel import textfmt
from relabel.textfmt import (
    STEPS_PER_BAR,
    STEPS_PER_BEAT,
    Note,
    _BAR_SPLIT_RE,
    _BODY_START_RE,
    _check_out_tpq,
    _fmt_bpm,
    _fmt_quarters,
    pitch_to_name,
)

__all__ = [
    "Note",
    "GM_NAMES",
    "TEMPLATES",
    "N_TEMPLATES",
    "gm_name",
    "gm_program",
    "merge_parts",
    "quantize_parts",
    "render_parts_body",
    "parts_to_text",
    "parse_parts_body",
    "text_to_parts",
]

# General MIDI Level 1 sound set (MMA), program 0..127, spelled as in the spec, lowercased.
# (pretty_midi differs in 8 places: clavinet, synth strings 1/2, synth choir, synth brass 1/2,
# "lead 4 chiff" without parentheses, bagpipe.)
GM_NAMES = (
    # 0-7 piano
    "acoustic grand piano", "bright acoustic piano", "electric grand piano", "honky-tonk piano",
    "electric piano 1", "electric piano 2", "harpsichord", "clavi",
    # 8-15 chromatic percussion
    "celesta", "glockenspiel", "music box", "vibraphone",
    "marimba", "xylophone", "tubular bells", "dulcimer",
    # 16-23 organ
    "drawbar organ", "percussive organ", "rock organ", "church organ",
    "reed organ", "accordion", "harmonica", "tango accordion",
    # 24-31 guitar
    "acoustic guitar (nylon)", "acoustic guitar (steel)", "electric guitar (jazz)",
    "electric guitar (clean)", "electric guitar (muted)", "overdriven guitar",
    "distortion guitar", "guitar harmonics",
    # 32-39 bass
    "acoustic bass", "electric bass (finger)", "electric bass (pick)", "fretless bass",
    "slap bass 1", "slap bass 2", "synth bass 1", "synth bass 2",
    # 40-47 strings
    "violin", "viola", "cello", "contrabass",
    "tremolo strings", "pizzicato strings", "orchestral harp", "timpani",
    # 48-55 ensemble
    "string ensemble 1", "string ensemble 2", "synthstrings 1", "synthstrings 2",
    "choir aahs", "voice oohs", "synth voice", "orchestra hit",
    # 56-63 brass
    "trumpet", "trombone", "tuba", "muted trumpet",
    "french horn", "brass section", "synthbrass 1", "synthbrass 2",
    # 64-71 reed
    "soprano sax", "alto sax", "tenor sax", "baritone sax",
    "oboe", "english horn", "bassoon", "clarinet",
    # 72-79 pipe
    "piccolo", "flute", "recorder", "pan flute",
    "blown bottle", "shakuhachi", "whistle", "ocarina",
    # 80-87 synth lead
    "lead 1 (square)", "lead 2 (sawtooth)", "lead 3 (calliope)", "lead 4 (chiff)",
    "lead 5 (charang)", "lead 6 (voice)", "lead 7 (fifths)", "lead 8 (bass + lead)",
    # 88-95 synth pad
    "pad 1 (new age)", "pad 2 (warm)", "pad 3 (polysynth)", "pad 4 (choir)",
    "pad 5 (bowed)", "pad 6 (metallic)", "pad 7 (halo)", "pad 8 (sweep)",
    # 96-103 synth effects
    "fx 1 (rain)", "fx 2 (soundtrack)", "fx 3 (crystal)", "fx 4 (atmosphere)",
    "fx 5 (brightness)", "fx 6 (goblins)", "fx 7 (echoes)", "fx 8 (sci-fi)",
    # 104-111 ethnic
    "sitar", "banjo", "shamisen", "koto",
    "kalimba", "bag pipe", "fiddle", "shanai",
    # 112-119 percussive
    "tinkle bell", "agogo", "steel drums", "woodblock",
    "taiko drum", "melodic tom", "synth drum", "reverse cymbal",
    # 120-127 sound effects
    "guitar fret noise", "breath noise", "seashore", "bird tweet",
    "telephone ring", "helicopter", "applause", "gunshot",
)
_NAME_TO_PROGRAM = {name: p for p, name in enumerate(GM_NAMES)}
assert len(GM_NAMES) == 128 == len(_NAME_TO_PROGRAM)

# Outer templates. Only the prefix varies; the body ({body}) is always the last thing.
# Fields: n (bars), bars ("bar"/"bars"), bpm, k (number of parts), parts_word ("part"/"parts"),
# inst_and ("a, b and c"), inst_list ("a, b, c"), body. Parts are listed in program order.
TEMPLATES = (
    "Write {n} {bars} in 4/4 at {bpm} BPM for {inst_and}: {body}",
    "A {n}-bar piece in 4/4, tempo {bpm}, with {k} {parts_word}: {inst_list}. Notes: {body}",
    "Instruments: {inst_list}. Time signature: 4/4. Tempo: {bpm} BPM. Length: {n} {bars}. {body}",
    "Play this {n}-bar arrangement for {inst_and} in 4/4 at {bpm} BPM, using exactly these notes: {body}",
    "{bpm} BPM, 4/4, {n} {bars}. Parts: {inst_list}. {body}",
)
N_TEMPLATES = len(TEMPLATES)


# --------------------------------------------------------------------------- instrument names


def _check_program(program) -> int:
    try:
        p = int(program)
    except (TypeError, ValueError):
        p = None
    if p is None or p != program or not 0 <= p <= 127:
        raise ValueError(f"program must be an integer 0..127: {program!r}")
    return p


def gm_name(program: int) -> str:
    """GM program 0..127 -> lowercase GM name, e.g. 33 -> 'electric bass (finger)'."""
    return GM_NAMES[_check_program(program)]


def gm_program(name: str) -> int:
    """Exact lowercase GM name -> program; 'electric bass (finger)' -> 33. Unknown -> ValueError."""
    try:
        return _NAME_TO_PROGRAM[name]
    except (KeyError, TypeError):
        raise ValueError(f"not a GM instrument name: {name!r}") from None


# --------------------------------------------------------------------------- quantization


def merge_parts(parts) -> dict[int, list]:
    """``{program: notes}`` or ``[(program, notes), ...]`` -> ``{program: all notes}``, programs sorted."""
    items = parts.items() if isinstance(parts, Mapping) else parts
    merged: dict[int, list] = {}
    for program, notes in items:
        merged.setdefault(_check_program(program), []).extend(notes)
    return {p: merged[p] for p in sorted(merged)}


def quantize_parts(parts, tpq: int, n_bars: int, out_tpq: int | None = None) -> dict[int, list[Note]]:
    """Exactly the parts the text describes: ``{program: [Note, ...]}`` in ticks at ``out_tpq``.

    Same-program parts are merged first, then each part goes through ``textfmt.quantize``
    (so its rules -- 1/16 grid, window bounds, same-pitch dedup and overlap cut -- apply to the
    merged notes). Parts left with no notes are dropped. Programs ascending.
    """
    out = {}
    for program, notes in merge_parts(parts).items():
        q = textfmt.quantize(notes, tpq, n_bars, out_tpq)
        if q:
            out[program] = q
    return out


# --------------------------------------------------------------------------- rendering


def _fmt_note(pitch: int, pos: int, dur: int) -> str:
    """Same item text as ``textfmt.render_body``; ``pos``/``dur`` in steps, pos within the bar."""
    return f"{pitch_to_name(pitch)}@{_fmt_quarters(pos + STEPS_PER_BEAT)} ({_fmt_quarters(dur)})"


def render_parts_body(step_parts: Mapping[int, list], n_bars: int) -> str:
    """Body text from already-quantized parts in steps (``quantize_parts(..., out_tpq=4)``)."""
    bars: list[list[str]] = [[] for _ in range(n_bars)]  # per bar: "name: notes" segments
    for program in sorted(step_parts):
        name = gm_name(program)
        items: list[list[str]] = [[] for _ in range(n_bars)]
        for p, s, d in sorted(step_parts[program], key=lambda n: (n[1], n[0], n[2])):
            b, pos = divmod(s, STEPS_PER_BAR)
            items[b].append(_fmt_note(p, pos, d))
        for b, notes in enumerate(items):
            if notes:
                bars[b].append(f"{name}: {', '.join(notes)}")
    return " ".join(f"Bar {i + 1}: {'; '.join(segs) if segs else 'rest'}." for i, segs in enumerate(bars))


def _join_and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def parts_to_text(parts, meta: Mapping, template_id: int) -> str:
    """Render one multi-track window. ``meta`` keys: ``bpm``, ``n_bars``, ``tpq``.

    ``parts`` are raw (``{program: notes}`` or ``[(program, notes), ...]``); they are merged and
    quantized here (``quantize_parts`` rules). Raises ValueError if no part has a note left in the
    window (the header would list no instrument).
    """
    if not 0 <= template_id < N_TEMPLATES:
        raise ValueError(f"template_id must be in 0..{N_TEMPLATES - 1}: {template_id}")
    n_bars = int(meta["n_bars"])
    q = quantize_parts(parts, int(meta["tpq"]), n_bars, out_tpq=STEPS_PER_BEAT)
    if not q:
        raise ValueError("no notes inside the window: nothing to render")
    names = [gm_name(p) for p in q]
    return TEMPLATES[template_id].format(
        n=n_bars,
        bars="bar" if n_bars == 1 else "bars",
        bpm=_fmt_bpm(meta["bpm"]),
        k=len(names),
        parts_word="part" if len(names) == 1 else "parts",
        inst_and=_join_and(names),
        inst_list=", ".join(names),
        body=render_parts_body(q, n_bars),
    )


# --------------------------------------------------------------------------- parsing


def parse_parts_body(text: str, tpq: int = STEPS_PER_BEAT) -> tuple[int, dict[int, list[Note]]]:
    """Parse the ``Bar 1: ... Bar n: ...`` body (anything before ``Bar 1:`` is ignored).

    Returns ``(n_bars, {program: [Note, ...]})``, programs ascending, notes in ticks at ``tpq``
    sorted by (start, pitch, dur). Each part's notes are checked by ``textfmt.parse_body`` (same
    grammar and limits as L1). Whitespace may vary; instrument names must be exact GM names
    (runs of spaces inside a name are collapsed). Part order inside a bar is not checked, but a
    part may appear only once per bar and never with an empty note list. ValueError otherwise.
    """
    _check_out_tpq(tpq)
    m = _BODY_START_RE.search(text)
    if m is None:
        raise ValueError("no 'Bar 1:' found")
    pieces = _BAR_SPLIT_RE.split(text[m.start():])
    if pieces[0].strip():
        raise ValueError(f"unexpected text before 'Bar 1:': {pieces[0]!r}")
    bar_nums = [int(x) for x in pieces[1::2]]
    contents = [c.strip() for c in pieces[2::2]]
    n_bars = len(bar_nums)
    if bar_nums != list(range(1, n_bars + 1)):
        raise ValueError(f"bars must be numbered 1..n in order, got {bar_nums}")

    # program -> per-bar note list text (None = no onset in that bar)
    per_part: dict[int, list[str | None]] = {}
    for b, content in enumerate(contents):
        if not content.endswith("."):
            raise ValueError(f"bar {b + 1} does not end with '.': {content!r}")
        content = content[:-1].strip()
        if content == "rest":
            continue
        for seg in content.split(";"):
            name, sep, items = seg.partition(":")
            name, items = " ".join(name.split()), items.strip()
            if not sep:
                raise ValueError(f"bar {b + 1}: expected '<instrument>: <notes>', got {seg.strip()!r}")
            program = gm_program(name)
            if not items or items == "rest":
                raise ValueError(f"bar {b + 1}: part {name!r} has no notes (leave the part out instead)")
            slots = per_part.setdefault(program, [None] * n_bars)
            if slots[b] is not None:
                raise ValueError(f"bar {b + 1}: part {name!r} appears twice")
            slots[b] = items

    parts: dict[int, list[Note]] = {}
    for program in sorted(per_part):
        l1_body = " ".join(f"Bar {i + 1}: {items or 'rest'}." for i, items in enumerate(per_part[program]))
        try:
            _, notes = textfmt.parse_body(l1_body, tpq)
        except ValueError as e:
            raise ValueError(f"part {gm_name(program)!r}: {e}") from None
        parts[program] = notes
    return n_bars, parts


def text_to_parts(text: str, tpq: int = STEPS_PER_BEAT) -> dict[int, list[Note]]:
    """Parts described by a multi-track text (any template), in ticks at ``tpq``; see ``parse_parts_body``."""
    return parse_parts_body(text, tpq)[1]
