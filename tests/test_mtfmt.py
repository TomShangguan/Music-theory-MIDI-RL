"""Tests for relabel/mtfmt.py (T11, multi-track text). Run: python -m pytest tests/ -q"""

import random
import re
from pathlib import Path

import pytest

from relabel import textfmt
from relabel.mtfmt import (
    GM_NAMES,
    N_TEMPLATES,
    TEMPLATES,
    Note,
    gm_name,
    gm_program,
    merge_parts,
    parse_parts_body,
    parts_to_text,
    quantize_parts,
    render_parts_body,
    text_to_parts,
)

PIANO, BASS = 0, 33  # acoustic grand piano, electric bass (finger)
SPEC_BODY = ("Bar 1: acoustic grand piano: C4@1 (1), E4@2 (1); electric bass (finger): C2@1 (2). "
             "Bar 2: rest.")


def meta(n_bars=2, tpq=480, bpm=120):
    return {"bpm": bpm, "n_bars": n_bars, "tpq": tpq}


def body_of(text):
    return text[text.index("Bar 1:"):]


def header_of(text):
    return text[:text.index("Bar 1:")]


def spec_parts(tpq=480):
    return {PIANO: [(60, 0, tpq), (64, tpq, tpq)], BASS: [(36, 0, 2 * tpq)]}


# ----------------------------------------------------------------------------- GM names

# Lowercased pretty_midi names that differ from the MMA GM1 spelling used by mtfmt.
PRETTY_MIDI_DIFF = {7: "clavinet", 50: "synth strings 1", 51: "synth strings 2", 54: "synth choir",
                    62: "synth brass 1", 63: "synth brass 2", 83: "lead 4 chiff", 109: "bagpipe"}


def test_gm_names_table():
    assert len(GM_NAMES) == 128 and len(set(GM_NAMES)) == 128
    for program, name in enumerate(GM_NAMES):
        assert gm_name(program) == name
        assert gm_program(name) == program
        assert name == name.lower() == " ".join(name.split()) and name
        assert not set(name) & set(":;,.@")  # would break the body grammar
        assert name != "rest" and "Bar" not in name


@pytest.mark.parametrize(
    "program,name",
    [(0, "acoustic grand piano"), (7, "clavi"), (24, "acoustic guitar (nylon)"),
     (25, "acoustic guitar (steel)"), (33, "electric bass (finger)"), (34, "electric bass (pick)"),
     (40, "violin"), (48, "string ensemble 1"), (56, "trumpet"), (73, "flute"),
     (87, "lead 8 (bass + lead)"), (88, "pad 1 (new age)"), (103, "fx 8 (sci-fi)"),
     (118, "synth drum"), (127, "gunshot")],
)
def test_gm_name_examples(program, name):
    assert gm_name(program) == name and gm_program(name) == program


def test_gm_names_match_pretty_midi_except_known_spellings():
    pretty_midi = pytest.importorskip("pretty_midi")
    for program in range(128):
        theirs = pretty_midi.program_to_instrument_name(program).lower()
        assert PRETTY_MIDI_DIFF.get(program, gm_name(program)) == theirs, program


@pytest.mark.parametrize("bad", [-1, 128, 1.5, "0", "piano", None])
def test_gm_name_bad_program(bad):
    with pytest.raises(ValueError):
        gm_name(bad)


@pytest.mark.parametrize("bad", ["Acoustic Grand Piano", "piano", "drums", "bass", "electric bass",
                                 "electric bass(finger)", " violin", "", None])
def test_gm_program_unknown(bad):
    with pytest.raises(ValueError):
        gm_program(bad)


# ----------------------------------------------------------------------------- spec example / templates


def test_spec_example():
    text = parts_to_text(spec_parts(), meta(), 0)
    assert text == ("Write 2 bars in 4/4 at 120 BPM for acoustic grand piano and electric bass (finger): "
                    + SPEC_BODY)
    assert text_to_parts(text, 480) == quantize_parts(spec_parts(), 480, 2) == {
        PIANO: [Note(60, 0, 480), Note(64, 480, 480)], BASS: [Note(36, 0, 960)]}
    assert text_to_parts(SPEC_BODY) == {PIANO: [(60, 0, 4), (64, 4, 4)], BASS: [(36, 0, 8)]}


def test_all_templates_share_body_and_parse():
    assert 3 <= N_TEMPLATES <= 5
    texts = [parts_to_text(spec_parts(), meta(), t) for t in range(N_TEMPLATES)]
    assert len(set(texts)) == N_TEMPLATES
    for text in texts:
        assert body_of(text) == SPEC_BODY
        assert text_to_parts(text, 480) == quantize_parts(spec_parts(), 480, 2)
        assert "acoustic grand piano" in header_of(text) and "electric bass (finger)" in header_of(text)


def test_headers_one_and_three_parts():
    one = {40: [(67, 0, 480)]}
    assert [header_of(parts_to_text(one, meta(n_bars=1), t)) for t in range(N_TEMPLATES)] == [
        "Write 1 bar in 4/4 at 120 BPM for violin: ",
        "A 1-bar piece in 4/4, tempo 120, with 1 part: violin. Notes: ",
        "Instruments: violin. Time signature: 4/4. Tempo: 120 BPM. Length: 1 bar. ",
        "Play this 1-bar arrangement for violin in 4/4 at 120 BPM, using exactly these notes: ",
        "120 BPM, 4/4, 1 bar. Parts: violin. ",
    ]
    three = {73: [(72, 0, 480)], 40: [(67, 0, 480)], 42: [(48, 0, 480)]}  # listed in program order
    m = meta(n_bars=3, bpm=96.5)
    assert header_of(parts_to_text(three, m, 0)) == "Write 3 bars in 4/4 at 96.5 BPM for violin, cello and flute: "
    assert header_of(parts_to_text(three, m, 1)) == (
        "A 3-bar piece in 4/4, tempo 96.5, with 3 parts: violin, cello, flute. Notes: ")
    assert header_of(parts_to_text(three, m, 4)) == "96.5 BPM, 4/4, 3 bars. Parts: violin, cello, flute. "


@pytest.mark.parametrize("tid", [-1, N_TEMPLATES])
def test_bad_template_id(tid):
    with pytest.raises(ValueError):
        parts_to_text(spec_parts(), meta(), tid)


# ----------------------------------------------------------------------------- edge cases from the card


def test_two_parts_same_onset_listed_in_program_order():
    # given bass first, with chords; both parts start on beat 1 and on beat 3 of bar 1
    parts = [(BASS, [(43, 960, 960), (36, 0, 960)]), (PIANO, [(67, 0, 960), (60, 0, 960), (64, 960, 480)])]
    text = parts_to_text(parts, meta(n_bars=1), 4)
    assert body_of(text) == ("Bar 1: acoustic grand piano: C4@1 (2), G4@1 (2), E4@3 (1); "
                             "electric bass (finger): C2@1 (2), G2@3 (2).")
    assert text_to_parts(text, 480) == {PIANO: [(60, 0, 960), (67, 0, 960), (64, 960, 480)],
                                        BASS: [(36, 0, 960), (43, 960, 960)]}


def test_part_with_a_single_note_in_the_window():
    parts = {PIANO: [(60, i * 480, 480) for i in range(16)], 73: [(84, 4 * 1920 // 2 + 480, 240)]}
    text = parts_to_text(parts, meta(n_bars=4), 0)
    bars = body_of(text).split(" Bar ")
    assert len(bars) == 4
    assert [("flute:" in b) for b in bars] == [False, False, True, False]
    assert "Bar 3: acoustic grand piano: C4@1 (1), C4@2 (1), C4@3 (1), C4@4 (1); flute: C6@2 (0.5)." in text
    assert text_to_parts(text, 480)[73] == [Note(84, 4320, 240)]


def test_whole_bar_rest_even_while_a_note_sounds():
    parts = {PIANO: [(60, 0, 1920 * 2)], 48: [(55, 0, 1920 * 3)], BASS: [(31, 1920 * 3, 480)]}
    text = parts_to_text(parts, meta(n_bars=4, bpm=72), 3)
    assert body_of(text) == ("Bar 1: acoustic grand piano: C4@1 (8); string ensemble 1: G3@1 (12). "
                             "Bar 2: rest. Bar 3: rest. Bar 4: electric bass (finger): G1@1 (1).")
    assert text_to_parts(text, 480) == quantize_parts(parts, 480, 4)


def test_all_bars_rest_is_an_error_and_empty_parts_are_dropped():
    with pytest.raises(ValueError):
        parts_to_text({PIANO: [], BASS: [(36, 99999, 10)]}, meta(), 0)
    with pytest.raises(ValueError):
        parts_to_text({}, meta(), 0)
    parts = {PIANO: [], BASS: [(36, -9999, 10)], 40: [(67, 0, 480)]}
    assert quantize_parts(parts, 480, 2) == {40: [Note(67, 0, 480)]}
    text = parts_to_text(parts, meta(), 2)
    assert header_of(text) == "Instruments: violin. Time signature: 4/4. Tempo: 120 BPM. Length: 2 bars. "
    assert body_of(text) == "Bar 1: violin: G4@1 (1). Bar 2: rest."


def test_names_with_parentheses_and_every_gm_name_in_one_body():
    parts = {p: [(24 + p % 80, (p % 64) * 120, 120)] for p in range(128)}  # 4 bars, every program
    text = parts_to_text(parts, meta(n_bars=4), 1)
    assert text_to_parts(text, 480) == quantize_parts(parts, 480, 4)
    assert len(text_to_parts(text)) == 128
    for name in ["electric bass (finger)", "lead 8 (bass + lead)", "fx 8 (sci-fi)", "pad 1 (new age)"]:
        assert f"{name}: " in body_of(text)


def test_same_program_two_tracks_are_merged():
    # two guitar tracks (program 25): same pitch+onset -> longest kept; same pitch overlap -> cut
    a = [(52, 0, 480), (59, 0, 1920), (64, 960, 480)]
    b = [(52, 0, 960), (59, 480, 480), (71, 1920, 480)]
    parts = [(25, a), (BASS, [(40, 0, 1920)]), (25, b)]
    q = quantize_parts(parts, 480, 2)
    assert list(q) == [25, BASS]
    assert q[25] == textfmt.quantize(a + b, 480, 2) == [
        Note(52, 0, 960), Note(59, 0, 480), Note(59, 480, 480), Note(64, 960, 480), Note(71, 1920, 480)]
    assert merge_parts(parts) == {25: a + b, BASS: [(40, 0, 1920)]}
    assert quantize_parts({25: a + b, BASS: [(40, 0, 1920)]}, 480, 2) == q  # dict form, same result
    text = parts_to_text(parts, meta(), 0)
    assert header_of(text) == "Write 2 bars in 4/4 at 120 BPM for acoustic guitar (steel) and electric bass (finger): "
    assert body_of(text).count("acoustic guitar (steel):") == 2  # once per bar, never twice in a bar
    assert text_to_parts(text, 480) == q


def test_input_order_does_not_matter():
    rng = random.Random(7)
    parts = [(p, [(rng.randint(30, 90), rng.randint(0, 3840), rng.randint(0, 2000)) for _ in range(20)])
             for p in (0, 33, 25, 25, 48, 73)]
    ref = [parts_to_text(parts, meta(), t) for t in range(N_TEMPLATES)]
    for _ in range(5):
        shuffled = [(p, rng.sample(ns, len(ns))) for p, ns in rng.sample(parts, len(parts))]
        assert [parts_to_text(shuffled, meta(), t) for t in range(N_TEMPLATES)] == ref


def test_notes_with_extra_fields_and_float_programs():
    parts = [(33.0, [Note(36, 0, 480), (40, 480, 480, 100)])]
    assert quantize_parts(parts, 480, 1) == {33: [Note(36, 0, 480), Note(40, 480, 480)]}
    for bad in ([(128, [(60, 0, 1)])], [(-1, [(60, 0, 1)])], [(1.5, [(60, 0, 1)])]):
        with pytest.raises(ValueError):
            quantize_parts(bad, 480, 1)


def test_single_part_body_is_the_l1_body_with_the_name():
    notes = [(60, 0, 480), (64, 480, 1440), (67, 4000, 99), (72, 5760, 960)]
    l1 = textfmt.render_body(textfmt.quantize(notes, 480, 4, out_tpq=4), 4)
    mt = render_parts_body(quantize_parts({40: notes}, 480, 4, out_tpq=4), 4)
    assert mt == re.sub(r"(Bar \d+: )(?!rest)", r"\1violin: ", l1)


def test_non_multiple_of_four_tpq_needs_out_tpq():
    parts = {PIANO: [(60, 0, 95), (64, 95, 95)]}
    text = parts_to_text(parts, meta(n_bars=1, tpq=95), 0)  # rendering itself works for any tpq
    assert text_to_parts(text, 480) == quantize_parts(parts, 95, 1, out_tpq=480)
    with pytest.raises(ValueError):
        quantize_parts(parts, 95, 1)
    with pytest.raises(ValueError):
        text_to_parts(text, 95)


# ----------------------------------------------------------------------------- parser


def test_parser_ignores_any_prefix_and_whitespace():
    want = text_to_parts(SPEC_BODY)
    variants = [
        "anything at all, even Bar 2: or acoustic grand piano: here " + SPEC_BODY,
        "Play these notes on piano, 4/4 at 120 BPM, 2 bars. " + SPEC_BODY,  # an L1-style prefix
        "Bar 1:\n  acoustic grand piano: C4@1 (1), E4@2 (1);\n  electric bass (finger): C2@1 (2).\nBar 2: rest.",
        "Bar 1 :acoustic  grand piano :C4@1(1),E4 @ 2 (1);electric bass (finger):C2@1 (2.0).Bar 2:rest.",
        # part order inside a bar is not checked
        "Bar 1: electric bass (finger): C2@1 (2); acoustic grand piano: E4@2 (1), C4@1 (1). Bar 2: rest.",
    ]
    for text in variants:
        assert text_to_parts(text) == want, text


@pytest.mark.parametrize(
    "bad",
    [
        "no body here",
        "Bar 2: violin: C4@1 (1).",  # does not start at bar 1
        "Bar 1: violin: C4@1 (1). Bar 3: rest.",  # numbering gap
        "Bar 1: violin: C4@1 (1)",  # missing final '.'
        "Bar 1: Violin: C4@1 (1).",  # names are exact lowercase
        "Bar 1: piano: C4@1 (1).",  # L1 family name, not a GM name
        "Bar 1: drums: C2@1 (1).",
        "Bar 1: C4@1 (1).",  # L1 body (no part name)
        "Bar 1: violin C4@1 (1).",  # missing ':'
        "Bar 1: violin: .",  # empty part
        "Bar 1: violin: rest.",  # part-level rest is not allowed
        "Bar 1: violin: C4@1 (1); .",  # trailing ';'
        "Bar 1: violin: C4@1 (1);; cello: C3@1 (1).",
        "Bar 1: rest; violin: C4@1 (1).",
        "Bar 1: violin: C4@1 (1); violin: D4@2 (1).",  # same part twice in a bar
        "Bar 1: violin: C4@1 (1), D4@2 (1); viola: C4@1 (1); violin: E4@3 (1).",
        "Bar 1: violin: C4@1 (1): D4@2 (1).",
        "Bar 1: violin: C4@1 (1) D4@2 (1).",  # missing ','
        "Bar 1: violin: C4@1 (1); cello: Db3@1 (1).",  # flats rejected (L1 rule)
        "Bar 1: violin: C4@5 (1).",  # position out of the bar
        "Bar 1: violin: C4@1.1 (1).",  # off the 1/16 grid
        "Bar 1: violin: C4@1 (0).",  # zero duration
        "Bar 1: violin: C4@4 (2).",  # runs past the 1-bar window
        "Bar 1: violin: C4@1 (1). Bar 2: cello: C3@4.75 (0.5).",
    ],
)
def test_parser_rejects(bad):
    with pytest.raises(ValueError):
        text_to_parts(bad)


@pytest.mark.parametrize("bad_tpq", [0, 3, 95])
def test_parser_rejects_bad_tpq(bad_tpq):
    with pytest.raises(ValueError):
        text_to_parts(SPEC_BODY, bad_tpq)


def test_parse_parts_body_returns_bar_count():
    assert parse_parts_body("x " + SPEC_BODY + " Bar 3: rest.", 480) == (
        3, {PIANO: [(60, 0, 480), (64, 480, 480)], BASS: [(36, 0, 960)]})


# ----------------------------------------------------------------------------- randomized property

TPQS = [1, 3, 4, 7, 8, 24, 95, 96, 100, 120, 192, 384, 480, 960]


def ref_quantize_parts(parts, tpq, n_bars, out_tpq):
    """Reference: group by program by hand, then textfmt.quantize (itself checked against an
    independent implementation in test_textfmt.py); drop empty parts."""
    pairs = list(parts.items()) if isinstance(parts, dict) else list(parts)
    out = {}
    for program in sorted({int(p) for p, _ in pairs}):
        notes = [n for p, ns in pairs if int(p) == program for n in ns]
        q = textfmt.quantize(notes, tpq, n_bars, out_tpq)
        if q:
            out[program] = q
    return out


def random_case(rng):
    tpq = rng.choice(TPQS)
    n_bars = rng.randint(1, 4)
    window = n_bars * 4 * tpq
    pool = rng.choice([[PIANO, BASS], [24, 25, 26, 27], [rng.randint(0, 127)], list(range(128))])
    starts = []  # shared across parts -> simultaneous onsets in different parts
    parts = []
    for _ in range(rng.choice([1, 1, 2, 3, 4, 6, 10])):
        notes = []
        for _ in range(rng.choice([0, 1, 2, 5, 12, 30])):
            if rng.random() < 0.3 and starts:
                start = rng.choice(starts)
            elif rng.random() < 0.4:  # on a grid point
                start = round(rng.randint(-2, n_bars * 16 + 2) * tpq / 4)
            else:  # anywhere, including before / after the window
                start = rng.randint(-tpq, window + tpq)
            starts.append(start)
            r = rng.random()
            if r < 0.1:
                dur = 0
            elif r < 0.5:
                dur = rng.randint(1, max(1, tpq // 2))
            else:
                dur = rng.randint(1, window + tpq)
            notes.append((rng.choice([0, 127, rng.randint(0, 127), rng.randint(36, 84)]), start, dur))
        parts.append((rng.choice(pool), notes))
    if rng.random() < 0.3:  # dict input (one entry per program)
        d = {}
        for p, ns in parts:
            d.setdefault(p, []).extend(ns)
        parts = d
    bpm = rng.choice([120, 90.0, rng.uniform(30, 240)])
    out_tpq = tpq if tpq % 4 == 0 else rng.choice([4, 96, 480])
    return parts, meta(n_bars=n_bars, tpq=tpq, bpm=bpm), out_tpq


_BAR_RE = re.compile(r"Bar (\d+): (.*?)\.(?= Bar \d+: |$)")


def split_body(body):
    """Independent split of a canonical body: [[(name, items), ...] or 'rest', ...]."""
    out = []
    for i, (num, content) in enumerate(_BAR_RE.findall(body)):
        assert int(num) == i + 1
        out.append("rest" if content == "rest" else [tuple(seg.split(": ", 1)) for seg in content.split("; ")])
    assert " ".join(f"Bar {i + 1}: " + (b if b == "rest" else "; ".join(f"{n}: {it}" for n, it in b)) + "."
                    for i, b in enumerate(out)) == body
    return out


def check_body_against_l1(body, step_parts, n_bars):
    """Bar-major layout: for every part, its segments are exactly its L1 bars (absent = L1 rest)."""
    bars = split_body(body)
    assert len(bars) == n_bars
    for b, bar in enumerate(bars):
        if bar == "rest":
            continue
        programs = [gm_program(name) for name, _ in bar]
        assert programs == sorted(set(programs)) and programs  # ascending, each once
    for program, notes in step_parts.items():
        l1 = [c for _, c in _BAR_RE.findall(textfmt.render_body(notes, n_bars))]
        for b, l1_content in enumerate(l1):
            segs = {} if bars[b] == "rest" else dict(bars[b])
            if l1_content == "rest":
                assert gm_name(program) not in segs
            else:
                assert segs[gm_name(program)] == l1_content
    for b, bar in enumerate(bars):  # no part without notes
        if bar != "rest":
            assert all(gm_program(name) in step_parts for name, _ in bar)


@pytest.mark.parametrize("seed", range(10))
def test_random_multipart_roundtrip(seed):
    rng = random.Random(1000 + seed)
    n_rendered = 0
    for _ in range(200):
        parts, m, out_tpq = random_case(rng)
        tpq, n_bars = m["tpq"], m["n_bars"]
        q = quantize_parts(parts, tpq, n_bars, out_tpq=out_tpq)
        assert q == ref_quantize_parts(parts, tpq, n_bars, out_tpq)
        assert list(q) == sorted(q) and all(q.values())
        assert quantize_parts(q, out_tpq, n_bars) == q  # idempotent
        if not q:
            with pytest.raises(ValueError):
                parts_to_text(parts, m, 0)
            continue
        n_rendered += 1
        bodies = set()
        for tid in range(N_TEMPLATES):
            text = parts_to_text(parts, m, tid)
            assert text_to_parts(text, out_tpq) == q  # the acceptance property
            n, steps = parse_parts_body(text)
            assert n == n_bars
            assert parts_to_text(steps, {**m, "tpq": 4}, tid) == text  # canonical
            header = header_of(text)
            pos = 0
            for program in q:  # every part named in the header, in program order
                pos = header.index(gm_name(program), pos) + len(gm_name(program))
            bodies.add(body_of(text))
        assert len(bodies) == 1
        check_body_against_l1(bodies.pop(), quantize_parts(parts, tpq, n_bars, out_tpq=4), n_bars)
    assert n_rendered > 100


# ----------------------------------------------------------------------------- docs


def _template_regex(template):
    pat = ""
    for piece in re.split(r"(\{\w+\})", template):
        if piece == "{body}":
            pat += r"(?P<body>Bar 1:.*)"
        elif piece == "{bpm}":
            pat += r"(?P<bpm>\d+(?:\.\d+)?)"
        elif piece.startswith("{"):
            pat += r".+?"
        else:
            pat += re.escape(piece)
    return re.compile(pat)


def test_docs_multitrack_examples_are_valid():
    """The multi-track examples in docs/text_format.md (one line per part there; joined with single
    spaces they must be exactly what parts_to_text writes), one per template at least."""
    path = Path(__file__).resolve().parents[1] / "docs" / "text_format.md"
    if not path.exists():
        pytest.skip("docs/text_format.md not present")
    doc = path.read_text(encoding="utf-8")
    section = doc[doc.index("## 8. 多轨"):]
    blocks = re.findall(r"```[a-z]*\n(.*?)```", section, flags=re.S)
    examples = [" ".join(ln.strip() for ln in b.splitlines() if ln.strip()) for b in blocks]
    examples = [e for e in examples if "Bar 1:" in e and "@" in e]
    used = set()
    regexes = [_template_regex(t) for t in TEMPLATES]
    for text in examples:
        n_bars, steps = parse_parts_body(text)
        tids = [t for t, rx in enumerate(regexes) if rx.fullmatch(text)]
        assert tids, text
        tid = tids[0]
        bpm = float(regexes[tid].fullmatch(text).group("bpm"))
        assert parts_to_text(steps, {"bpm": bpm, "n_bars": n_bars, "tpq": 4}, tid) == text
        used.add(tid)
    assert used == set(range(N_TEMPLATES))
    # the L1 docs test reads every line holding both "Bar 1:" and "@"; none may be multi-track
    assert not [ln for ln in section.splitlines() if "Bar 1:" in ln and "@" in ln]


# ----------------------------------------------------------------------------- MIDI file round trip


def test_quantized_parts_survive_a_midi_file(tmp_path):
    """What T12 will do: one track per program -> .mid (symusic) -> read back -> same parts."""
    symusic = pytest.importorskip("symusic")
    rng = random.Random(321)
    tpq, done = 480, 0
    while done < 30:
        parts, m, _ = random_case(rng)
        q = quantize_parts(parts, m["tpq"], m["n_bars"], out_tpq=tpq)
        if not q or len(q) > 15:  # >15 non-drum tracks would share MIDI channels
            continue
        score = symusic.Score(tpq)
        for program, notes in q.items():
            track = symusic.Track(name="", program=program, is_drum=False)
            for p, s, d in notes:
                track.notes.append(symusic.Note(s, d, p, 80))
            score.tracks.append(track)
        path = tmp_path / f"{done}.mid"
        score.dump_midi(str(path))
        back = symusic.Score(str(path))
        assert back.ticks_per_quarter == tpq
        assert not any(t.is_drum for t in back.tracks)
        got = [(t.program, [(n.pitch, n.time, n.duration) for n in t.notes]) for t in back.tracks]
        assert quantize_parts(got, tpq, m["n_bars"]) == q
        assert {p: sorted(ns, key=lambda n: (n[1], n[0], n[2])) for p, ns in got} == q
        done += 1
