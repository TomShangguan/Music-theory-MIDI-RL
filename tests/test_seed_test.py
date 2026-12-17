"""Seed test: the opening bar of scripts/32_seed_test_items.py and the views / bar-1 score of
scripts/33_seed_test_score.py."""
import importlib.util
import json
from pathlib import Path

import mido
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _load("seed_test_items", "32_seed_test_items.py")
SC = _load("seed_test_score", "33_seed_test_score.py")
TPQ = 480


def _midi(path: Path, parts: dict, bpm: int = 100, drums_bar1: bool = True):
    """A 4/4 file: an optional drums-only first bar, then {program: [(pitch, start_beat, beats)]} from bar 2 (or
    bar 1 without the drums bar)."""
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    ev = []
    off = 4 * TPQ if drums_bar1 else 0
    if drums_bar1:
        for k in range(4):
            ev += [(k * TPQ, 1, 9, 36), (k * TPQ + TPQ // 2, 0, 9, 36)]
    for ch, (prog, notes) in enumerate(parts.items()):
        tr.append(mido.Message("program_change", channel=ch, program=prog, time=0))
        for p, s, d in notes:
            ev += [(off + int(s * TPQ), 1, ch, p), (off + int((s + d) * TPQ), 0, ch, p)]
    now = 0
    for t, on, ch, p in sorted(ev, key=lambda e: (e[0], e[1])):
        tr.append(mido.Message("note_on" if on else "note_off", channel=ch, note=p, velocity=80, time=t - now))
        now = t
    tr.append(mido.MetaMessage("end_of_track", time=TPQ))
    mido.MidiFile(type=1, ticks_per_beat=TPQ, tracks=[tr]).save(str(path))


@pytest.fixture(scope="module")
def tok_ready():
    tok = S.find_tokenizer()
    if not tok:
        pytest.skip("no Llama 3.2 tokenizer.json in the HF cache")
    S._init({"tokenizer": tok, "max_text_tokens": 1500})


def _row(loc: str) -> dict:
    return {"id": "sft_x_2046", "caption_id": "abc", "location": loc, "combo": "key", "split": "val",
            "params": {"key": {"tonic": "C", "mode": "major"}}, "instruments": ["Piano"], "caption": "A piano piece.",
            "prompt": "A piano piece. Use only notes from the C major scale."}


def test_opening_bar_skips_a_drums_only_bar_and_starts_at_zero(tmp_path, tok_ready, monkeypatch):
    _midi(tmp_path / "a.mid", {0: [(60, 0, 1), (64, 1, 1), (67, 2, 1), (72, 3, 1)], 33: [(36, 0, 2), (43, 2, 2)]})
    monkeypatch.setattr(S, "RAW", tmp_path)
    (tmp_path / "bar1").mkdir()
    it, why = S.build_one((_row("a.mid"), str(tmp_path)))
    assert why is None
    assert (it["bar_format"], it["start_bar"], it["bpm"], it["n_seed_notes"], it["programs"]) == ("MT", 2, 100, 6, [0, 33])
    assert it["bar_end_s"] == 2.4 and len(it["seed_tokens"]) == 18 and it["seed_tokens"][0] == 0   # moved to time 0
    assert "Bar 1:" in it["bar_text"] and it["n_prompt_B"] > it["n_prompt_A"]
    assert it["n_prompt_C"] == it["n_prompt_A"] + 18
    assert (tmp_path / "bar1" / "st_abc.mid").exists()


def test_one_part_bar_uses_the_one_track_text(tmp_path, tok_ready, monkeypatch):
    _midi(tmp_path / "b.mid", {0: [(60, 0, 1), (62, 1, 1), (64, 2, 1), (65, 3, 1)]}, bpm=120, drums_bar1=False)
    monkeypatch.setattr(S, "RAW", tmp_path)
    (tmp_path / "bar1").mkdir()
    it, why = S.build_one((_row("b.mid"), str(tmp_path)))
    assert why is None
    assert (it["bar_format"], it["start_bar"], it["n_seed_notes"], it["bar_end_s"]) == ("L1", 1, 4, 2.0)


def test_sparse_opening_bar_is_rejected(tmp_path, tok_ready, monkeypatch):
    _midi(tmp_path / "c.mid", {0: [(60, 0, 4)], 33: [(36, 0, 4)]})   # 2 notes < 4
    monkeypatch.setattr(S, "RAW", tmp_path)
    (tmp_path / "bar1").mkdir()
    it, why = S.build_one((_row("c.mid"), str(tmp_path)))
    assert it is None and why == "fewer_than_4_notes"


def test_after_bar_keeps_onsets_from_the_bar_end_on():
    toks = [0, 10050, 11060, 150, 10050, 11062, 200, 10050, 11064, 250, 10050, 11065]
    assert SC.after_bar(toks, 2.0) == [200, 10050, 11064, 250, 10050, 11065]
    assert SC.after_bar([10050, 11060, 0], 2.0) == [10050, 11060, 0]      # not a triple start: kept as it is
    assert SC.trim(list(range(2050))) == list(range(2046)) and SC.trim([1] * 7) == [1] * 6


def test_load_outputs_needs_every_kind(tmp_path):
    p = tmp_path / "out.jsonl"
    p.write_text("".join(json.dumps({"id": f"st_a#{k}", "tokens": [0, 10010, 11060]}) + "\n" for k in "AB"))
    with pytest.raises(SystemExit, match="missing"):
        SC.load_outputs(str(p), {"st_a": {}})
    p.write_text("".join(json.dumps({"id": f"st_a#{k}", "tokens": [0, 10010, 11060]}) + "\n" for k in "ABC"))
    assert SC.load_outputs(str(p), {"st_a": {}})[("st_a", "C")] == [0, 10010, 11060]


def test_bar1_score_of_a_copy_and_of_nothing():
    seed = [0, 10050, 11060, 50, 10050, 11064]   # C4 then E4 (piano), half a second each at 120 BPM
    it = {"id": "st_a", "seed_tokens": seed, "bpm": 120, "bar_format": "MT"}
    outs = {("st_a", "B"): seed + [250, 10050, 11067], ("st_a", "A"): [250, 10050, 11067]}
    b = SC.bar1_scores([it], outs, "B")[0]
    a = SC.bar1_scores([it], outs, "A")[0]
    assert (b["f1"], b["exact"], b["n_gold"]) == (1.0, True, 2)
    assert (a["f1"], a["exact"], a["n_pred"]) == (0.0, False, 0)


RP = _load("seed_test_repeat", "34_seed_test_repeat.py")


def test_pitched_notes_skip_drums_rest_and_broken_triples():
    toks = [0, 10050, 11000 + 60,              # piano C4 at 0 s
            50, 10050, 11000 + 128 * 128 + 36,  # drums: left out
            100, 10050, 27512,                 # REST: left out
            150, 11060, 10010,                 # not a (time, dur, note) triple: left out
            200, 10050, 11000 + 33 * 128 + 40]  # bass E2 at 2 s
    assert RP.pitched_notes(toks) == [(0.0, 60), (2.0, 40)]


def test_bars_round_onsets_to_the_grid():
    bars = RP.bars_of([(0.0, 60), (0.49, 62), (1.99, 64), (2.5, 65)], 2.0, 2)   # 2 s bars, 1/16 = 0.125 s
    assert bars == [{(0, 60), (4, 62)}, {(0, 64), (4, 65)}]                  # 1.99 s rounds into bar 2


def test_measures_count_a_loop_of_bar_one():
    x, y = {(0, 60), (4, 64), (8, 67), (12, 72)}, {(0, 62), (8, 65)}
    m = RP.measures([x, x, x | {(14, 71)}, y, set()])
    assert m["rep1"] == pytest.approx(2 / 4)          # bar 2 identical, bar 3 F1 = 8/9 >= 0.8, bars 4-5 not
    assert m["rep1_exact"] == pytest.approx(1 / 4)
    assert m["self_rep"] == pytest.approx(1 / 3)      # non-empty bars 2-4: only bar 2 repeats an earlier bar
    assert m["empty"] == pytest.approx(1 / 4)
    assert (m["pc"], m["pitches"], m["notes"]) == (6, 7, 15)   # 60 and 72 share a pitch class
