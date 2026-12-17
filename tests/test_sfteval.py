"""Tests for relabel/sfteval.py and scripts/21_eval_sft.py (S0, evaluation). Run: python -m pytest tests/ -q"""

import importlib.util
import json
import random
from pathlib import Path

import pytest
from anticipation.vocab import CONTROL_OFFSET, DUR_OFFSET, NOTE_OFFSET, REST

from relabel.sfteval import (
    BUCKET_ORDER,
    ENote,
    bootstrap_ci,
    bootstrap_diff,
    bucket,
    error_summary,
    ids_to_notes,
    inst_key,
    match,
    notes_to_ids,
    score,
    summarize,
)
from relabel.sftfmt import EOS, LLAMA_VOCAB_SIZE, MIDI_BOS, midi_ids
from relabel.textfmt import quantize

from test_sftfmt import write_mid

ROOT = Path(__file__).resolve().parents[1]
V = LLAMA_VOCAB_SIZE

# a 2-bar window at 120 BPM: (start, dur, pitch, program) in 1/16 steps
GOLD = [ENote(0, 4, 60, 0), ENote(0, 4, 64, 0), ENote(4, 2, 67, 0), ENote(8, 8, 72, 0), ENote(20, 12, 48, 0)]


def dec(notes, bpm=120, n_bars=2, **kw):
    return ids_to_notes(notes_to_ids(notes, bpm), bpm, n_bars, **kw)


def replace(notes, i, **kw):
    out = list(notes)
    out[i] = out[i]._replace(**kw)
    return out


# --------------------------------------------------------------------------- decoding


@pytest.mark.parametrize("bpm", [25, 60, 97, 120, 150, 173, 300])
def test_roundtrip_notes_to_ids(bpm):
    rng = random.Random(bpm)
    max_steps = 990 * bpm // 1500  # anticipation durations stop at 9.99 s
    notes = sorted({ENote(s, rng.randint(1, min(64 - s, max_steps)), rng.randint(0, 127), rng.choice([0, 33, 128]))
                    for s in (rng.randrange(64) for _ in range(40))}, key=lambda m: (m.start, m.pitch, m.program, m.dur))
    d = ids_to_notes(notes_to_ids(notes, bpm), bpm, 4)
    assert d.valid and d.notes == notes


def test_notes_to_ids_rejects_unencodable():
    with pytest.raises(ValueError):
        notes_to_ids([ENote(0, 64, 60, 0)], 25)  # 38.4 s > 9.99 s


@pytest.mark.parametrize("bpm", [25, 72, 97, 120, 151, 300])
def test_roundtrip_through_real_midi(tmp_path, bpm):
    """notes -> .mid (mido) -> anticipation tokens -> ids_to_notes: the gold path of 20_build_sft.py."""
    rng = random.Random(bpm)
    max_dur = int(9.5 * bpm * 4 / 60)  # anticipation caps durations at 9.99 s (all v0 windows are below)
    parts = {}
    for program in (0, 33, 52):
        raw = [(rng.randint(30, 90), 120 * rng.randrange(64), 120 * rng.randint(1, 16)) for _ in range(25)]
        q = quantize(raw, 480, 4)
        parts[program] = [(p, s, min(d, 120 * max_dur)) for p, s, d in q]
    path = write_mid(tmp_path / f"w{bpm}.mid", parts, bpm=bpm)
    d = ids_to_notes(midi_ids(path) + [EOS], bpm, 4)
    want = sorted((ENote(s // 120, dd // 120, p, prog) for prog, ns in parts.items() for p, s, dd in ns),
                  key=lambda m: (m.start, m.pitch, m.program, m.dur))
    assert d.valid and d.notes == want


def test_snapping_rules():
    t = lambda x: V + x  # noqa: E731
    one = lambda time, dur, pitch=60: [t(time), t(DUR_OFFSET + dur), t(NOTE_OFFSET + pitch)]  # noqa: E731
    # 150 BPM: one 1/16 step = 10 x 10 ms; 5 -> exactly half a step -> rounds up
    assert ids_to_notes(one(5, 10) + [EOS], 150, 1).notes == [ENote(1, 1, 60, 0)]
    assert ids_to_notes(one(4, 10) + [EOS], 150, 1).notes == [ENote(0, 1, 60, 0)]
    # zero duration -> one step; offset past the window end -> cut at the end (1 bar = 16 steps)
    assert ids_to_notes(one(0, 0) + [EOS], 150, 1).notes == [ENote(0, 1, 60, 0)]
    assert ids_to_notes(one(150, 500) + [EOS], 150, 1).notes == [ENote(15, 1, 60, 0)]
    # drums: instrument 128
    assert ids_to_notes(one(0, 10, 128 * 128 + 36) + [EOS], 150, 1).notes == [ENote(0, 1, 36, 128)]


def test_bpm_forms():
    ids = notes_to_ids(GOLD, 117.6)
    assert ids_to_notes(ids, "117.6", 2).notes == ids_to_notes(ids, 117.6, 2).notes == GOLD
    with pytest.raises(ValueError):
        ids_to_notes(ids, 0, 2)
    with pytest.raises(ValueError):
        ids_to_notes(ids, 120, 0)


def test_missing_token_is_invalid_but_parsed():
    ids = notes_to_ids(GOLD, 120)
    d = ids_to_notes(ids[:4] + ids[5:], 120, 2)  # 2nd note's duration missing
    assert not d.valid and d.errors == {"bad_triplet": 1}
    assert d.n_skipped == 2 and len(d.notes) == len(GOLD) - 1


def test_time_backwards_is_invalid():
    ids = notes_to_ids(GOLD, 120)
    swapped = ids[6:9] + ids[:6] + ids[9:]  # 3rd triplet (later time) first
    d = ids_to_notes(swapped, 120, 2)
    assert d.errors == {"time_backwards": 1} and d.notes == GOLD
    assert not score(d, dec(GOLD), "L1")["pass"]


def test_no_eos():
    ids = notes_to_ids(GOLD, 120, eos=False)
    assert ids_to_notes(ids, 120, 2).errors == {"no_eos": 1}
    d = ids_to_notes(ids, 120, 2, require_eos=False)
    assert d.valid and not d.eos and d.notes == GOLD


def test_tokens_after_eos_are_ignored():
    ids = notes_to_ids(GOLD, 120) + [V + 5, 128009, 128009]
    d = ids_to_notes(ids, 120, 2)
    assert d.valid and d.n_after_eos == 3 and d.notes == GOLD


@pytest.mark.parametrize("bad", [1000, MIDI_BOS, V + CONTROL_OFFSET + 3, 128000])
def test_non_event_token(bad):
    ids = notes_to_ids(GOLD, 120)
    d = ids_to_notes(ids[:3] + [bad] + ids[3:], 120, 2)
    assert d.errors == {"bad_triplet": 1, "non_event_token": 1} and d.notes == GOLD


def test_rest_triplets_are_dropped():
    ids = notes_to_ids(GOLD, 120)  # two notes at 0 ms, the next at 500 ms
    rest = [V + 25, V + DUR_OFFSET, V + REST]
    d = ids_to_notes(ids[:6] + rest + ids[6:], 120, 2)
    assert d.valid and d.n_rest == 1 and d.notes == GOLD
    early = ids_to_notes(ids[:3] + rest + ids[3:], 120, 2)  # before a note at 0 ms: time goes backwards
    assert early.errors == {"time_backwards": 1} and early.notes == GOLD


def test_onset_outside_window():
    notes = GOLD + [ENote(32, 2, 60, 0)]  # bar 3 of a 2-bar window
    d = dec(notes)
    assert d.errors == {"onset_outside": 1} and ENote(32, 2, 60, 0) in d.notes
    m = score(d, dec(GOLD), "L1")
    assert m["extra"] == 1 and m["tp"] == len(GOLD) and not m["valid"]
    d2 = dec(notes, keep_outside=False)
    assert d2.valid and d2.n_dropped == 1 and d2.notes == GOLD


def test_empty_and_garbage():
    assert ids_to_notes([EOS], 120, 1).valid and ids_to_notes([EOS], 120, 1).notes == []
    d = ids_to_notes([1, 2, 3], 120, 1)
    assert d.errors == {"bad_triplet": 1, "no_eos": 1, "non_event_token": 3} and d.notes == []


# --------------------------------------------------------------------------- matching


def test_gold_is_perfect():
    g = dec(GOLD)
    m = score(g, g, "L1")
    assert (m["tp"], m["tp_dur"], m["n_pred"], m["n_gold"]) == (5, 5, 5, 5)
    assert m["f1"] == m["f1_dur"] == 1.0 and m["exact"] and m["valid"] and m["pass"]
    assert all(m[k] == 0 for k in ("missing", "extra", "wrong_inst", "pitch_octave", "pitch_other", "dur_wrong"))
    s = summarize([dict(m, id=str(i)) for i in range(3)])
    assert all(s[k] == 1.0 for k in ("valid", "eos", "f1", "f1_dur", "precision", "recall", "exact", "pass"))


def test_moved_note():
    m = match(replace(GOLD, 2, start=5), GOLD, "L1")
    assert m["tp"] == 4 and m["onset_shift"] == {1: 1} and m["missing"] == m["extra"] == 0
    assert not m["exact"] and m["f1"] == pytest.approx(0.8)
    m = match(replace(GOLD, 2, start=2), GOLD, "L1")
    assert m["onset_shift"] == {-2: 1}
    m = match(replace(GOLD, 2, start=12), GOLD, "L1")  # more than a beat away: missing + extra
    assert m["onset_shift"] == {} and m["missing"] == m["extra"] == 1


def test_changed_pitch():
    m = match(replace(GOLD, 3, pitch=74), GOLD, "L1")
    assert m["pitch_other"] == 1 and m["pitch_octave"] == 0 and m["tp"] == 4
    m = match(replace(GOLD, 3, pitch=60), GOLD, "L1")  # an octave lower
    assert m["pitch_octave"] == 1 and m["tp"] == 4


def test_deleted_note():
    m = match(GOLD[:-1], GOLD, "L1")
    assert m["missing"] == 1 and m["extra"] == 0 and m["tp"] == 4
    s = summarize([score(dec(GOLD[:-1]), dec(GOLD), "L1")])
    assert s["precision"] == 1.0 and s["recall"] == pytest.approx(0.8)


def test_added_note():
    m = match(GOLD + [ENote(10, 2, 70, 0)], GOLD, "L1")
    assert m["extra"] == 1 and m["missing"] == 0 and m["tp"] == 5
    s = summarize([score(dec(GOLD + [ENote(10, 2, 70, 0)]), dec(GOLD), "L1")])
    assert s["recall"] == 1.0 and s["precision"] == pytest.approx(5 / 6)


def test_duplicate_note_counts_as_extra():
    m = match(GOLD + [GOLD[0]], GOLD, "L1")
    assert m["tp"] == 5 and m["extra"] == 1 and not m["exact"]


def test_changed_duration():
    m = match(replace(GOLD, 1, dur=2), GOLD, "L1")
    assert m["tp"] == 5 and m["tp_dur"] == 4 and m["dur_wrong"] == 1 and m["f1"] == 1.0 and not m["exact"]


def test_changed_instrument():
    same_family = [n._replace(program=1) for n in GOLD]  # bright acoustic piano: still "piano"
    assert match(same_family, GOLD, "L1")["exact"]
    m = match(same_family, GOLD, "MT")  # MT compares programs
    assert m["tp"] == 0 and m["wrong_inst"] == 5
    m = match(replace(GOLD, 0, program=33), GOLD, "L1")  # bass family
    assert m["wrong_inst"] == 1 and m["tp"] == 4 and not m["exact"]


def test_inst_key():
    assert inst_key(0, "L1") == inst_key(7, "L1") == 0 and inst_key(8, "L1") == 1
    assert inst_key(128, "L1") == 16 and inst_key(33, "MT") == 33
    with pytest.raises(ValueError):
        inst_key(0, "L2")


# --------------------------------------------------------------------------- aggregation


def _row(id_, tp, n_pred, n_gold, valid=True, exact=False, **kw):
    r = {"id": id_, "tp": tp, "tp_dur": tp, "n_pred": n_pred, "n_gold": n_gold, "valid": valid, "eos": valid,
         "exact": exact, "pass": valid and exact, "f1": 2 * tp / (n_pred + n_gold), "errors": {},
         "onset_shift": {}, "dur_wrong": 0, "wrong_inst": 0, "pitch_octave": 0, "pitch_other": 0,
         "missing": n_gold - tp, "extra": n_pred - tp}
    r.update(kw)
    return r


def test_summarize_micro_and_macro():
    rows = [_row("a", 1, 2, 1), _row("b", 2, 2, 2, exact=True)]
    s = summarize(rows)
    assert s["f1"] == pytest.approx(6 / 7) and s["macro_f1"] == pytest.approx((2 / 3 + 1) / 2)
    assert s["precision"] == pytest.approx(3 / 4) and s["recall"] == pytest.approx(1.0)
    assert s["exact"] == 0.5 and s["n_windows"] == 2 and s["k"] == 1


def test_summarize_samples():
    rows = [_row("a", 2, 2, 2, exact=True), _row("a", 1, 2, 2), _row("b", 1, 2, 2), _row("b", 0, 1, 2),
            _row("c", 2, 2, 2, exact=True), _row("c", 2, 2, 2, exact=True)]
    s = summarize(rows)
    assert s["n_windows"] == 3 and s["n_rows"] == 6 and s["k"] == 2
    assert s["pass"] == pytest.approx(3 / 6) and s["pass_any"] == pytest.approx(2 / 3)
    assert s["mixed"] == pytest.approx(1 / 3)


def test_summarize_no_predictions():
    s = summarize([_row("a", 0, 0, 3)])
    assert s["precision"] == 0.0 and s["recall"] == 0.0 and s["f1"] == 0.0


def test_bootstrap():
    rng = random.Random(0)
    rows = [_row(str(i), t, 4, 4, exact=t == 4) for i, t in enumerate(rng.randint(0, 4) for _ in range(200))]
    ci1, ci2 = bootstrap_ci(rows, n_boot=500, seed=1), bootstrap_ci(rows, n_boot=500, seed=1)
    assert ci1 == ci2
    s = summarize(rows)
    for k in ("f1", "exact", "valid", "recall"):
        assert ci1[k][0] <= s[k] <= ci1[k][1]
    assert ci1["f1"][0] < ci1["f1"][1]
    perfect = [_row(str(i), 3, 3, 3, exact=True) for i in range(20)]
    assert bootstrap_ci(perfect, n_boot=200)["f1"] == (1.0, 1.0)


def test_bootstrap_diff():
    rng = random.Random(0)
    a = [_row(str(i), t, 4, 4, exact=t == 4) for i, t in enumerate(rng.randint(1, 4) for _ in range(150))]
    same = bootstrap_diff(a, list(reversed(a)), n_boot=300, seed=2)  # row order does not matter
    assert same["f1"] == (0.0, 0.0, 0.0) and same["exact"] == (0.0, 0.0, 0.0)
    worse = [dict(r, tp=r["tp"] - 1, tp_dur=r["tp_dur"] - 1, exact=False, **{"pass": False}) for r in a]
    d = bootstrap_diff(a, worse, n_boot=300, seed=2)
    sa, sw = summarize(a), summarize(worse)
    for k in ("f1", "f1_dur", "exact", "recall", "pass_any"):
        assert d[k][0] == pytest.approx(sa[k] - sw[k])
        assert d[k][1] <= d[k][0] <= d[k][2]
    assert d["f1"][1:] == pytest.approx((0.25, 0.25))  # one note of four lost in every window
    assert d["exact"][1] > 0  # the paired interval excludes 0
    # samples: rows sharing an id are one window; mixed with a greedy side is fine
    samples = [dict(r, sample=s) for r in a for s in range(2)]
    ds = bootstrap_diff(samples, a, n_boot=100)
    assert ds["f1"] == (0.0, 0.0, 0.0)
    assert bootstrap_diff([], [], n_boot=10)["f1"][0] != bootstrap_diff([], [], n_boot=10)["f1"][0]  # nan
    with pytest.raises(ValueError):
        bootstrap_diff(a, a[1:])


def test_error_summary():
    rows = [score(dec(replace(GOLD, 2, start=5)), dec(GOLD), "L1"),
            score(ids_to_notes(notes_to_ids(GOLD[:-1], 120, eos=False), 120, 2), dec(GOLD), "L1")]
    e = error_summary(rows)
    assert e["structural"] == {"no_eos": 1}
    assert e["notes"]["onset_shift"] == 1 and e["notes"]["missing"] == 1 and e["onset_shift"] == {1: 1}


def test_bucket_labels():
    assert [bucket("bpm", x) for x in (25, 89, 90, 119, 120, 149, 150, 300)] == \
        ["<90", "<90", "90-119", "90-119", "120-149", "120-149", ">=150", ">=150"]
    assert [bucket("n_notes", x) for x in (1, 8, 9, 16, 17, 32, 33, 64, 65)] == \
        ["1-8", "1-8", "9-16", "9-16", "17-32", "17-32", "33-64", "33-64", "65+"]
    assert [bucket("win_quant", x) for x in (None, 0.5, 0.9, 1.0)] == ["n/a", "<0.9", ">=0.9", ">=0.9"]
    assert [bucket("n_parts", x) for x in (2, 3, 4, 5, 7, 8, 14)] == ["2", "3-4", "3-4", "5-7", "5-7", "8+", "8+"]
    assert bucket("n_bars", 3) == "3"
    for key, labels in BUCKET_ORDER.items():
        assert len(set(labels)) == len(labels), key
    with pytest.raises(ValueError):
        bucket("foo", 1)


# --------------------------------------------------------------------------- scripts/21_eval_sft.py end to end


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_script_end_to_end(tmp_path):
    ev = _load_script("21_eval_sft.py")
    rng = random.Random(3)
    rows, gens_gold, gens_bad, gens_samp = [], [], [], []
    for i in range(12):
        notes = sorted({ENote(rng.randrange(32), 2, rng.randint(40, 80), 33) for _ in range(6)})
        target = notes_to_ids(notes, 100)
        rows.append({"id": f"w{i}", "lakh_id": "x", "split": "val", "level": "L1", "format": "bars", "n_bars": 2,
                     "bpm": 100, "win_quant": 1.0, "n_notes": len(notes), "programs": [33],
                     "input_ids": [128000, 5, MIDI_BOS] + target, "n_prompt": 3})
        gens_gold.append({"id": f"w{i}", "gen_ids": target})
        gens_bad.append({"id": f"w{i}", "gen_ids": target[:-4] + [EOS] if i % 2 else target[:-1]})
        gens_samp += [{"id": f"w{i}", "gen_ids": target, "sample": 0},
                      {"id": f"w{i}", "gen_ids": target[3:], "sample": 1}]
    data = tmp_path / "toy.jsonl"
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    run = tmp_path / "run"
    run.mkdir()
    for name, g in (("gen_gold_greedy", gens_gold), ("gen_bad_greedy", gens_bad), ("gen_x_sample", gens_samp)):
        (run / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in g))
    assert ev.main(["--run", str(run), "--data", str(data), "--n-boot", "100"]) == 0
    md = (run / "metrics.md").read_text()
    gold_sec = md.split("## `gen_gold_greedy.jsonl`")[1].split("## ")[0]
    assert "| note F1 (onset + pitch + instrument) | 100.0% | 100.0–100.0 |" in gold_sec
    assert "| pass (valid and exact) | 100.0% |" in gold_sec
    bad_sec = md.split("## `gen_bad_greedy.jsonl`")[1].split("## ")[0]
    assert "| valid (structure, EOS, onsets in window) | 50.0% |" in bad_sec and "no_eos 6" in bad_sec
    samp_sec = md.split("## `gen_x_sample.jsonl`")[1]
    assert "pass@2 (some sample passes) | 100.0%" in samp_sec and "| pass (valid and exact) | 50.0% |" in samp_sec
    tsv = (run / "eval_gen_bad_greedy.tsv").read_text().splitlines()
    assert len(tsv) == 13 and tsv[0].startswith("id\tsample\tvalid")
    # --baseline: no EOS required
    assert ev.main(["--run", str(run), "--data", str(data), "--gen", "gen_bad_greedy.jsonl", "--baseline",
                    "--out", str(run / "m_base.md"), "--n-boot", "50"]) == 0
    assert "| valid (structure, EOS, onsets in window) | 100.0% |" in (run / "m_base.md").read_text()
    # an id that is not in --data stops the script
    (run / "gen_unknown_greedy.jsonl").write_text(json.dumps({"id": "nope", "gen_ids": [EOS]}) + "\n")
    with pytest.raises(SystemExit):
        ev.main(["--run", str(run), "--data", str(data), "--gen", "gen_unknown_greedy.jsonl"])
