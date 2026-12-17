"""S5b degradation check: relabel/capeval.py (caption sample, reading and describing caption -> MIDI generations,
paired bootstrap), the prompt-only (CAP) rows in relabel/sftdata.py, train/generate.py --dry-run on a caption file
and scripts/23_degrade_check.py (captions, report). Run: python -m pytest tests/ -q"""

import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path

import mido
import numpy as np
import pytest
from anticipation import config as acfg
from anticipation import vocab as av

from relabel import capeval, sftdata, sfteval
from relabel.sftfmt import BOS, EOS, LLAMA_VOCAB_SIZE, MAX_LEN, MIDI_BOS, SYSTEM
from relabel.tokens import find_tokenizer

ROOT = Path(__file__).resolve().parents[1]
V = LLAMA_VOCAB_SIZE
CAP = ROOT / "data" / "sft" / "cap_eval200.jsonl"
needs_cap = pytest.mark.skipif(not CAP.exists(), reason="data/sft/cap_eval200.jsonl not built (S5b captions)")
needs_tok = pytest.mark.skipif(find_tokenizer() is None, reason="Llama 3.2 tokenizer.json not in the HF cache")


def run(*args, ok=True):
    p = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if ok:
        assert p.returncode == 0, p.stdout + p.stderr
    return p


def trip(t, d, note):  # one (time, duration, note) triplet as MIDI-LLM ids; times in 10 ms
    return [V + av.TIME_OFFSET + t, V + av.DUR_OFFSET + d, V + av.NOTE_OFFSET + note]


def rest(t):
    return [V + av.TIME_OFFSET + t, V + av.DUR_OFFSET, V + av.REST]


class FakeTok:
    """Stands in for the Llama tokenizer: one id per character (enough for row structure)."""

    def encode(self, s, add_special_tokens=False):
        return [1000 + ord(c) % 5000 for c in s]


def cap_row(rid, n_prompt=6, **meta):
    m = {"instrument_numbers_sorted": [0, 33, 128], "tempo": 120, **meta}
    return {"id": rid, "lakh_id": rid, "split": "eval", "level": "CAP", "format": "caption", "n_bars": None,
            "bpm": None, "win_quant": None, "n_notes": None, "programs": None, "text": "x" * n_prompt,
            "location": f"lmd_full/{rid[0]}/{rid}.mid", "meta": m,
            "input_ids": [BOS] + list(range(100, 100 + n_prompt - 2)) + [MIDI_BOS], "n_prompt": n_prompt}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- constants


def test_constants_match_anticipation():
    assert (capeval.TIME_OFFSET, capeval.DUR_OFFSET, capeval.NOTE_OFFSET, capeval.REST) == \
        (av.TIME_OFFSET, av.DUR_OFFSET, av.NOTE_OFFSET, av.REST)
    assert capeval.MAX_PITCH == av.MAX_PITCH and capeval.TIME_RESOLUTION == acfg.TIME_RESOLUTION
    assert capeval.MAX_TIME == acfg.MAX_TIME and capeval.DRUMS == sfteval.DRUM_PROGRAM
    assert av.NOTE_OFFSET + 128 * av.MAX_PITCH + 127 < av.REST  # drums (instrument 128) are notes, not REST
    assert sftdata.filler_ids(3) == trip(0, 10, 60)  # sftdata spells the offsets out (no anticipation import)


# --------------------------------------------------------------------------- the caption sample


def test_pick_ids_seeded_sorted_and_prefix_stable():
    pool = [f"{i:032x}" for i in range(896)]
    a = capeval.pick_ids(pool, 200, seed=0)
    assert a == sorted(a) and len(set(a)) == 200 and set(a) <= set(pool)
    assert capeval.pick_ids(list(reversed(pool)) + pool[:5], 200, seed=0) == a  # order / duplicates don't matter
    assert set(capeval.pick_ids(pool, 50, seed=0)) <= set(a) <= set(capeval.pick_ids(pool, 300, seed=0))
    assert capeval.pick_ids(pool, 200, seed=1) != a
    for bad in (0, 897):
        with pytest.raises(ValueError):
            capeval.pick_ids(pool, bad)


def test_caption_row_is_a_prompt_only_row(tmp_path):
    rec = {"location": "lmd_full/a/abc.mid", "caption": "A calm piano piece.", "tempo": 90, "test_set": True,
           "instrument_numbers_sorted": [0, 0, 128], "genre": ["classical"], "all_chords": ["C"]}
    r = capeval.caption_row(rec, FakeTok(), {"n": 1, "seed": 0})
    assert r["id"] == r["lakh_id"] == "abc" and r["level"] == "CAP" and r["split"] == "eval"
    assert r["input_ids"][0] == BOS and r["input_ids"][-1] == MIDI_BOS and r["n_prompt"] == len(r["input_ids"])
    assert len(r["input_ids"]) == 2 + len(SYSTEM + rec["caption"] + " ")  # BOS + one fake id per char + MIDI_BOS
    assert r["meta"]["instrument_numbers_sorted"] == [0, 0, 128] and "all_chords" not in r["meta"]
    assert r["meta"]["key"] is None and r["pick"] == {"n": 1, "seed": 0}
    sftdata.check_row(r)
    rows = sftdata.load_rows(write_jsonl(tmp_path / "cap_x.jsonl", [r]), split="eval")
    assert rows[0]["id"] == "abc"


def test_check_row_prompt_only_rules():
    sftdata.check_row(cap_row("a"))
    with_target = cap_row("a")
    with_target["input_ids"] = with_target["input_ids"] + [V, EOS]  # a target after the prompt
    no_bos = cap_row("a")
    no_bos["input_ids"][0] = 5
    long = cap_row("a")
    long["input_ids"] = [BOS] + [7] * (MAX_LEN - 3) + [MIDI_BOS]  # no room for a triplet under 2048
    long["n_prompt"] = len(long["input_ids"])
    for bad in (with_target, no_bos, long):
        with pytest.raises(ValueError):
            sftdata.check_row(bad)
    l1 = cap_row("a")
    l1["level"] = "L1"  # an L1 row still needs its target
    with pytest.raises(ValueError):
        sftdata.check_row(l1)


def test_max_new_tokens_and_batch_plan_for_captions():
    assert sftdata.max_new_tokens_for("CAP", 131) == 1917 and sftdata.max_new_tokens_for("CAP", 63) == 1983
    lens = [70, 131, 99, 63, 100]
    plan = sftdata.batch_plan(lens, 2, lambda n: sftdata.max_new_tokens_for("CAP", n))
    assert plan == [([1, 4], 1917), ([2, 0], 1947), ([3], 1983)]  # longest prompts first; cap of the longest


def test_filler_ids_known_answers():
    ids = sftdata.filler_ids(1917)
    assert len(ids) == 1917 and all(x in sftdata.ALLOWED_TOKEN_IDS for x in ids)
    d = capeval.describe(ids, {"instrument_numbers_sorted": [0, 33], "tempo": 120})
    assert d["valid"] == 1 and d["n_notes"] == 639 and d["n_rest"] == 0 and d["rest_share"] == 0
    assert d["duration_s"] == pytest.approx(63.9) and d["notes_per_s"] == pytest.approx(10.0)
    assert d["n_instruments"] == 1 and d["pitch_range"] == 0 and d["has_drums"] == 0
    assert (d["inst_p"], d["inst_r"]) == (1.0, 0.5)
    with pytest.raises(ValueError):
        sftdata.filler_ids(3000)  # past anticipation's 100 s


# --------------------------------------------------------------------------- reading a generation


def test_parse_triplets_rest_eos_and_errors():
    ids = trip(0, 50, 60) + rest(100) + trip(100, 25, 128 * 128 + 36) + [EOS] + trip(5, 5, 5)
    p = capeval.parse(ids)
    assert p.eos and p.n_tokens == 9 and p.valid and p.n_rest == 1 and p.max_time == 100
    assert p.notes == [(0, 50, 60, 0), (100, 25, 36, 128)]
    broken = trip(0, 50, 60)[:2] + trip(10, 50, 62) + [V + av.CONTROL_OFFSET] + trip(5, 5, 64)  # cut, control, back
    q = capeval.parse(broken)
    assert not q.eos and q.n_tokens == len(broken) and not q.valid and not q.valid_1s
    assert (q.bad_triplet, q.non_event, q.time_backwards) == (2, 1, 1) and len(q.notes) == 2
    assert q.big_backwards == 0 and q.clean_tokens == 0  # the cut triplet at the very start comes first
    assert p.clean_tokens == p.n_tokens == 9 and p.big_backwards == 0


def test_parse_small_and_big_steps_back():
    """A step back of less than 1 s (a chord written out of order) keeps valid_1s; one of 1 s or more does not, and
    clean_tokens stops before it."""
    slip = trip(0, 50, 60) + trip(30, 50, 64) + trip(29, 50, 67) + trip(100, 50, 72)
    p = capeval.parse(slip)
    assert (p.time_backwards, p.big_backwards, p.valid, p.valid_1s, p.clean_tokens) == (1, 0, False, True, 12)
    jump = trip(0, 50, 60) + trip(500, 50, 64) + trip(500 - capeval.BIG_BACKWARD, 50, 67) + [V + 1] + trip(600, 5, 5)
    q = capeval.parse(jump)
    assert (q.time_backwards, q.big_backwards, q.bad_triplet, q.valid_1s, q.clean_tokens) == (1, 1, 1, False, 6)
    late = trip(0, 50, 60) * 3 + [V + av.CONTROL_OFFSET + 7] + trip(10, 50, 60)
    r = capeval.parse(late)
    assert (r.bad_triplet, r.non_event, r.big_backwards, r.clean_tokens) == (1, 1, 0, 9)
    d = capeval.describe(slip + [EOS], {"instrument_numbers_sorted": [0]})
    assert (d["valid"], d["valid_1s"], d["big_backwards"], d["clean_tokens"], d["n_tokens"]) == (0, 1, 0, 12, 12)


def test_parse_agrees_with_sfteval():
    """Same triplet rules as sfteval.ids_to_notes: counts of notes, REST, bad runs, non-event ids, time going back."""
    rng = random.Random(0)
    for _ in range(200):
        ids, t = [], 0
        for _ in range(rng.randint(0, 40)):
            u = rng.random()
            t = max(0, t + rng.randint(-30, 120))
            if u < 0.6:
                ids += trip(t, rng.randint(0, 300), rng.choice([60, 128 * 128 + 38, 33 * 128 + 40]))
            elif u < 0.75:
                ids += rest(t)
            elif u < 0.85:
                ids += trip(t, 10, 61)[:rng.randint(1, 2)]
            elif u < 0.92:
                ids.append(V + rng.choice([av.CONTROL_OFFSET + 5, av.SEPARATOR]))
            else:
                ids.append(rng.choice([EOS, 1000]))
        p = capeval.parse(ids)
        s = sfteval.ids_to_notes(ids, 120, 4, require_eos=False)
        assert len(p.notes) == len(s.notes) and p.n_rest == s.n_rest and p.eos == s.eos
        assert p.bad_triplet == s.errors.get("bad_triplet", 0)
        assert p.non_event == s.errors.get("non_event_token", 0)
        assert p.time_backwards == s.errors.get("time_backwards", 0)


# --------------------------------------------------------------------------- per-generation metrics


def test_describe_known_values():
    meta = {"instrument_numbers_sorted": [0, 0, 33, 128], "tempo": 120}
    ids = (trip(0, 50, 60) + trip(0, 50, 128 * 128 + 36) + trip(50, 50, 64) + trip(100, 50, 67) + rest(150)
           + [EOS])
    d = capeval.describe(ids, meta)
    assert set(d) == set(capeval.FIELDS)
    assert d["valid"] == 1 and d["eos"] == 1 and d["n_tokens"] == 15 and d["n_notes"] == 4 and d["n_rest"] == 1
    assert d["valid_1s"] == 1 and d["big_backwards"] == 0 and d["clean_tokens"] == 15
    assert d["rest_share"] == pytest.approx(0.2) and d["duration_s"] == 1.5 and d["span_s"] == 1.5
    assert d["notes_per_s"] == pytest.approx(4 / 1.5) and d["n_instruments"] == 2
    assert (d["inst_p"], d["inst_r"], d["inst_f1"]) == pytest.approx((1.0, 2 / 3, 0.8))  # {0,128} vs {0,33,128}
    assert (d["fam_p"], d["fam_r"], d["fam_f1"]) == pytest.approx((1.0, 2 / 3, 0.8))  # families {0,16} vs {0,4,16}
    assert d["has_drums"] == d["ref_drums"] == d["drums_agree"] == 1
    assert (d["pitch_lo"], d["pitch_hi"], d["pitch_range"]) == (60, 67, 7)  # the drum note (36) is left out
    assert (d["open_inst_p"], d["open_fam_p"], d["open_drums"], d["open_n_instruments"]) == (1.0, 1.0, 1.0, 2)
    late = capeval.describe(trip(0, 10, 60) * capeval.OPEN_NOTES + trip(10, 10, 128 * 128 + 36)
                            + trip(20, 10, 40 * 128 + 50), meta)  # drums and a violin only after 8 notes
    assert (late["open_drums"], late["open_n_instruments"], late["open_inst_p"]) == (0.0, 1, 1.0)
    assert (late["has_drums"], late["n_instruments"], late["inst_p"]) == (1.0, 3, pytest.approx(2 / 3))
    assert d["stop_tokens"] == 15 and d["stop_s"] == 1.5 and d["stop_bars"] == pytest.approx(1.5 * 120 / 240)
    # REST after the music: span_s grows, duration_s does not; no EOS -> no stop fields
    d2 = capeval.describe(trip(0, 100, 60) + rest(100) + rest(200) + rest(300), meta)
    assert d2["duration_s"] == 1.0 and d2["span_s"] == 3.0 and d2["rest_share"] == 0.75
    assert all(math.isnan(d2[f]) for f in ("stop_tokens", "stop_s", "stop_bars"))
    assert d2["has_drums"] == 0 and d2["drums_agree"] == 0 and (d2["inst_p"], d2["inst_r"]) == (1.0, 1 / 3)


def test_describe_families_and_undefined_cases():
    meta = {"instrument_numbers_sorted": [24, 33], "tempo": 100}
    d = capeval.describe(trip(0, 10, 25 * 128 + 50) + trip(0, 10, 34 * 128 + 40), meta)  # programs 25, 34
    assert d["inst_f1"] == 0 and d["fam_f1"] == 1  # same families (guitar, bass), other programs
    empty = capeval.describe([], meta)
    assert empty["valid"] == 1 and empty["n_notes"] == 0 and empty["duration_s"] == 0
    assert math.isnan(empty["notes_per_s"]) and math.isnan(empty["rest_share"]) and math.isnan(empty["pitch_range"])
    assert (empty["inst_p"], empty["inst_r"], empty["inst_f1"]) == (0.0, 0.0, 0.0)
    assert (empty["open_inst_p"], empty["open_drums"], empty["open_n_instruments"]) == (0.0, 0.0, 0)
    nolist = capeval.describe(trip(0, 10, 60), {"instrument_numbers_sorted": [], "tempo": 100})
    assert all(math.isnan(nolist[f]) for f in ("inst_p", "inst_r", "inst_f1", "fam_f1", "ref_drums", "drums_agree",
                                                 "open_inst_p", "open_fam_p"))
    drums_only = capeval.describe(trip(0, 10, 128 * 128 + 36), meta)
    assert drums_only["has_drums"] == 1 and math.isnan(drums_only["pitch_range"]) and drums_only["drums_agree"] == 0


def test_reference_ids_cuts_at_100_s_and_whole_triplets(tmp_path):
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))  # 120 BPM: 1 s = 960 ticks
    tr.append(mido.Message("program_change", program=33, time=0))
    for k, start_s in enumerate([0, 1, 5, 99, 101, 102]):  # a 3 s gap (REST) and notes past 100 s
        prev = 0 if k == 0 else [0, 1, 5, 99, 101, 102][k - 1] + 0.5
        tr.append(mido.Message("note_on", note=40 + k, velocity=80, time=int((start_s - prev) * 960)))
        tr.append(mido.Message("note_off", note=40 + k, velocity=0, time=480))
    p = tmp_path / "x.mid"
    mid.save(p)
    ids = capeval.reference_ids(p, 1000)
    d = capeval.describe(ids, {"instrument_numbers_sorted": [33], "tempo": 120})
    assert len(ids) % 3 == 0 and d["valid"] == 1 and d["n_notes"] == 4  # the notes at 101 s and 102 s are cut
    assert d["n_rest"] > 0 and d["duration_s"] == pytest.approx(99.5, abs=0.02)
    assert d["inst_f1"] == 1
    assert capeval.reference_ids(p, 7) == ids[:6]  # rounded down to whole triplets


def test_paired_diff():
    b = np.array([0.0, 1.0, 2.0, 3.0, float("nan")])
    d, lo, hi, n = capeval.paired_diff(b + 1, b, n_boot=200)
    assert (d, lo, hi, n) == (1.0, 1.0, 1.0, 4)  # the NaN position is left out
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    d, lo, hi, n = capeval.paired_diff(x + 0.5 + rng.normal(scale=0.1, size=300), x, n_boot=500)
    assert lo < 0.5 < hi and lo > 0.4 and hi < 0.6 and n == 300
    assert capeval.paired_diff([1.0, 2.0], [1.0, 2.0], seed=3) == capeval.paired_diff([1.0, 2.0], [1.0, 2.0], seed=3)
    assert math.isnan(capeval.paired_diff([float("nan")], [1.0])[0])
    d, lo, hi, n = capeval.paired_diff([1.0, 2.0, 5400.0], [0.0, 0.0, 0.0], n_boot=200, median=True)
    assert d == 2.0 and 1.0 <= lo <= hi <= 5400.0 and n == 3  # one huge value does not move the median
    with pytest.raises(ValueError):
        capeval.paired_diff([1.0], [1.0, 2.0])
    assert capeval.nanmean([1.0, float("nan"), 3.0]) == 2.0 and math.isnan(capeval.nanmean([]))


# --------------------------------------------------------------------------- pipeline: generate.py + 23 report


def _caption_file(tmp_path, n=7):
    rows = [cap_row(f"{c}{i:031x}", n_prompt=6 + 3 * i, instrument_numbers_sorted=[0, 33] if i % 2 else [0, 128])
            for i, c in zip(range(n), "abcdefg")]
    rows[0]["meta"]["instrument_numbers_sorted"] = []
    return write_jsonl(tmp_path / "cap_t7.jsonl", rows)


def test_generate_dry_run_on_captions_and_report(tmp_path):
    cap = _caption_file(tmp_path)
    d = tmp_path / "degrade"
    base = ["train/generate.py", "--data", cap, "--split", "eval", "--mode", "sample", "--samples", "1", "--dry-run",
            "--batch-seqs", "3"]
    p = run(*base, "--run", d / "noeos", "--no-eos")
    assert "7 CAP prompts (length 6-24) x 1 in 3 batches" in p.stdout and "filler notes" in p.stdout
    run(*base, "--run", d / "noeos", "--no-eos", "--name", "l1fullshuf-ep3")
    run(*base, "--run", d / "eos", "--name", "l1fullshuf-ep3")
    p = run(*base, "--run", d / "x", "--name", "a-{ckpt}", ok=False)
    assert p.returncode != 0 and "needs --adapter" in p.stderr
    p = run("train/generate.py", "--data", cap, "--mode", "greedy", "--dry-run", "--run", d / "x", ok=False)
    assert "no val rows" in p.stderr  # caption rows are split "eval"

    meta = json.loads((d / "noeos" / "gen_meta" / "gen_base_capt7_sample.json").read_text())
    caps = [sftdata.max_new_tokens_for("CAP", n) for n in (24, 15, 6)]  # batches 24/21/18, 15/12/9, 6
    assert meta["batch_caps"] == [[3, caps[0]], [3, caps[1]], [1, caps[2]]]
    assert meta["temperature"] == 1.0 and meta["top_p"] == 0.98 and meta["top_k"] == 0 and not meta["allow_eos"]
    gens = {json.loads(x)["id"]: json.loads(x) for x in (d / "noeos" / "gen_base_capt7_sample.jsonl").open()}
    lens = sorted(len(g["gen_ids"]) for g in gens.values())
    assert lens == sorted([caps[0]] * 3 + [caps[1]] * 3 + [caps[2]])

    p = run("scripts/23_degrade_check.py", "report", "--dir", d, "--cap", cap, "--no-reference", "--n-boot", "100",
            "--train-data", ROOT / "missing.jsonl")
    assert "CHECK" not in p.stdout and "dry run" in p.stdout
    rep = (d / "degrade_check.md").read_text()
    assert "7 end exactly at their batch cap" in rep and "## 3. 配对差" in rep and "## 4. 许结束符时停在哪" in rep
    assert "## 5." not in rep  # no train files given
    assert "| 合法（百分点） | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |" in rep
    assert "| 合法（容 1 s 内倒退）（百分点） | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |" in rep
    assert "(n=6)" in rep  # one caption without an instrument list
    assert "| 开头 8 个音：有鼓（百分点） | +0.0 [+0.0, +0.0] | +0.0 [+0.0, +0.0] |" in rep
    assert "| 原版 | 不许 | 100.0 | 100.0 | 0.0 | 1.00 | 0.0 |" in rep  # filler: one piano, all 8 in the list
    tsv = [line.split("\t") for line in (d / "degrade_rows.tsv").read_text().splitlines()]
    head = tsv[0]
    assert len(tsv) == 1 + 3 * 7 and head[:5] == ["model", "sub", "name", "id", "sample"]
    row = dict(zip(head, tsv[1]))
    assert row["valid"] == "1" and row["notes_per_s"] == "10" and row["n_instruments"] == "1"
    assert row["valid_1s"] == "1" and row["clean_tokens"] == row["n_tokens"]

    # a file that misses a caption, or settings that disagree with the directory, stop the report
    bad = d / "noeos" / "gen_l1fullshuf-ep3_capt7_sample.jsonl"
    lines = bad.read_text().splitlines()
    bad.write_text("\n".join(lines[1:]) + "\n")
    p = run("scripts/23_degrade_check.py", "report", "--dir", d, "--cap", cap, "--no-reference", ok=False)
    assert p.returncode != 0 and "1 missing" in p.stderr
    bad.write_text("\n".join(lines) + "\n")
    m = d / "eos" / "gen_meta" / "gen_l1fullshuf-ep3_capt7_sample.json"
    mm = json.loads(m.read_text())
    m.write_text(json.dumps({**mm, "allow_eos": False}))
    p = run("scripts/23_degrade_check.py", "report", "--dir", d, "--cap", cap, "--no-reference", ok=False)
    assert p.returncode != 0 and "allow_eos=False" in p.stderr


def test_report_checks_caps_and_counts_stops(tmp_path):
    """Hand-made generations: a no-EOS file cut short is flagged; EOS stops land in the stop table."""
    cap = _caption_file(tmp_path, n=4)
    d = tmp_path / "dg"
    rows = [json.loads(x) for x in cap.open()]
    plan = sftdata.batch_plan([r["n_prompt"] for r in rows], 64, lambda n: sftdata.max_new_tokens_for("CAP", n))
    cap_len = plan[0][1]
    for sub, name, gen in (("noeos", "base", lambda i: sftdata.filler_ids(cap_len)),
                           ("noeos", "m-ep1", lambda i: sftdata.filler_ids(cap_len - 3 * (i == 0))),
                           ("eos", "m-ep1", lambda i: trip(0, 50, 60) * (i + 1) + [EOS] if i < 3 else
                            sftdata.filler_ids(cap_len))):
        recs = [{"id": r["id"], "sample": 0, "gen_ids": gen(i), "eos": EOS in gen(i)} for i, r in enumerate(rows)]
        (d / sub).mkdir(parents=True, exist_ok=True)
        write_jsonl(d / sub / f"gen_{name}_capt7_sample.jsonl", recs)
    p = run("scripts/23_degrade_check.py", "report", "--dir", d, "--cap", cap, "--no-reference", "--n-boot", "100",
            "--train-data")
    assert "CHECK noeos/m-ep1: 0 generations longer than their batch cap, 1 shorter without EOS" in p.stdout
    rep = (d / "degrade_check.md").read_text()
    stop = next(line for line in rep.splitlines() if line.startswith("| m-ep1 | 75.0 |"))
    assert "| 25.0 |" in stop  # one of four ran to the cap
    assert "3 with EOS" in rep

    # S5d: report and rows written elsewhere under a heading of its own; the default files stay as they are
    before = {f: (d / f).read_bytes() for f in ("degrade_check.md", "degrade_rows.tsv")}
    args = ("scripts/23_degrade_check.py", "report", "--dir", d, "--cap", cap, "--no-reference", "--n-boot", "100",
            "--train-data", "--models", "m-ep1", "--title", "S5d x")
    p = run(*args, "--out", d / "s5d.md", "--tsv", d / "rows_s5d.tsv")
    assert p.stdout.rstrip().endswith(f"wrote {d / 's5d.md'}, {d / 'rows_s5d.tsv'}")
    rep = (d / "s5d.md").read_text()
    assert rep.startswith("# S5d x\n") and "每条生成的明细在 `rows_s5d.tsv`。" in rep
    assert (d / "rows_s5d.tsv").read_bytes() == before["degrade_rows.tsv"]  # the same three generation files
    run(*args, "--out", tmp_path / "s5d_out.md", "--tsv", tmp_path / "rows_out.tsv")
    assert f"每条生成的明细在 `{(tmp_path / 'rows_out.tsv').resolve()}`。" in (tmp_path / "s5d_out.md").read_text()
    assert {f: (d / f).read_bytes() for f in before} == before


def test_ratio_table_shares():
    """Replay share of rows -> rows, token share, label-token share, steps of 64 (replay steps in brackets)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("degrade_check", ROOT / "scripts" / "23_degrade_check.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # the script's dataclasses look their module up there
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    sizes = [("a.jsonl", 600, 300_000, 60_000), ("b.jsonl", 300, 600_000, 120_000)]  # 900 rows, 0.9M tokens
    lines = mod.ratio_table(sizes, 2000, 1900, 5000, 64)
    row10 = next(x for x in lines if x.startswith("| 10% |"))
    # 10% of rows: 100 replay rows, 0.2M tokens (0.2 / 1.1 = 18.2%), labels 0.19M / (0.18M + 0.19M) = 51.4%
    cells = [c.strip() for c in row10.strip("|").split("|")]
    assert cells[1:6] == ["100", "1,000", "0.2M", "18.2%", "51.4%"]
    assert cells[7] == "16（2）" and cells[8] == "4 分"  # 1,000 rows / 64; 1.1M tokens / 5,000 per s
    assert next(x for x in lines if x.startswith("| 0% |")).split("|")[6].strip() == "0.0%"


@needs_tok
def test_captions_command(tmp_path):
    recs = [{"location": f"lmd_full/{c}/{c * 32}.mid", "caption": f"A piece number {i}.", "test_set": True,
             "tempo": 100 + i, "instrument_numbers_sorted": [i], "instrument_summary": ["Piano"]}
            for i, c in enumerate("0123456789")]
    recs.append({"location": "lmd_full/x/notpicked.mid", "caption": "Other.", "test_set": False})
    mc = write_jsonl(tmp_path / "train.json", recs)
    ids = tmp_path / "ids.txt"
    ids.write_text("".join(f"{c * 32}\n" for c in "0123456789"))
    outs = {}
    for n in (4, 8):
        out = tmp_path / f"cap_eval{n}.jsonl"
        p = run("scripts/23_degrade_check.py", "captions", "--n", n, "--ids", ids, "--midicaps", mc, "--out", out)
        assert f"{n} of 10 eval ids (seed 0)" in p.stdout
        outs[n] = [json.loads(x) for x in out.open()]
    small, big = outs[4], outs[8]
    assert {r["id"] for r in small} <= {r["id"] for r in big}  # 不够再加: the larger sample keeps the smaller one
    assert all(r["pick"] == {"n": 4, "seed": 0, "of": 10, "ids": "ids.txt"} for r in small)
    for r in big:
        sftdata.check_row(r)
        assert r["text"] == f"A piece number {r['meta']['tempo'] - 100}."
    out2 = tmp_path / "again.jsonl"
    run("scripts/23_degrade_check.py", "captions", "--n", 8, "--ids", ids, "--midicaps", mc, "--out", out2)
    assert hashlib.md5(out2.read_bytes()).digest() == hashlib.md5((tmp_path / "cap_eval8.jsonl").read_bytes()).digest()
    ids.write_text(ids.read_text() + "f" * 32 + "\n")  # an id MidiCaps does not have
    p = run("scripts/23_degrade_check.py", "captions", "--n", 11, "--ids", ids, "--midicaps", mc, "--out", out2,
            ok=False)
    assert p.returncode != 0 and "not in" in p.stderr


@needs_cap
def test_real_caption_file():
    rows = sftdata.load_rows(CAP, split="eval")
    assert len(rows) == 200 and {r["level"] for r in rows} == {"CAP"}
    eval_ids = set((ROOT / "data" / "raw" / "midillm_eval_lakh_ids.txt").read_text().split())
    assert {r["id"] for r in rows} == set(capeval.pick_ids(eval_ids, 200, 0))
    plan = sftdata.batch_plan([r["n_prompt"] for r in rows], 64, lambda n: sftdata.max_new_tokens_for("CAP", n))
    assert [c for _, c in plan] == [1917, 1944, 1953, 1974] and [len(i) for i, _ in plan] == [64, 64, 64, 8]


def test_sft_lora_refuses_prompt_only_rows(tmp_path):
    r = cap_row("a")
    r["split"] = "train"
    p = run("train/sft_lora.py", "--data", write_jsonl(tmp_path / "c.jsonl", [r]), "--run", tmp_path / "r",
            "--dry-run", "--no-eval", ok=False)
    assert p.returncode != 0 and "prompts without targets" in p.stderr


def test_degrade_sbatch_syntax():
    assert subprocess.run(["bash", "-n", str(ROOT / "train" / "jobs" / "degrade.sbatch")]).returncode == 0
