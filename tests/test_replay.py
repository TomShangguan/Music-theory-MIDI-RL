"""S5c replay rows: relabel/capeval (relativize, cut_reference, replay_target, replay_row), the REPLAY check in
relabel/sftdata.check_row, and scripts/25_build_replay.py (the independent mido reader, the row check against it, and the
whole build on a small fake MidiCaps). Run: python -m pytest tests/ -q"""

import hashlib
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import mido
import pandas as pd
import pytest
from anticipation import config as acfg
from anticipation import vocab as av
from anticipation.convert import midi_to_events

from relabel import capeval, sftdata
from relabel.sftfmt import BOS, EOS, LLAMA_VOCAB_SIZE, MAX_LEN, MIDI_BOS, midi_ids
from relabel.tokens import find_tokenizer

ROOT = Path(__file__).resolve().parents[1]
V = LLAMA_VOCAB_SIZE
R20 = ROOT / "data" / "sft" / "replay_r20.jsonl"
R10 = ROOT / "data" / "sft" / "replay_r10.jsonl"
needs_tok = pytest.mark.skipif(find_tokenizer() is None, reason="Llama 3.2 tokenizer.json not in the HF cache")
needs_replay = pytest.mark.skipif(not (R20.exists() and R10.exists()), reason="data/sft/replay_r*.jsonl not built (S5c)")


def load_script():
    spec = importlib.util.spec_from_file_location("build_replay", ROOT / "scripts" / "25_build_replay.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def trip(t, d, note):  # one (time, duration, note) triplet as MIDI-LLM ids; times in 10 ms
    return [V + av.TIME_OFFSET + t, V + av.DUR_OFFSET + d, V + av.NOTE_OFFSET + note]


def rest(t):
    return [V + av.TIME_OFFSET + t, V + av.DUR_OFFSET, V + av.REST]


def replay_like(target, n_prompt=5, level="REPLAY"):
    prompt = [BOS] + list(range(100, 100 + n_prompt - 2)) + [MIDI_BOS]
    return {"id": "a", "lakh_id": "a", "split": "train", "level": level, "input_ids": prompt + list(target),
            "n_prompt": n_prompt}


def write_midi(path, notes, tempos=((0, 500_000),), programs=None, tpb=480, unclosed=()):
    """Type-1 file: track 0 tempo map [(tick, tempo)], one track per channel; notes = (start_s at 120 BPM before any
    tempo change -> given in ticks here), i.e. (start_tick, dur_tick, pitch, channel); ``unclosed`` (tick, pitch, ch)."""
    mid = mido.MidiFile(type=1, ticks_per_beat=tpb)
    t0 = mido.MidiTrack()
    mid.tracks.append(t0)
    last = 0
    for tick, tempo in tempos:
        t0.append(mido.MetaMessage("set_tempo", tempo=tempo, time=tick - last))
        last = tick
    by_ch = {}
    for s, d, p, ch in notes:
        by_ch.setdefault(ch, []).append((s, 1, p))
        by_ch.setdefault(ch, []).append((s + d, 0, p))
    for tick, p, ch in unclosed:
        by_ch.setdefault(ch, []).append((tick, 1, p))
    for ch in sorted(by_ch):
        tr = mido.MidiTrack()
        mid.tracks.append(tr)
        if programs and ch in programs:
            tr.append(mido.Message("program_change", channel=ch, program=programs[ch], time=0))
        last = 0
        for tick, on, p in sorted(by_ch[ch], key=lambda e: (e[0], e[1])):  # offs before ons at the same tick
            tr.append(mido.Message("note_on" if on else "note_off", channel=ch, note=p, velocity=80 if on else 0,
                                   time=tick - last))
            last = tick
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(path)
    return path


SEC = 960  # ticks per second at 120 BPM, 480 tpb


# --------------------------------------------------------------------------- sftdata: REPLAY rows


def test_block_constants_match_anticipation():
    assert av.TIME_OFFSET == 0 and sftdata._TIME_END == av.DUR_OFFSET == acfg.MAX_TIME
    assert sftdata._DUR_END == av.NOTE_OFFSET == av.DUR_OFFSET + acfg.MAX_DUR
    assert sftdata._REST == av.REST == av.NOTE_OFFSET + av.MAX_NOTE
    assert capeval.REPLAY_LEVEL in sftdata.NO_EOS_LEVELS and not sftdata.NO_EOS_LEVELS & sftdata.PROMPT_ONLY_LEVELS


def test_check_row_replay_rules():
    good = trip(0, 50, 60) + rest(100) + trip(150, 20, 128 * 128 + 36) + trip(150, 10, 64)
    sftdata.check_row(replay_like(good))
    assert sftdata.triplet_problem(good) is None
    bad_targets = {
        "eos": good + [EOS],
        "partial": good[:-1],
        "swapped": good[:3] + [good[4], good[3], good[5]] + good[6:],
        "back": trip(200, 10, 60) + trip(100, 10, 60),
        "control": good[:-3] + [V + av.ATIME_OFFSET, V + av.ADUR_OFFSET + 1, V + av.ANOTE_OFFSET + 60],
        "separator": good + [V + av.SEPARATOR] * 3,
        "empty": [],
    }
    for name, t in bad_targets.items():
        with pytest.raises(ValueError):
            sftdata.check_row(replay_like(t))
    no_bos = replay_like(good)
    no_bos["input_ids"][0] = 7
    wrong_end = replay_like(good)
    wrong_end["input_ids"][wrong_end["n_prompt"] - 1] = 9
    too_long = replay_like(trip(0, 1, 60) * ((MAX_LEN - 4) // 3 + 1))
    eos_in_prompt = replay_like(good)
    eos_in_prompt["input_ids"][1] = EOS
    for r in (no_bos, wrong_end, too_long, eos_in_prompt):
        with pytest.raises(ValueError):
            sftdata.check_row(r)
    sftdata.check_row(replay_like(trip(0, 1, 60) * ((MAX_LEN - 5) // 3)))  # up to 2048 is fine
    with pytest.raises(ValueError):  # an L1 row still needs its EOS
        sftdata.check_row(replay_like(good, level="L1"))
    sftdata.check_row(replay_like(good + [EOS], level="L1"))


def test_load_rows_reads_replay_rows(tmp_path):
    rows = []
    for i, split in enumerate(["train", "train", "val"]):
        r = replay_like(trip(0, 10, 60 + i))
        r.update(id=f"x{i}", lakh_id=f"x{i}", split=split, win_quant=None)
        rows.append(r)
    p = tmp_path / "replay.jsonl"
    sftdata.write_jsonl(p, rows)
    assert [r["id"] for r in sftdata.load_rows(p, split="train")] == ["x0", "x1"]
    assert [r["id"] for r in sftdata.load_rows(p, split="val")] == ["x2"]
    pad = sftdata.pad_right(sftdata.load_rows(p))
    assert pad["labels"][0][:5] == [-100] * 5 and pad["labels"][0][5:8] == trip(0, 10, 60)  # MIDI counts, no EOS


# --------------------------------------------------------------------------- capeval: relativize, replay rows


def test_relativize_shifts_to_the_first_triplet():
    ids = rest(100) + trip(250, 10, 60) + rest(350) + trip(420, 5, 62)
    out = capeval.relativize(ids)
    assert out == rest(0) + trip(150, 10, 60) + rest(250) + trip(320, 5, 62)
    assert capeval.relativize(trip(0, 5, 60)) == trip(0, 5, 60) and capeval.relativize([]) == []
    assert capeval.relativize(trip(37, 5, 60) + trip(40, 5, 61)) == trip(0, 5, 60) + trip(3, 5, 61)
    with pytest.raises(ValueError):
        capeval.relativize(ids[:-1])


def test_replay_target_cuts_and_shift(tmp_path):
    # first note at 2.5 s (REST at 1 s, 2 s), a 3 s gap later, notes around 100 s
    starts = [2.5, 3, 7, 99.5, 100.6, 102]
    p = write_midi(tmp_path / "a.mid", [(int(s * SEC), SEC // 2, 50 + k, 0) for k, s in enumerate(starts)])
    events = midi_ids(p, pad_rest=True)
    tgt, info = capeval.replay_target(events, 2000, relative=True)
    assert info == {"cut": "100s", "shift": 100, "file_tokens": len(events)}
    assert tgt[:3] == rest(0) and tgt[3:6] == rest(100) and tgt[6:9] == trip(150, 50, 50)
    notes = capeval.parse(tgt).notes
    assert [n[0] for n in notes] == [150, 200, 600, 9850, 9960]  # 100.6 s file time = 99.6 s here: kept; 102 s cut
    flat, finfo = capeval.replay_target(events, 2000, relative=False)
    assert flat == capeval.reference_ids(p, 2000) and finfo["shift"] == 0 and finfo["cut"] == "100s"
    assert len(capeval.parse(flat).notes) == 4  # in file time the note at 100.6 s is past the end
    small, sinfo = capeval.replay_target(events, 10, relative=True)
    assert len(small) == 9 and sinfo["cut"] == "budget"
    q = write_midi(tmp_path / "b.mid", [(int(0.4 * SEC), SEC, 60, 0), (SEC, SEC, 62, 0)])
    tq, iq = capeval.replay_target(midi_ids(q, pad_rest=True), 2000)
    assert iq["cut"] == "end" and iq["shift"] == 40 and tq == trip(0, 100, 60) + trip(60, 100, 62)


def test_replay_row_fields():
    rec = {"location": "lmd_full/a/abc.mid", "caption": "Drums and piano.", "test_set": False, "tempo": 100,
           "instrument_numbers_sorted": [0, 128], "duration": 30, "all_chords": ["C"]}
    target = rest(0) + trip(80, 10, 128 * 128 + 36) + trip(80, 50, 60)
    prompt = [BOS, 11, 12, MIDI_BOS]
    r = capeval.replay_row(rec, prompt, target, {"cut": "end", "shift": 100, "file_tokens": 9}, "val",
                           {"seed": 0, "pool": "train", "rank": 3})
    assert r["id"] == r["lakh_id"] == "abc" and r["level"] == "REPLAY" and r["split"] == "val"
    assert r["n_notes"] == 2 and r["programs"] == [0, 128] and r["n_prompt"] == 4
    assert r["input_ids"] == prompt + target and EOS not in r["input_ids"]
    assert r["replay"] == {"cut": "end", "shift": 100, "file_tokens": 9, "n_rest": 1, "last_time": 80}
    assert r["meta"]["test_set"] is False and "all_chords" not in r["meta"] and r["text"] == rec["caption"]
    sftdata.check_row(r)
    for bad in (target + [EOS], trip(50, 1, 60) + trip(10, 1, 60), target[:-1]):
        with pytest.raises(ValueError):
            capeval.replay_row(rec, prompt, bad, {}, "train")


# --------------------------------------------------------------------------- the script's independent checks


def test_mido_reader_agrees_with_anticipation(tmp_path):
    mod = load_script()
    notes = [(0, SEC // 4, 60, 0), (SEC // 3, SEC, 64, 0), (SEC // 3, SEC // 2, 36, 9),  # drums on channel 10
             (2 * SEC, 12 * SEC, 48, 1),  # longer than 10 s: clipped to 9.99 s
             (5 * SEC, SEC, 70, 2), (5 * SEC + 100, 3 * SEC, 70, 2),  # overlapping same pitch
             (7 * SEC + 7, SEC // 7, 72, 0)]
    p = write_midi(tmp_path / "m.mid", notes, tempos=((0, 500_000), (3 * SEC, 400_000), (6 * SEC, 650_000)),
                   programs={0: 5, 1: 33, 2: 81}, unclosed=((4 * SEC, 77, 0),))
    ev = midi_to_events(str(p))
    ant = [(ev[k] - av.TIME_OFFSET, ev[k + 1] - av.DUR_OFFSET, (ev[k + 2] - av.NOTE_OFFSET) % 128,
            (ev[k + 2] - av.NOTE_OFFSET) // 128) for k in range(0, len(ev), 3)]
    ours = mod.mido_notes(p)
    assert len(ours) == len(ant) == len(notes) + 1
    for a, b in zip(ours, ant):
        assert a[2:] == b[2:] and abs(a[0] - b[0]) <= 1 and abs(a[1] - b[1]) <= 1, (a, b)
    assert any(n[1] == 999 for n in ours) and any(n[1] == 25 and n[2] == 77 for n in ours)  # clipped / unclosed
    assert any(n[3] == 128 for n in ours) and {n[3] for n in ours} >= {5, 33, 81}


def test_check_against_mido_catches_changes(tmp_path):
    mod = load_script()
    p = write_midi(tmp_path / "lmd_full" / "c" / "c.mid",
                   [(int(s * SEC), SEC // 3, 55 + k, 0) for k, s in enumerate([1.7, 2, 4.5, 4.5, 9])])
    budget = 2000
    tgt, info = capeval.replay_target(midi_ids(p, pad_rest=True), budget)
    rec = {"location": "lmd_full/c/c.mid", "caption": "x"}
    row = capeval.replay_row(rec, [BOS, 5, MIDI_BOS], tgt, info, "train")
    assert mod.check_against_mido(row, tmp_path, True)[0] is None
    n = row["n_prompt"]

    def changed(k, delta):
        r = json.loads(json.dumps(row))
        r["input_ids"][n + k] += delta
        return mod.check_against_mido(r, tmp_path, True)[0]

    note_k = [k for k in range(0, len(tgt), 3) if tgt[k + 2] != V + av.REST]
    assert tgt[:3] == rest(0) and len(note_k) == 5  # first note at 1.7 s: a REST at 1 s, shifted to 0
    assert "pitch" in changed(note_k[0] + 2, 1)  # another pitch
    assert "note 0" in changed(note_k[0], 2)  # the first note 20 ms late
    assert "REST" in changed(note_k[1], 2)  # a note 20 ms late moves the REST that should follow it
    assert "note 0" in changed(note_k[0] + 1, 3)  # a duration 30 ms longer
    assert changed(note_k[0], 1) is None  # 10 ms is within the tolerance (no REST depends on this note)
    r = json.loads(json.dumps(row))
    r["input_ids"] = r["input_ids"][:n] + r["input_ids"][n + 3:]  # drop the leading REST
    assert mod.check_against_mido(r, tmp_path, True)[0] is not None
    r = json.loads(json.dumps(row))
    r["replay"]["shift"] = 0
    assert mod.check_against_mido(r, tmp_path, True)[0] is not None


# --------------------------------------------------------------------------- the build on a fake MidiCaps


def fake_midicaps(tmp_path, n_train=24, n_test=10):
    """train.json + MIDI files: test_set False / True files, one without notes, one corrupt, one missing."""
    rng = random.Random(1)
    recs = []
    for i in range(n_train + n_test):
        lakh = hashlib.md5(f"f{i}".encode()).hexdigest()
        loc = f"lmd_full/{lakh[0]}/{lakh}.mid"
        recs.append({"location": loc, "caption": f"A piece number {i} with drums.", "test_set": i >= n_train,
                     "tempo": 120, "duration": 20, "time_signature": "4/4", "instrument_numbers_sorted": [0, 128],
                     "genre": ["pop"], "all_chords": ["C"]})
        path = tmp_path / "midi" / loc
        if i == 3:
            write_midi(path, [])  # no notes
        elif i == 5:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"MThd garbage")  # corrupt
        elif i == 7:
            pass  # missing
        else:
            notes = [(int((0.3 * k + rng.random()) * SEC), SEC // 4, 40 + (k * 7) % 40, 9 if k % 4 == 0 else 0)
                     for k in range(12 + i)]
            write_midi(path, notes)
    mc = tmp_path / "train.json"
    mc.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    ids = [Path(r["location"]).stem for r in recs]
    return mc, ids, recs


@needs_tok
def test_build_on_fake_midicaps(tmp_path):
    mc, ids, recs = fake_midicaps(tmp_path)
    excl_txt = tmp_path / "excl.txt"
    excl_txt.write_text(f"{ids[0]}\n# a comment\n{ids[1]}\n")
    excl_pq = tmp_path / "excl.parquet"
    pd.DataFrame({"lakh_id": [ids[2]]}).to_parquet(excl_pq)
    evalf = tmp_path / "eval.txt"
    evalf.write_text(f"{ids[30]}\n{ids[31]}\n")
    none = tmp_path / "none"  # no other token files, S5b rows or L1 / MT data here

    def run(out, *extra):
        # 24 train files - 3 excluded = 21, of which 3 cannot be used (no notes, corrupt, missing): 18 usable =
        # 4 val + 14 train, so every file is looked at
        return subprocess.run([sys.executable, str(ROOT / "scripts" / "25_build_replay.py"), "--midicaps", str(mc),
                               "--midi-root", str(tmp_path / "midi"), "--out-dir", str(out), "--workers", "2",
                               "--exclude", str(excl_txt), str(excl_pq), "--eval-ids", str(evalf),
                               "--check-sft-dir", str(none), "--cap", str(none), "--base-gen", str(none),
                               "--index", str(none),
                               "--n-train", "14", "--n-small", "5", "--n-val", "4", "--check-mido", "5", *extra,
                               "--train-data"], cwd=ROOT, capture_output=True, text=True)

    p = run(tmp_path / "out")
    assert p.returncode == 0, p.stdout + p.stderr
    assert len(p.stdout.splitlines()) <= 30
    r20 = (tmp_path / "out" / "replay_r20.jsonl").read_bytes().splitlines(keepends=True)
    r10 = (tmp_path / "out" / "replay_r10.jsonl").read_bytes().splitlines(keepends=True)
    rows = [json.loads(x) for x in r20]
    assert len(r20) == 18 and [r["split"] for r in rows] == ["train"] * 14 + ["val"] * 4
    assert r10 == r20[:5] + r20[14:]
    test_ids = {i for i, r in zip(ids, recs) if r["test_set"]}
    used = {r["lakh_id"] for r in rows}
    assert len(used) == 18 and not used & ({ids[0], ids[1], ids[2], ids[3], ids[5], ids[7]} | test_ids)
    for r in rows:
        sftdata.check_row(r)
        assert r["level"] == "REPLAY" and EOS not in r["input_ids"]
        assert r["input_ids"][r["n_prompt"]] == V  # relativized: the first triplet is at time 0
        assert r["pick"]["pool"] == "train" and r["meta"]["test_set"] is False
    summary = (tmp_path / "out" / "summary_replay.md").read_text()
    assert "no_notes 1" in summary and "missing 1" in summary and "error:" in summary
    assert "抽 5 行（train 4、val 1" in summary
    q = run(tmp_path / "out2")  # the same run again: the same bytes
    assert q.returncode == 0, q.stdout + q.stderr
    for name in ("replay_r20.jsonl", "replay_r10.jsonl", "summary_replay.md"):
        assert (tmp_path / "out" / name).read_bytes() == (tmp_path / "out2" / name).read_bytes(), name
    # val from MidiCaps test_set (minus the eval ids); file time = capeval.reference_ids
    t = run(tmp_path / "out3", "--val-from", "test", "--time-origin", "file")
    assert t.returncode == 0, t.stdout + t.stderr
    rows3 = [json.loads(x) for x in (tmp_path / "out3" / "replay_r20.jsonl").open()]
    val3 = [r for r in rows3 if r["split"] == "val"]
    assert {r["lakh_id"] for r in val3} <= test_ids - {ids[30], ids[31]} and all(r["meta"]["test_set"] for r in val3)
    for r in rows3:
        tgt = r["input_ids"][r["n_prompt"]:]
        assert tgt == capeval.reference_ids(tmp_path / "midi" / r["location"], MAX_LEN - r["n_prompt"])
    short = run(tmp_path / "out4", "--n-train", "40")  # more than there are usable files: exit 1, nothing written
    assert short.returncode != 0 and "only" in short.stderr and not (tmp_path / "out4").exists()


# --------------------------------------------------------------------------- the real files


@needs_replay
def test_real_replay_files():
    r20 = R20.read_bytes().splitlines(keepends=True)
    r10 = R10.read_bytes().splitlines(keepends=True)
    assert len(r20) == 6_636 + 200 and r10 == r20[:2_949] + r20[6_636:]
    train = sftdata.load_rows(R20, split="train")
    val = sftdata.load_rows(R20, split="val")
    assert len(train) == 6_636 and len(val) == 200 and {r["level"] for r in train + val} == {"REPLAY"}
    used = {r["lakh_id"] for r in train} | {r["lakh_id"] for r in val}
    assert not {r["lakh_id"] for r in train} & {r["lakh_id"] for r in val}
    banned = set((ROOT / "data" / "raw" / "midillm_eval_lakh_ids.txt").read_text().split())
    for name in ("windows_l1_files", "windows_mt_files", "windows_l1_files_test", "windows_mt_files_test"):
        banned |= set(pd.read_parquet(ROOT / "data" / "index" / f"{name}.parquet").lakh_id)
    assert len(banned) == 5_000 + 100 + 896 and not used & banned
    assert all(r["input_ids"][r["n_prompt"]] - V == 0 for r in train + val)  # every row starts at time 0
    assert all(not r["meta"]["test_set"] for r in train + val)
