"""Tests for relabel/sftdata.py and the pure-Python parts of train/ (S1). Run: python -m pytest tests/ -q"""

import json
import random

import pytest
from anticipation import ops
from anticipation.vocab import CONTROL_OFFSET, DUR_OFFSET, NOTE_OFFSET, SEPARATOR

from relabel import sftdata
from relabel.sftfmt import BOS, EOS, IGNORE_INDEX, LLAMA_VOCAB_SIZE, MAX_LEN, MIDI_BOS, PAD, labels_for
from train.check_midillm import MIN_GAPS, rest_stats, rest_verdict, token_kind
from train.sft_lora import CKPT_FILES, compare_args, last_complete_checkpoint

V = LLAMA_VOCAB_SIZE


def make_row(rid, split="train", wq=0.95, n_prompt=4, n_target=3, level="L1"):
    prompt = [BOS] + [100 + i for i in range(n_prompt - 2)] + [MIDI_BOS]
    target = [V + i for i in range(n_target)] + [EOS]
    return {"id": rid, "lakh_id": rid[:3], "split": split, "level": level, "format": "bars", "n_bars": 1,
            "bpm": 120, "win_quant": wq, "n_notes": 1, "programs": [0], "input_ids": prompt + target,
            "n_prompt": n_prompt}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


@pytest.fixture
def sft_file(tmp_path):
    rows = [make_row("a", "train", 0.95), make_row("b", "train", 0.5), make_row("c", "val", 0.2),
            make_row("d", "train", None), make_row("e", "val", 0.99, n_prompt=6, n_target=9)]
    return write_rows(tmp_path / "x_v0.jsonl", rows)


# --------------------------------------------------------------------------- reading


def test_load_rows_filters(sft_file):
    ids = lambda rows: [r["id"] for r in rows]  # noqa: E731
    assert ids(sftdata.load_rows(sft_file)) == list("abcde")
    assert ids(sftdata.load_rows(sft_file, split="train")) == ["a", "b", "d"]
    assert ids(sftdata.load_rows(sft_file, split="val")) == ["c", "e"]
    assert ids(sftdata.load_rows(sft_file, min_win_quant=0.9)) == ["a", "e"]  # null win_quant dropped
    assert ids(sftdata.load_rows(sft_file, split="train", min_win_quant=0.5)) == ["a", "b"]
    assert ids(sftdata.load_rows(sft_file, ids={"b", "e", "zz"})) == ["b", "e"]
    assert ids(sftdata.load_rows(sft_file, split="train", limit=2)) == ["a", "b"]


@pytest.mark.parametrize("bad", [
    lambda r: r.update(input_ids=r["input_ids"][:-1]),                 # no EOS at the end
    lambda r: r["input_ids"].__setitem__(r["n_prompt"] - 1, 5),        # prompt does not end with MIDI_BOS
    lambda r: r.update(n_prompt=len(r["input_ids"])),                  # no target at all
    lambda r: r.update(input_ids=[BOS] * (MAX_LEN - 3) + [MIDI_BOS, V, V + 1, EOS], n_prompt=MAX_LEN - 2),  # too long
])
def test_load_rows_rejects_malformed(tmp_path, bad):
    r = make_row("a")
    bad(r)
    with pytest.raises(ValueError):
        sftdata.load_rows(write_rows(tmp_path / "bad.jsonl", [r]))


def test_load_rows_rejects_duplicate_ids(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        sftdata.load_rows(write_rows(tmp_path / "dup.jsonl", [make_row("a"), make_row("a", "val")]))


def test_read_ids(tmp_path, sft_file):
    assert sftdata.read_ids(sft_file) == set("abcde")
    p = tmp_path / "ids.txt"
    p.write_text("a\n\n  b  # comment\n# only a comment\nc\n")
    assert sftdata.read_ids(p) == {"a", "b", "c"}
    (tmp_path / "empty.txt").write_text("# nothing\n")
    with pytest.raises(ValueError):
        sftdata.read_ids(tmp_path / "empty.txt")


# --------------------------------------------------------------------------- batches


def test_pad_right_labels_mask_padding():
    ex = [{"input_ids": make_row("a")["input_ids"], "n_prompt": 4},
          {"input_ids": make_row("e", n_prompt=6, n_target=9)["input_ids"], "n_prompt": 6}]
    b = sftdata.pad_right(ex)
    width = len(b["input_ids"][0])
    assert width == 16 and all(len(v) == width for k in b for v in b[k])  # 16 = longest (16) rounded up to 8
    for e, ids, mask, lab in zip(ex, b["input_ids"], b["attention_mask"], b["labels"]):
        n = len(e["input_ids"])
        assert ids[:n] == e["input_ids"] and set(ids[n:]) <= {PAD}
        assert mask == [1] * n + [0] * (width - n)
        assert lab == labels_for(e["input_ids"], e["n_prompt"]) + [IGNORE_INDEX] * (width - n)
        assert sum(x != IGNORE_INDEX for x in lab) == n - e["n_prompt"]  # MIDI tokens + EOS
        assert lab[e["n_prompt"] - 1] == IGNORE_INDEX and lab[n - 1] == EOS
    assert len(sftdata.pad_right(ex[:1], multiple_of=1)["input_ids"][0]) == 8
    assert len(sftdata.pad_right(ex[:1], multiple_of=8)["input_ids"][0]) == 8
    with pytest.raises(ValueError):
        sftdata.pad_right([])


def test_pad_left():
    ids, mask = sftdata.pad_left([[1, 2, 3], [4], [5, 6]])
    assert ids == [[1, 2, 3], [PAD, PAD, 4], [PAD, 5, 6]]
    assert mask == [[1, 1, 1], [0, 0, 1], [0, 1, 1]]


def test_split_generation():
    gen = [V + 1, V + 2, V + 3]
    assert sftdata.split_generation(gen + [EOS, PAD, PAD]) == (gen + [EOS], True)
    assert sftdata.split_generation(gen + [EOS]) == (gen + [EOS], True)
    assert sftdata.split_generation(gen) == (gen, False)
    assert sftdata.split_generation([EOS, PAD]) == ([EOS], True)
    with pytest.raises(ValueError):
        sftdata.split_generation(gen + [PAD])          # PAD without EOS
    with pytest.raises(ValueError):
        sftdata.split_generation(gen + [EOS, V + 1])   # tokens after EOS that are not padding


def test_allowed_ids_match_original():
    a = sftdata.allowed_ids()
    assert len(a) == 55_026 + 1 and a[0] == V and a[-2] == V + 55_025 and a[-1] == EOS
    s = set(a)
    assert MIDI_BOS not in s and PAD not in s and BOS not in s and V + 55_027 not in s
    assert V + SEPARATOR in s and V + CONTROL_OFFSET in s  # the original also allows anticipated controls
    assert EOS not in set(sftdata.allowed_ids(eos=False))


def test_max_new_tokens_for():
    assert sftdata.max_new_tokens_for("L1", 420) == 300
    assert sftdata.max_new_tokens_for("L1", 1_900) == 147  # never past 2048 in total (148 left -> 49 triplets)
    assert sftdata.max_new_tokens_for("MT", 1_519) == 528  # 529 left -> whole triplets (S1: MT baseline bad_triplet)
    assert sftdata.max_new_tokens_for("MT", 1_520) == 528 and sftdata.max_new_tokens_for("MT", 1_521) == 525
    assert all(sftdata.max_new_tokens_for(lv, p) % 3 == 0 for lv in ("L1", "MT") for p in range(60, 2_046))
    for p in (MAX_LEN, MAX_LEN - 2):  # no room for one triplet
        with pytest.raises(ValueError):
            sftdata.max_new_tokens_for("MT", p)


def test_length_batches_and_micro_batch():
    assert sftdata.length_batches([3, 9, 5, 9, 1], 2) == [[1, 3], [2, 0], [4]]
    assert [sftdata.micro_batch_for(n) for n in (561, 625, 626, 1_250, 1_251, 1_699, 1_990)] == [16, 16, 8, 8, 4, 4, 4]
    assert sftdata.micro_batch_for(20_000) == 1
    assert sftdata.steps_per_epoch(14_312, 16, 4) == 224  # 895 micro-batches -> 224 updates (last one partial)
    assert sftdata.steps_per_epoch(9_098, 16, 4) == 143
    assert sftdata.steps_per_epoch(10, 16, 4) == 1


def test_shuffled_length_batches():
    rng = random.Random(1)
    lengths = [rng.randint(100, 568) for _ in range(14_312)]  # l1_full: 14,312 rows, 64 per step
    bs = sftdata.shuffled_length_batches(lengths, 64, seed=0)
    assert sorted(i for b in bs for i in b) == list(range(14_312))  # every row once
    assert len(bs) == sftdata.steps_per_epoch(14_312, 16, 4) == 224
    assert {len(b) for b in bs[:-1]} == {64} and len(bs[-1]) == 14_312 % 64  # the short batch is the last step
    assert lengths[bs[0][0]] == max(lengths[i] for b in bs[:-1] for i in b)  # longest full batch first
    # the batches of transformers' grouping (shuffle, megabatches of 50 x 64 sorted longest first), reordered only
    order = list(range(14_312))
    random.Random(0).shuffle(order)
    groups = [sorted(order[i:i + 3200], key=lambda j: (-lengths[j], j)) for i in range(0, 14_312, 3200)]
    assert sorted(bs) == sorted(g[k:k + 64] for g in groups for k in range(0, len(g), 64))
    pad = sum(len(b) * max(lengths[i] for i in b) - sum(lengths[i] for i in b) for b in bs) / sum(lengths)
    assert pad < 0.02  # similar lengths per batch (random batches: ~65% padding here)
    # no long -> short drift: in the old order the first 10 of every 50 steps held the longest batches
    top = [max(lengths[i] for i in b) for b in bs]
    first = [x for s in range(0, 200, 50) for x in top[s + 1:s + 10]]
    last = [x for s in range(0, 200, 50) for x in top[s + 40:s + 50]]
    assert abs(sum(first) / len(first) - sum(last) / len(last)) < 100  # sorted: ~370 apart
    assert sftdata.shuffled_length_batches(lengths, 64, seed=0) == bs  # a function of the seed (exact resume)
    assert sftdata.shuffled_length_batches(lengths, 64, seed=1) != bs  # the next epoch: seed + 1
    assert sftdata.shuffled_length_batches([], 4, seed=0) == []
    assert sftdata.shuffled_length_batches([5, 3], 4, seed=0) == [[0, 1]]  # one short batch only
    small_len = [1, 9, 5, 7, 3]
    small = sftdata.shuffled_length_batches(small_len, 2, seed=3, mega=1)
    assert [len(b) for b in small] == [2, 2, 1]
    assert all(small_len[b[0]] >= small_len[b[-1]] for b in small)  # longest first inside a batch
    assert small_len[small[0][0]] > small_len[small[1][0]]  # the full batch with the longest row first
    with pytest.raises(ValueError):
        sftdata.shuffled_length_batches([1], 0, seed=0)


def test_names():
    assert [sftdata.data_tag(f"data/sft/{n}.jsonl") for n in ("l1_v0", "mt_v0", "l1_mido_v0", "mt_mido_v0")] == \
        ["l1", "mt", "l1mido", "mtmido"]
    assert sftdata.gen_filename("ep3", "l1", "sample") == "gen_ep3_l1_sample.jsonl"
    with pytest.raises(ValueError):
        sftdata.gen_filename("my_ckpt", "l1", "greedy")
    assert sftdata.ckpt_label({"epoch": 1.0, "global_step": 224}) == "ep1"
    assert sftdata.ckpt_label({"epoch": 3.0, "global_step": 672}) == "ep3"
    assert sftdata.ckpt_label({"epoch": 0.0894, "global_step": 20}) == "step20"
    assert sftdata.ckpt_label({"epoch": 1.5, "global_step": 336}) == "step336"


def test_write_jsonl_roundtrip(tmp_path):
    recs = [{"id": "x", "sample": 0, "gen_ids": [1, 2], "eos": False}, {"id": "y", "sample": 1, "gen_ids": [], "eos": True}]
    p = tmp_path / "sub" / "g.jsonl"
    assert sftdata.write_jsonl(p, recs) == 2
    assert [json.loads(line) for line in p.read_text().splitlines()] == recs
    assert not (tmp_path / "sub" / "g.jsonl.tmp").exists()


# --------------------------------------------------------------------------- resuming (train/sft_lora.py)


def test_last_complete_checkpoint(tmp_path):
    assert last_complete_checkpoint(tmp_path / "missing") == (None, [])
    for step, files in ((10, CKPT_FILES), (20, CKPT_FILES), (100, CKPT_FILES[:2]), (9, CKPT_FILES)):
        d = tmp_path / f"checkpoint-{step}"
        d.mkdir()
        for f in files:
            (d / f).write_text("x")
    (tmp_path / "checkpoint-x").mkdir()
    (tmp_path / "runs").mkdir()
    # checkpoint-100 was cut off while saving (no trainer_state.json): the newest complete one is 20, not 9 or 100
    assert last_complete_checkpoint(tmp_path) == (str(tmp_path / "checkpoint-20"), ["checkpoint-100"])


def test_compare_args_ignores_resume_free_keys():
    saved = {"data": "d", "lr": 2e-4, "stop_after": 10, "logging_steps": 1, "run": "runs/a"}
    assert compare_args(saved, {**saved, "stop_after": 0, "logging_steps": 10, "run": "runs/b"}) == []
    assert compare_args(saved, {**saved, "lr": 1e-4}) == ["lr: 0.0002 -> 0.0001"]
    # a run from before --batch-order (S1/S2, sorted batches) is not resumed with the new default
    assert compare_args(saved, {**saved, "batch_order": "shuffled"}) == ["batch_order: None -> 'shuffled'"]


# --------------------------------------------------------------------------- REST statistics (train/check_midillm.py)


def _events(times, pitch=60):
    return [x for t in times for x in (t, DUR_OFFSET + 20, NOTE_OFFSET + pitch)]


def test_rest_stats_padded_vs_plain():
    plain = _events([0, 50, 300, 320])                 # a 2.5 s gap between the onsets at 0.5 s and 3.0 s
    padded = ops.pad(plain)                            # AMT padding: REST at 1.5 s and 2.5 s
    p = rest_stats([[V + x for x in padded] + [EOS]])
    assert (p["rest_triplets"], p["seqs_with_rest"], p["note_gaps"], p["note_gaps_with_rest"], p["triplet_gaps"]) == \
        (2, 1, 1, 1, 0)
    assert p["kinds"]["rest"] == 2 and p["kinds"]["eos"] == 1 and p["triplets"] == 6
    assert rest_verdict(p).startswith("inconclusive")              # 1 gap: too few for a verdict
    q = rest_stats([[V + x for x in plain]])
    assert (q["rest_triplets"], q["note_gaps"], q["note_gaps_with_rest"], q["triplet_gaps"]) == (0, 1, 0, 1)
    assert q["max_triplet_gap_s"] == 2.5
    assert rest_verdict(q).startswith("inconclusive")
    pad_ids, plain_ids = [V + x for x in padded], [V + x for x in plain]  # 1 onset gap > 1 s each
    assert rest_verdict(rest_stats([pad_ids] * MIN_GAPS)).startswith("REST padding learned")
    assert rest_verdict(rest_stats([pad_ids] * (MIN_GAPS - 1))).startswith("inconclusive")
    assert rest_verdict(rest_stats([plain_ids] * MIN_GAPS)).startswith("no REST padding")
    assert rest_verdict(rest_stats([pad_ids] * MIN_GAPS + [plain_ids] * MIN_GAPS)).startswith("mixed")
    assert rest_verdict(rest_stats([[V + x for x in _events([0, 10, 20])]])).startswith("inconclusive")


def test_rest_stats_kinds_and_eos_cut():
    ids = [V + x for x in _events([0, 40])] + [V + CONTROL_OFFSET, V + SEPARATOR, V + 55_026, 500, EOS, V + 5, V + 6]
    s = rest_stats([ids])
    assert s["kinds"] == {"time": 2, "dur": 2, "note": 2, "rest": 0, "control": 1, "separator": 1, "special": 1,
                          "text": 1, "eos": 1}
    assert s["tokens"] == 11 and s["triplets"] == 2  # the two ids after EOS are ignored
    assert [token_kind(x) for x in (EOS, 7, V, V + DUR_OFFSET, V + NOTE_OFFSET)] == ["eos", "text", "time", "dur", "note"]
