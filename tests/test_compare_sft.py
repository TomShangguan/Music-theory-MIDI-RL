"""scripts/22_compare_sft.py (S2-S4 comparison tables): --ids-from (S4 shared ids), --pair-by steps (S4: runs of
different lengths), the train-log readers added in S3 (loss_rhythm, train_info) and the .mid export
(write_events_mid). Run: python -m pytest tests/ -q"""

import importlib.util
import json
import re
from pathlib import Path

import mido
import numpy as np
import pytest

from relabel.sftfmt import midi_ids

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("compare_sft", ROOT / "scripts" / "22_compare_sft.py")
C = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(C)

MT = ROOT / "data" / "sft" / "mt_v0_rest.jsonl"
MT_TEXTS = ROOT / "data" / "out" / "mt_v0.jsonl"
needs_mt = pytest.mark.skipif(not (MT.exists() and MT_TEXTS.exists() and (ROOT / "data" / "windows" / "mt").exists()),
                              reason="data/sft/mt_v0_rest.jsonl, data/out/mt_v0.jsonl or data/windows/mt/ missing "
                                     "(S0, T12)")


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


# --------------------------------------------------------------------------- --ids-from


def test_select_ids():
    val = {"d", "a", "c", "b"}
    assert C.select_ids(val) == val
    assert C.select_ids(val, {"b", "d", "not_a_val_id"}) == {"b", "d"}
    assert C.select_ids(val, limit=2) == {"a", "b"}
    assert C.select_ids(val, {"b", "c", "d"}, limit=2) == {"b", "c"}  # limit after the filter, sorted
    assert C.select_ids(val, {"x"}) == set()


@pytest.fixture(scope="module")
def tiny_mt(tmp_path_factory):
    """A 6-window MT val set (real rows of mt_v0_rest.jsonl) + 2 train rows, its texts, and an id file with 3 of the
    6 val ids (+ one that is not a val id)."""
    d = tmp_path_factory.mktemp("tiny_mt")
    val, train = [], []
    with MT.open(encoding="utf-8") as fh:
        for line in fh:
            if '"split":"val"' in line and len(val) < 6:
                val.append(json.loads(line))
            elif '"split":"train"' in line and len(train) < 2:
                train.append(json.loads(line))
            if len(val) == 6 and len(train) == 2:
                break
    want = {r["id"] for r in val}
    texts = []
    with MT_TEXTS.open(encoding="utf-8") as fh:
        for line in fh:
            if any(i in line[:120] for i in want):
                t = json.loads(line)
                if t["id"] in want:
                    texts.append(t)
    assert len(val) == 6 and len(texts) == 6
    write_jsonl(d / "tiny.jsonl", train + val)
    write_jsonl(d / "texts.jsonl", texts)
    keep = sorted(want)[:3]
    (d / "ids.txt").write_text("\n".join(keep + ["not_a_val_id"]) + "\n")
    return {"dir": d, "val": {r["id"]: r for r in val}, "keep": keep}


def make_run(path, val, ids, *, data, ids_from=None, losses=(2.5, 1.0), name="ep1", gpu="GPU-A"):
    """A pulled run: run_args.json, train_log.jsonl (val loss at step 0 and after epoch 1) and greedy generations
    = the gold answers of ``ids``."""
    path.mkdir(parents=True)
    args = {"data": str(data), "batch_order": "shuffled", "batch": 64}
    if ids_from:
        args["ids_from"] = str(ids_from)
    (path / "run_args.json").write_text(json.dumps(args))
    write_jsonl(path / "train_log.jsonl", [
        {"event": "start", "attempt": 1, "resume_from": None, "env": {"gpu": gpu}},
        {"attempt": 1, "step": 0, "epoch": 0.0, "eval_token_loss": losses[0], "eval_label_tokens": 100},
        {"attempt": 1, "step": 10, "epoch": 1.0, "eval_token_loss": losses[1], "eval_label_tokens": 100},
        {"attempt": 1, "step": 10, "epoch": 1.0, "train_runtime": 60.0, "train_loss": 1.5}])
    write_jsonl(path / f"gen_{name}_tiny_greedy.jsonl",
                [{"id": i, "sample": 0, "gen_ids": val[i]["input_ids"][val[i]["n_prompt"]:], "eos": True}
                 for i in sorted(ids)])


def row(text, start):
    return next(line for line in text.splitlines() if line.startswith(start))


@needs_mt
def test_ids_from_restricts_runs_and_baseline(tiny_mt, tmp_path):
    d, val, keep = tiny_mt["dir"], tiny_mt["val"], tiny_mt["keep"]
    data, ids_file = d / "tiny.jsonl", d / "ids.txt"
    # run_a: trained and generated on all 6 val windows; run_b: on the 3 ids only (as mt_shared)
    make_run(tmp_path / "run_a", val, val, data=data, losses=(2.5, 1.0))
    make_run(tmp_path / "run_b", val, keep, data=data, ids_from=ids_file, losses=(2.0, 0.5), gpu="GPU-B")
    base = tmp_path / "baseline"
    base.mkdir()
    write_jsonl(base / "gen_base_tiny_greedy.jsonl",  # right on the 3 ids, nothing elsewhere
                [{"id": i, "sample": 0, "gen_ids": val[i]["input_ids"][val[i]["n_prompt"]:] if i in keep else [],
                  "eos": i in keep} for i in sorted(val)])
    argv = ["--data", str(data), "--runs", str(tmp_path / "run_a"), str(tmp_path / "run_b"),
            "--baseline-gen", str(base / "gen_base_*.jsonl"), "--texts", str(d / "texts.jsonl"), "--n-boot", "50"]

    # without --ids-from: run_b lacks 3 of the 6 val windows
    with pytest.raises(SystemExit, match="lacks 3 of the 6"):
        C.main(argv + ["--out-name", "all.md"])

    assert C.main(argv + ["--ids-from", str(ids_file), "--out-name", "shared.md", "--export-mid", "2"]) == 0
    text = (tmp_path / "run_a" / "shared.md").read_text()
    assert text == (tmp_path / "run_b" / "shared.md").read_text()
    assert f"only the 3 of 6 val windows whose ids are in `{ids_file}`" in text and "all (3)" in text
    # the baseline's other windows (scored 0) are left out; the gold answers score 100 on both runs, Δ = 0
    assert "| 100.0 [100.0–100.0] |" in row(text, "| baseline (original) |")
    assert "| 100.0 [100.0–100.0] |" in row(text, "| run_a ep1 |")
    assert "+0.0 [+0.0, +0.0]" in row(text, "| run_a − run_b, ep1 | all (3) | greedy |")
    # val loss: run_b's own val set is the 3 windows compared, run_a's is all 6 (†); the baseline row takes the
    # step-0 loss of the run whose val set matches
    assert "| 0.5000 |" in row(text, "| run_b ep1 |")
    assert "| 1.0000 † |" in row(text, "| run_a ep1 |")
    assert "| 2.0000 |" in row(text, "| baseline (original) |") and "(from `run_b`)" in text
    assert "`run_a` 6 windows" in text
    # MT: by number of parts, paired by part; validity table
    n_parts = {i: len(val[i]["programs"]) for i in keep}
    assert "By number of parts" in text and "Paired differences by number of parts" in text
    labels = {C.bucket("n_parts", n) for n in n_parts.values()}
    for b in labels:
        n = sum(C.bucket("n_parts", v) == b for v in n_parts.values())
        assert f"| baseline | greedy | {b} parts ({n}) |" in text
    assert "| run_a ep1 | greedy | 3 | 100.0 | 0.0 | 0.0 |" in text  # validity: 3 generations, valid, no problems
    # export: the generation and the gold window per run, read back to the same notes
    m = re.search(r"(\d+)/(\d+) exported files decode", text)
    assert m and m[1] == m[2] and int(m[2]) > 0
    for run in ("run_a", "run_b"):  # per run: n generations + n gold copies; m[2] = n generations x 2 runs
        mids = sorted(p.name for p in (tmp_path / run / "samples_mid").glob("*.mid"))
        assert len(mids) == int(m[2]) and all(n.split("_ep1")[0].split("_gold")[0] in keep for n in mids)
    assert "| parts |" in text

    # --limit after --ids-from: 2 windows; now neither run's val set matches -> both marked
    assert C.main(argv + ["--ids-from", str(ids_file), "--limit", "2", "--out-name", "lim.md"]) == 0
    text = (tmp_path / "run_a" / "lim.md").read_text()
    assert "all (2)" in text and "| 0.5000 † |" in row(text, "| run_b ep1 |")


@needs_mt
def test_ids_from_without_overlap_exits(tiny_mt, tmp_path):
    other = tmp_path / "ids.txt"
    other.write_text("nothing_here\n")
    with pytest.raises(SystemExit, match="no val window"):
        C.main(["--data", str(tiny_mt["dir"] / "tiny.jsonl"), "--runs", str(tmp_path), "--ids-from", str(other)])


# --------------------------------------------------------------------------- --pair-by steps


def test_step_pairs_are_mutual_nearest():
    full = {"ep1": 192, "ep2": 384, "ep3": 576}  # mt_full: 3 epochs of 192 steps
    e7 = {f"ep{k}": 79 * k for k in range(1, 8)}  # mt_shared_e7: 7 epochs of 79 steps
    assert C.step_pairs(full, e7) == [("ep1", "ep2"), ("ep2", "ep5"), ("ep3", "ep7")]
    assert C.step_pairs(e7, full) == [("ep2", "ep1"), ("ep5", "ep2"), ("ep7", "ep3")]  # the same pairs, swapped
    same = {"ep1": 10, "ep2": 20}
    assert C.step_pairs(same, dict(same)) == [("ep1", "ep1"), ("ep2", "ep2")]
    assert C.step_pairs({"x": 100}, {"p": 90, "q": 110}) == [("x", "p")]  # a tie goes to the earlier checkpoint
    assert C.step_pairs({}, e7) == [] and C.step_pairs(full, {}) == []


def test_ckpt_steps_from_checkpoints_tsv(tmp_path):
    (tmp_path / "checkpoints.tsv").write_text("79\t1.0000\tep1\t/scratch/ckpt/r/checkpoint-79\n"
                                              "158\t2.0000\tep2\t/scratch/ckpt/r/checkpoint-158\n")
    assert C.ckpt_steps(tmp_path, ["base", "ep1", "ep2", "step40", "ep3"]) == \
        {"base": 0, "ep1": 79, "ep2": 158, "step40": 40, "ep3": None}
    assert C.ckpt_steps(tmp_path / "nothing", ["ep1", "step5"]) == {"ep1": None, "step5": 5}


@needs_mt
def test_pair_by_steps(tiny_mt, tmp_path):
    """mt_full (3 epochs = 576 steps) vs mt_shared_e7 (7 epochs = 553 steps): by name, ep3 meets ep3 (237 steps);
    by steps, ep3 meets ep7."""
    d, val = tiny_mt["dir"], tiny_mt["val"]
    data = d / "tiny.jsonl"

    def add_ckpts(run, steps, right):
        """checkpoints.tsv as train/sft_lora.py writes it; greedy generations = the gold answers at the epochs in
        ``right``, nothing (no EOS: F1 0) at the others."""
        (run / "checkpoints.tsv").write_text("".join(f"{s}\t{k:.4f}\tep{k}\t/scratch/ckpt/{run.name}/checkpoint-{s}\n"
                                                     for k, s in enumerate(steps, 1)))
        for k in range(1, len(steps) + 1):
            write_jsonl(run / f"gen_ep{k}_tiny_greedy.jsonl",
                        [{"id": i, "sample": 0, "gen_ids": val[i]["input_ids"][val[i]["n_prompt"]:] if k in right
                          else [], "eos": k in right} for i in sorted(val)])

    big, small = tmp_path / "big", tmp_path / "small"
    make_run(big, val, val, data=data)
    make_run(small, val, val, data=data)
    add_ckpts(big, [192, 384, 576], right={1, 2, 3})
    add_ckpts(small, [79 * k for k in range(1, 8)], right={7})
    argv = ["--data", str(data), "--runs", str(big), str(small), "--texts", str(d / "texts.jsonl"), "--n-boot", "50"]

    # by name (default): ep3 with ep3, where `small` has nothing right yet
    assert C.main(argv + ["--out-name", "name.md"]) == 0
    text = (big / "name.md").read_text()
    assert "+100.0 [+100.0, +100.0] *" in row(text, "| big − small, ep3 | all (6) | greedy |")
    assert "Paired differences by number of parts (`big` − `small`, ep3)" in text
    assert "paired by optimizer steps" not in text and "checkpoints at steps" not in text

    # by steps: ep1 (192) with ep2 (158), ep2 (384) with ep5 (395), ep3 (576) with ep7 (553)
    assert C.main(argv + ["--pair-by", "steps", "--out-name", "steps.md"]) == 0
    text = (big / "steps.md").read_text()
    assert text == (small / "steps.md").read_text()
    assert "ep1 (192) with ep2 (158); ep2 (384) with ep5 (395); ep3 (576) with ep7 (553)." in text
    assert "+0.0 [+0.0, +0.0] |" in row(text, "| big ep3 (576 steps) − small ep7 (553 steps) | all (6) | greedy |")
    assert "+100.0 [+100.0, +100.0] *" in row(text, "| big ep2 (384 steps) − small ep5 (395 steps) | all (6) | greedy |")
    assert not [line for line in text.splitlines() if line.startswith("| big ep3 (576 steps) − small ep3 ")]
    assert "Paired differences by number of parts (`big` ep3 − `small` ep7, paired by steps)" in text
    assert "checkpoints at steps ep1 192, ep2 384, ep3 576" in text

    # a checkpoint with generations but no step count
    (small / "checkpoints.tsv").write_text("79\t1.0000\tep1\t/scratch/ckpt/small/checkpoint-79\n")
    with pytest.raises(SystemExit, match="no step count for small ep2, ep3"):
        C.main(argv + ["--pair-by", "steps", "--out-name", "bad.md"])


def test_run_val_ids_follow_sft_lora_filters(tmp_path):
    rows = [{"id": i, "split": s, "win_quant": q, "input_ids": [0, 183282, 1, 128001], "n_prompt": 2}
            for i, s, q in (("t1", "train", 1.0), ("v1", "val", 0.5), ("v2", "val", 1.0), ("v3", "val", None))]
    write_jsonl(tmp_path / "d.jsonl", rows)
    (tmp_path / "ids.txt").write_text("v1\nv3\nt1\n")
    data = str(tmp_path / "d.jsonl")
    assert C.run_val_ids({"data": data}) == {"v1", "v2", "v3"}
    assert C.run_val_ids({"data": data, "min_win_quant": 0.9, "limit": 1}) == {"v1", "v2", "v3"}  # train-only
    assert C.run_val_ids({"data": data, "ids_from": str(tmp_path / "ids.txt")}) == {"v1", "v3"}
    assert C.run_val_ids({"data": str(tmp_path / "missing.jsonl")}) is None
    assert C.run_val_ids({"data": data, "ids_from": str(tmp_path / "missing.txt")}) is None
    assert C.train_rows({"data": data, "ids_from": str(tmp_path / "ids.txt")}) == (1, 4)


def test_labels_for_the_export_table():
    assert C.instrument_label({"instrument": "piano"}) == "piano"
    assert C.instrument_label({"instruments": ["acoustic grand piano", "electric bass (finger)"]}) == \
        "2: acoustic grand piano, electric bass (finger)"
    assert C.short_text("short", 10) == "short"
    t = "Bar 1: piano: C4@1 (1), E4@2 (1); bass: C2@1 (4)."
    assert C.short_text(t, 20) == f"Bar 1: piano: C4@1 … ({len(t)} characters)"  # cut at the last space
    assert C.short_text("x" * 30, 20) == "x" * 20 + " … (30 characters)"  # no space: cut at n


# --------------------------------------------------------------------------- train log


def write_train_log(run, losses, *, every=10, first=True, tokens=None):
    """train_log.jsonl with a start event, the step-0 val loss, one train-loss line every ``every`` steps (plus
    the Trainer's extra step-1 line), and the final train_runtime line."""
    run.mkdir(parents=True, exist_ok=True)
    steps = ([1] if first else []) + [every * (k + 1) for k in range(len(losses))]
    vals = ([losses[0]] if first else []) + list(losses)
    toks = ([5000] if first else []) + list(tokens if tokens is not None else [5000] * len(losses))
    lines = [{"event": "start", "attempt": 1, "resume_from": None, "env": {"gpu": "X"}},
             {"attempt": 1, "step": 0, "epoch": 0.0, "eval_token_loss": 2.0, "eval_label_tokens": 10}]
    lines += [{"attempt": 1, "step": s, "epoch": s / 200, "loss": v, "grad_norm": 1.0, "learning_rate": 1e-4,
               "label_tokens": k} for s, v, k in zip(steps, vals, toks)]
    lines.append({"attempt": 1, "step": steps[-1], "epoch": 3.0, "train_runtime": 100.0, "train_loss": 0.5})
    write_jsonl(run / "train_log.jsonl", lines)


def test_loss_rhythm_finds_the_sorted_order_sawtooth(tmp_path):
    steps = np.arange(10, 610, 10)  # 60 lines, every 10 steps
    trend = 0.3 + np.exp(-steps / 200)
    cycle = 1.0 - ((steps - 10) % 50) / 50  # every 50 steps from the longest batches (high loss) to the shortest
    tokens = 2000 + 6000 * cycle
    write_train_log(tmp_path / "sorted", trend + 0.8 * cycle, tokens=tokens)
    r = C.loss_rhythm(tmp_path / "sorted")
    assert r["every"] == 10 and r["lines"] == 60 and r["lag_lines"] == 5  # the extra step-1 line is dropped
    assert r["autocorr"] > 0.8 and r["tok_cv"] > 0.25  # tokens 8,000 -> 3,200 per cycle: CV 0.30

    noise = np.random.default_rng(0).normal(0, 0.05, len(steps))
    write_train_log(tmp_path / "shuffled", trend + noise)
    r = C.loss_rhythm(tmp_path / "shuffled")
    assert abs(r["autocorr"]) < 0.35 and r["tok_cv"] == 0.0  # white noise: 0 +- 2/sqrt(60)
    assert r["res_sd"] < 0.08


def test_loss_rhythm_needs_enough_lines_and_a_matching_period(tmp_path):
    write_train_log(tmp_path / "short", [1.0] * 14)  # < 3 x 5 lines
    assert C.loss_rhythm(tmp_path / "short") is None
    write_train_log(tmp_path / "every20", [1.0, 1.1] * 20, every=20)  # 50 steps is not a multiple of 20
    assert C.loss_rhythm(tmp_path / "every20") is None
    write_train_log(tmp_path / "every25", [1.0, 1.2] * 10, every=25)  # lag 2 lines, 20 lines: fine
    assert C.loss_rhythm(tmp_path / "every25")["lag_lines"] == 2
    assert C.loss_rhythm(tmp_path / "nothing") is None


def log_lines(*attempts):
    """train_log.jsonl lines of several attempts: (gpu, resume step or None, finished at (step, epoch, runtime) or
    None for a killed job)."""
    out = []
    for k, (gpu, resume, end) in enumerate(attempts, 1):
        out.append({"event": "start", "attempt": k, "env": {"gpu": gpu},
                    "resume_from": None if resume is None else f"/scratch/ckpt/run/checkpoint-{resume}"})
        out.append({"attempt": k, "step": (resume or 0) + 10, "epoch": 0.1, "loss": 1.0, "label_tokens": 100})
        if end:
            step, epoch, runtime = end
            out.append({"attempt": k, "step": step, "epoch": epoch, "train_runtime": runtime, "train_loss": 0.5})
    return out


@pytest.mark.parametrize("attempts, runtime, epochs, gpus", [
    ([("A", None, (576, 3.0, 3600.0))], 3600.0, 3.0, ["A"]),                          # one straight run
    ([("A", None, None), ("B", 192, (576, 3.0, 2400.0))], 2400.0, 2.0, ["A", "B"]),  # killed, resumed at ep1
    ([("A", None, (192, 1.0, 1000.0)), ("A", 192, (576, 3.0, 2000.0))], 3000.0, 3.0, ["A"]),  # --stop-after
    ([("A", None, None), ("A", 96, None), ("A", 96, (576, 3.0, 3000.0))], 3000.0, 2.5, ["A"]),  # mid-epoch
])
def test_train_info_counts_the_epochs_of_finished_attempts(tmp_path, attempts, runtime, epochs, gpus):
    write_jsonl(tmp_path / "train_log.jsonl", log_lines(*attempts))
    (tmp_path / "run_args.json").write_text(json.dumps({"data": "x.jsonl"}))
    info = C.train_info(tmp_path)
    assert info["runtime"] == runtime and info["epochs"] == pytest.approx(epochs)
    assert info["gpus"] == gpus and info["steps"] == 576 and info["args"] == {"data": "x.jsonl"}
    assert C.train_info(tmp_path / "nothing")["epochs"] == 0.0


# --------------------------------------------------------------------------- .mid export


def channels(path):
    """{channel: program} of the program changes and [(channel, pitch, on tick)] of the note-ons."""
    progs, ons, now = {}, [], 0
    for m in mido.MidiFile(path).tracks[0]:
        now += m.time
        if m.type == "program_change":
            progs[m.channel] = m.program
        elif m.type == "note_on" and m.velocity > 0:
            ons.append((m.channel, m.note, now))
    return progs, ons


def test_write_events_mid_puts_overlapping_same_pitch_on_another_channel(tmp_path):
    # (onset, duration) in 10 ms, program, pitch. Piano: the second C4 starts while the first sounds and ends
    # first -> on one channel, first-in-first-out pairing would swap the two durations. Bass: two E2s one after
    # the other (the second starts as the first ends) share a channel.
    events = [(0, 100, 0, 60), (50, 20, 0, 60), (0, 40, 33, 40), (40, 50, 33, 40)]
    path = tmp_path / "x.mid"
    C.write_events_mid(path, events, 120)
    progs, ons = channels(path)
    piano = [c for c, p, _ in ons if p == 60]
    bass = [c for c, p, _ in ons if p == 40]
    assert len(set(piano)) == 2 and {progs[c] for c in piano} == {0}
    assert len(set(bass)) == 1 and progs[bass[0]] == 33 and 9 not in progs and len(progs) == 3
    # read back through anticipation (tpq 480 at 120 BPM: 10 ms = 9.6 ticks, exact for these times)
    assert sorted(C.raw_events(midi_ids(path))) == sorted(events)


def test_write_events_mid_drums_and_no_channel_left(tmp_path):
    drums = [(0, 100, C.DRUM_PROGRAM, 36), (50, 20, C.DRUM_PROGRAM, 36)]
    C.write_events_mid(tmp_path / "d.mid", drums, 100)
    progs, ons = channels(tmp_path / "d.mid")
    assert progs == {} and [c for c, _, _ in ons] == [9, 9]  # drums stay on channel 10, no program change
    # 15 programs take the 15 melodic channels; an overlapping same pitch has nowhere to go: first channel
    many = [(0, 100, p, 60) for p in range(15)] + [(50, 20, 0, 60)]
    C.write_events_mid(tmp_path / "m.mid", many, 120)
    progs, ons = channels(tmp_path / "m.mid")
    assert sorted(progs) == [c for c in range(16) if c != 9] and sorted(progs.values()) == list(range(15))
    first = [c for c, prog in progs.items() if prog == 0][0]
    assert [c for c, _, t in ons if t > 0] == [first]
