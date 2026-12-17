"""S5d: one SFT run on several token files (train/sft_lora.py --data l1,mt,replay), every step cut into forward
passes by its rows' lengths (relabel/sftdata.passes), val loss per file; and the scripts around such runs
(train/generate.py --epochs, scripts/21_eval_sft.py and 22_compare_sft.py, train/smoke_s5d_check.py). No torch:
the GPU side is checked by train/jobs/smoke_s5d.sbatch. Run: python -m pytest tests/ -q"""

import importlib.util
import json
import math
import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from relabel import sftdata
from relabel.sfteval import ENote, notes_to_ids
from relabel.sftfmt import BOS, EOS, LLAMA_VOCAB_SIZE, MIDI_BOS
from train import sft_lora as SL

ROOT = Path(__file__).resolve().parents[1]
V = LLAMA_VOCAB_SIZE


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = _load(ROOT / "scripts" / "21_eval_sft.py", "eval_sft_s5d")
CMP = _load(ROOT / "scripts" / "22_compare_sft.py", "compare_sft_s5d")
SC = _load(ROOT / "train" / "smoke_s5d_check.py", "smoke_s5d_check")


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def run(*args, ok=True):
    p = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if ok:
        assert p.returncode == 0, p.stdout + p.stderr
    return p


def sft_rows(level: str, split: str, n: int, seed: int, prompt=(20, 80), target=(6, 60)) -> list[dict]:
    """Token rows that pass sftdata.check_row: L1 / MT = prompt + ids + EOS; REPLAY = prompt + time-ordered event
    triplets, no EOS (S5c). Lengths drawn from ``prompt`` and ``target``."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        pl, tl = rng.randint(*prompt), rng.randint(*target)
        if level == "REPLAY":
            tgt, t = [], 0
            for _ in range(max(1, tl // 3)):
                t += rng.randint(0, 10)
                tgt += [V + t, V + 10_000 + rng.randint(1, 50), V + 11_000 + rng.randint(0, 127)]
        else:
            tgt = [V + rng.randint(0, 27_512) for _ in range(tl)] + [EOS]
        ids = [BOS] + [100 + rng.randrange(1000) for _ in range(pl - 2)] + [MIDI_BOS] + tgt
        rows.append({"id": f"{level.lower()}{split[0]}{i}", "lakh_id": "x", "split": split, "level": level,
                     "format": "bars", "n_bars": 1, "bpm": 120, "win_quant": None if level == "REPLAY" else 0.95,
                     "n_notes": 1, "programs": [0], "input_ids": ids, "n_prompt": pl})
    return rows


@pytest.fixture()
def three_files(tmp_path):
    """L1-like (short), MT-like (middle) and REPLAY-like (up to 2,048, mostly labels) token files: 560 train rows."""
    l1 = write_jsonl(tmp_path / "toyl1.jsonl", sft_rows("L1", "train", 300, 1, (40, 150), (10, 60))
                     + sft_rows("L1", "val", 20, 2, (40, 150), (10, 60)))
    mt = write_jsonl(tmp_path / "toymt.jsonl", sft_rows("MT", "train", 200, 3, (300, 900), (60, 400))
                     + sft_rows("MT", "val", 15, 4, (300, 900), (60, 400)))
    rp = write_jsonl(tmp_path / "toyrp.jsonl", sft_rows("REPLAY", "train", 60, 5, (40, 100), (1400, 1940))
                     + sft_rows("REPLAY", "val", 10, 6, (40, 100), (1400, 1940)))
    return l1, mt, rp


# --------------------------------------------------------------------------- sftdata.passes


def test_passes_budgets_and_widths():
    P = sftdata.passes
    assert P([2048] * 4, [1950] * 4, 10_000, 4_096) == [(0, 2, 2048), (2, 4, 2048)]  # label budget: 2 replay rows
    assert P([200] * 64, [40] * 64, 10_000, 4_096) == [(0, 50, 200), (50, 64, 200)]  # token budget: 50 x 200
    assert P([1987, 1500, 900, 400], [400, 300, 200, 100], 4_000, 10_000) == [(0, 2, 1992), (2, 4, 904)]
    assert P([100, 900], [5, 5], 1_000, 100) == [(0, 1, 104), (1, 2, 904)]  # a longer row widens the pass: cut
    assert P([3000], [5000], 2_000, 100) == [(0, 1, 3000)]  # over both budgets alone: a pass of its own
    assert P([], [], 10, 10) == []
    with pytest.raises(ValueError):
        P([1], [1], 0, 1)
    with pytest.raises(ValueError):
        P([1, 2], [1], 10, 10)


def test_passes_cover_every_step_within_budget():
    rng = random.Random(7)
    for _ in range(300):
        n = rng.randint(1, 64)
        lens = sorted((rng.randint(30, 2048) for _ in range(n)), reverse=rng.random() < 0.7)
        labs = [rng.randint(1, x - 10) if x > 11 else 1 for x in lens]
        T, L = rng.choice([(10_000, 4_096), (4_000, 1_000), (2_048, 2_048)])
        ps = sftdata.passes(lens, labs, T, L)
        assert [k for lo, hi, _ in ps for k in range(lo, hi)] == list(range(n))
        for lo, hi, w in ps:
            assert w == sftdata.padded_width(max(lens[lo:hi]))
            assert hi - lo == 1 or ((hi - lo) * w <= T and sum(labs[lo:hi]) <= L)
        for (_, hi, _), (lo2, hi2, _) in zip(ps, ps[1:]):  # greedy: the next row did not fit
            w = sftdata.padded_width(max(lens[ps[0][0]:hi]))
            assert lo2 == hi and hi2 > lo2 and w > 0


def test_slices_of_the_collated_step_are_the_passes():
    """SFTTrainer.training_step slices the collated step (rows lo:hi, first `width` columns): the same tensors as
    pad_right of the pass's rows alone -- for steps in length order and in any order."""
    rng = random.Random(3)
    rows = sft_rows("MT", "train", 64, 9, (30, 900), (5, 400)) + sft_rows("REPLAY", "train", 20, 10, (40, 90), (600, 1900))
    for _ in range(20):
        step = rng.sample(rows, rng.randint(1, 64))
        if rng.random() < 0.5:
            step.sort(key=lambda r: -len(r["input_ids"]))
        ok, ps = SL.slice_check(step, rng.choice([3_000, 10_000]), rng.choice([500, 4_096]))
        assert ok and ps


def test_step_loss_is_the_same_however_the_step_is_cut():
    """Each pass adds (its summed loss) / (label tokens of the step): fixed micro-batches and passes give the same
    step loss, the mean over the step's label tokens (exact arithmetic on made-up token losses)."""
    rng = random.Random(5)
    lens = sorted((rng.randint(100, 2048) for _ in range(64)), reverse=True)
    labs = [rng.randint(5, x // 2) for x in lens]
    tok_loss = [[Fraction(rng.randint(1, 999), 100) for _ in range(k)] for k in labs]
    n_step = sum(labs)
    mean = sum(sum(t) for t in tok_loss) / n_step
    fixed = sum(sum(sum(tok_loss[i]) for i in range(k, k + 4)) / n_step for k in range(0, 64, 4))
    cut = sum(sum(sum(tok_loss[i]) for i in range(lo, hi)) / n_step
              for lo, hi, _ in sftdata.passes(lens, labs, 10_000, 4_096))
    assert fixed == cut == mean


# --------------------------------------------------------------------------- train/sft_lora.py arguments


def test_parse_several_files():
    a = SL.parse_args(["--data", "a.jsonl,b.jsonl", "c.jsonl", "--run", "r"])
    assert a.data == ["a.jsonl", "b.jsonl", "c.jsonl"]
    assert (a.micro_tokens, a.micro_labels) == (SL.MICRO_TOKENS, SL.MICRO_LABELS) == (10_000, 4_096)
    ra = SL.run_args(a)
    assert ra["data"] == ["a.jsonl", "b.jsonl", "c.jsonl"] and ra["micro_tokens"] == 10_000
    a = SL.parse_args(["--data", "a.jsonl", "--run", "r", "--micro-tokens", "8000"])  # one file, passes on request
    assert a.data == "a.jsonl" and (a.micro_tokens, a.micro_labels) == (8000, 4096)
    for bad in (["--data", "a.jsonl,a.jsonl"], ["--data", "a.jsonl,b.jsonl", "--micro-batch", "4"],
                ["--data", "a.jsonl", "--micro-labels", "100"], ["--data", "a,b", "--micro-tokens", "0"]):
        with pytest.raises(SystemExit):
            SL.parse_args(bad + ["--run", "r"])


@pytest.mark.skipif(not (ROOT / "runs" / "mt_full" / "run_args.json").exists(), reason="runs/mt_full not pulled (S4)")
def test_one_file_run_args_as_before():
    """One file without the new options: run_args.json has the same keys in the same order as S4's mt_full (the
    pass budgets are left out), and mt_full's own arguments would be accepted for a resume."""
    saved = json.loads((ROOT / "runs" / "mt_full" / "run_args.json").read_text())
    a = SL.parse_args(["--data", saved["data"], "--run", "runs/mt_full", "--out-dir", saved["out_dir"]])
    now = SL.run_args(a)
    assert list(now) == list(saved) and SL.compare_args(saved, now) == []
    assert "micro_tokens" not in now and isinstance(now["data"], str)


# --------------------------------------------------------------------------- plan and dry run


def test_plan_several_files(three_files):
    l1, mt, rp = three_files
    p = SL.plan(SL.parse_args(["--data", f"{l1},{mt},{rp}", "--run", "r"]))
    assert p["multi"] and p["dyn"] and (p["micro"], p["accum"]) == (64, 1)
    assert len(p["examples"]) == 560 and p["spe"] == math.ceil(560 / 64) == 9 and p["total"] == 27
    assert [v["keys"] for v in p["val_sets"]] == [("eval_toyl1_token_loss", "eval_toyl1_label_tokens"),
                                                  ("eval_toymt_token_loss", "eval_toymt_label_tokens"),
                                                  ("eval_toyrp_token_loss", "eval_toyrp_label_tokens")]
    for v, n in zip(p["val_sets"], (20, 15, 10)):
        lens = [len(e["input_ids"]) for e in v["examples"]]
        assert v["rows"] == n and lens == sorted(lens, reverse=True)
        assert [k for lo, hi, _ in v["passes"] for k in range(lo, hi)] == list(range(n))
    st = p["pass_stats"]
    assert st["bad"] == 0 and st["steps"] == 9 and st["max_labels"] <= 4_096 and st["max_tokens"] <= 10_000
    # one file with passes: the val keys of one file, the first three lines in the old layout
    p1 = SL.plan(SL.parse_args(["--data", str(mt), "--run", "r", "--micro-tokens", "4000"]))
    assert [v["keys"] for v in p1["val_sets"]] == [("eval_token_loss", "eval_label_tokens")]
    assert p1["lines"][0].startswith(f"[sft] {mt} (MT): train 200 rows, val 15; filters: none")
    assert "passes of <= 4,000 tokens and <= 4,096 label tokens; 4 steps/epoch" in p1["lines"][2]


def test_dry_run_several_files(three_files, tmp_path):
    l1, mt, rp = three_files
    p = run("train/sft_lora.py", "--data", f"{l1},{mt},{rp}", "--run", tmp_path / "r", "--dry-run")
    out = p.stdout
    assert "all 3 files: train 560 rows, val 45; filters: none" in out and "9 steps/epoch; total 27 steps" in out
    assert out.count("partition of the train rows") == 3 and "MISMATCH" not in out
    assert "train_log key eval_toyrp_token_loss" in out and out.rstrip().endswith("dry run (passes) -> OK")
    assert len(out.splitlines()) <= 30 and not (tmp_path / "r").exists()
    p = run("train/sft_lora.py", "--data", f"{l1},{mt}", "--run", tmp_path / "r", "--dry-run", "--min-win-quant",
            "0.9", ok=False)
    assert p.returncode != 0 and "one --data file only" in p.stderr
    write_jsonl(tmp_path / "x" / "toyl1.jsonl" if (tmp_path / "x").mkdir() is None else None, sft_rows("L1", "train", 3, 8))
    p = run("train/sft_lora.py", "--data", f"{l1},{tmp_path / 'x' / 'toyl1.jsonl'}", "--run", tmp_path / "r",
            "--dry-run", ok=False)
    assert p.returncode != 0 and "same tag" in p.stderr


R10 = [ROOT / "data" / "sft" / f for f in ("l1_v0_rest.jsonl", "mt_v0_rest.jsonl", "replay_r10.jsonl")]


@pytest.mark.skipif(not all(f.exists() for f in R10), reason="data/sft L1 / MT / replay_r10 files not built (S1, S5c)")
def test_dry_run_sft_v0_r10(tmp_path):
    p = run("train/sft_lora.py", "--data", ",".join(str(f.relative_to(ROOT)) for f in R10), "--run",
            tmp_path / "r", "--dry-run")
    assert "all 3 files: train 29,493 rows, val 716" in p.stdout and "461 steps/epoch; total 1383 steps" in p.stdout
    assert "warmup 42" in p.stdout and p.stdout.rstrip().endswith("dry run (passes) -> OK")


# --------------------------------------------------------------------------- generate.py --epochs


def test_generate_epochs_skips_other_checkpoints(three_files, tmp_path):
    l1 = three_files[0]
    ck = tmp_path / "checkpoint-9"
    ck.mkdir()
    (ck / "trainer_state.json").write_text(json.dumps({"epoch": 1.0, "global_step": 9}))
    p = run("train/generate.py", "--data", l1, "--run", tmp_path / "g", "--mode", "greedy", "--adapter", ck,
            "--epochs", "3")
    assert "skip" in p.stdout and "not the end of epoch 3" in p.stdout and not (tmp_path / "g").exists()
    p = run("train/generate.py", "--data", l1, "--run", tmp_path / "g", "--mode", "greedy", "--adapter", ck,
            "--epochs", "1", "2", ok=False)  # ep1 is wanted: goes on to load the model (no torch here)
    assert "skip" not in p.stdout
    p = run("train/generate.py", "--data", l1, "--run", tmp_path / "g", "--mode", "greedy", "--epochs", "3", ok=False)
    assert p.returncode != 0 and "--epochs needs --adapter" in p.stderr


def test_job_scripts_syntax():
    for name in ("gen_eval", "smoke_s5d", "test_eval", "train"):
        assert subprocess.run(["bash", "-n", str(ROOT / "train" / "jobs" / f"{name}.sbatch")]).returncode == 0


def test_submit_s5d(tmp_path):
    """submit_s5d.sh against stub sbatch / squeue: the 7 jobs with their files, epochs and dependencies; it refuses
    when a run directory exists or a training job is already queued, and when a token file is missing."""
    repo, stub = tmp_path / "repo", tmp_path / "bin"
    (repo / "train" / "jobs").mkdir(parents=True)
    (repo / "data" / "sft").mkdir(parents=True)
    stub.mkdir()
    script = repo / "train" / "jobs" / "submit_s5d.sh"
    script.write_text((ROOT / "train" / "jobs" / "submit_s5d.sh").read_text())
    for f in ("l1_v0_rest", "mt_v0_rest", "replay_r10", "replay_r20"):
        (repo / "data" / "sft" / f"{f}.jsonl").write_text("{}\n")
    calls, queued = tmp_path / "sbatch.txt", tmp_path / "queued.txt"
    (stub / "sbatch").write_text(f'#!/bin/bash\necho "$*" >> "{calls}"\necho "$((100 + $(wc -l < "{calls}")));cl"\n')
    (stub / "squeue").write_text(f'#!/bin/bash\n[[ "$*" == *-h* ]] && cat "{queued}" 2>/dev/null; exit 0\n')
    for f in stub.iterdir():
        f.chmod(0o755)
    env = {"PATH": f"{stub}:/usr/bin:/bin", "USER": "u", "HOME": str(tmp_path)}

    def submit():
        return subprocess.run(["bash", str(script)], env=env, capture_output=True, text=True)

    p = submit()
    assert p.returncode == 0, p.stdout + p.stderr
    got = [c.removeprefix("--parsable --kill-on-invalid-dep=yes ") for c in calls.read_text().splitlines()]
    ev = "data/sft/l1_v0_rest.jsonl,data/sft/mt_v0_rest.jsonl"
    assert got == [
        f"-J sft_v0_r10 train/jobs/train.sbatch sft_v0_r10 {ev},data/sft/replay_r10.jsonl",
        f"-J sft_v0_r20 train/jobs/train.sbatch sft_v0_r20 {ev},data/sft/replay_r20.jsonl",
        f"-d afterok:101 -J ev3_r10 train/jobs/gen_eval.sbatch sft_v0_r10 {ev} --epochs 3",
        f"-d afterok:102 -J ev3_r20 train/jobs/gen_eval.sbatch sft_v0_r20 {ev} --epochs 3",
        "-d afterok:101:102 -J dg_s5d train/jobs/degrade.sbatch sft_v0_r10/checkpoint-1383 sft_v0_r20/checkpoint-1557",
        f"-d afterok:101 -J ev12_r10 train/jobs/gen_eval.sbatch sft_v0_r10 {ev} --epochs 1 2",
        f"-d afterok:102 -J ev12_r20 train/jobs/gen_eval.sbatch sft_v0_r20 {ev} --epochs 1 2",
    ]
    assert "sft_v0_r10 101, sft_v0_r20 102 | ev3_r10 103, ev3_r20 104, dg_s5d 105 | ev12_r10 106, ev12_r20 107" in p.stdout
    # the step counts behind the degradation checkpoints: 3 epochs of 461 / 519 steps (dry runs, smoke 9411447)
    assert [3 * math.ceil(n / 64) for n in (14_312 + 12_232 + 2_949, 14_312 + 12_232 + 6_636)] == [1383, 1557]
    calls.unlink()
    queued.write_text("101\n")
    p = submit()
    assert p.returncode == 1 and "already in the queue" in p.stdout and not calls.exists()
    queued.unlink()
    (repo / "runs" / "sft_v0_r20").mkdir(parents=True)
    p = submit()
    assert p.returncode == 1 and "runs/sft_v0_r20 exists" in p.stdout and not calls.exists()
    (repo / "data" / "sft" / "replay_r10.jsonl").unlink()
    p = submit()
    assert p.returncode == 1 and "missing data/sft/replay_r10.jsonl" in p.stdout and not calls.exists()


# --------------------------------------------------------------------------- 21 / 22 on a run of several files


def note_rows(level: str, split: str, n: int, prefix: str, seed: int) -> list[dict]:
    """Scorable rows (2 bars, 100 BPM, 6 notes of program 33), as in test_eval_split."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        notes = sorted({ENote(rng.randrange(32), 2, rng.randint(40, 80), 33) for _ in range(6)})
        rows.append({"id": f"{prefix}{i}", "lakh_id": "x", "split": split, "level": level, "format": "bars",
                     "n_bars": 2, "bpm": 100, "win_quant": 1.0 if i % 2 else 0.5, "n_notes": len(notes),
                     "programs": [33], "input_ids": [BOS, 5, MIDI_BOS] + notes_to_ids(notes, 100), "n_prompt": 3})
    return rows


def gold(r):
    return r["input_ids"][r["n_prompt"]:]


def shifted(r):
    ids = list(gold(r))
    ids[0] += 15  # first onset one 1/16 later (100 BPM)
    return ids


@pytest.fixture()
def mixed_run(tmp_path):
    """A run trained on toyl1 + toymt + toyrp (L1 and MT window ids coincide, targets differ) with ep1 generations
    of both, per-file val losses in train_log.jsonl; a one-file run trained on toyl1; an L1 test file."""
    l1v, mtv = note_rows("L1", "val", 6, "v", 2), note_rows("MT", "val", 5, "v", 12)
    l1 = write_jsonl(tmp_path / "toyl1.jsonl", note_rows("L1", "train", 4, "tr", 1) + l1v)
    mt = write_jsonl(tmp_path / "toymt.jsonl", note_rows("MT", "train", 3, "tr", 11) + mtv)
    rp = write_jsonl(tmp_path / "toyrp.jsonl", sft_rows("REPLAY", "train", 2, 5, (40, 60), (30, 90))
                     + sft_rows("REPLAY", "val", 2, 6, (40, 60), (30, 90)))
    test = note_rows("L1", "test", 4, "t", 3)
    tf = write_jsonl(tmp_path / "toyl1test.jsonl", test)
    m = tmp_path / "multi"
    m.mkdir()
    (m / "run_args.json").write_text(json.dumps({"data": [str(l1), str(mt), str(rp)], "batch_order": "shuffled",
                                                 "batch": 64, "micro_tokens": 10_000, "micro_labels": 4_096}))
    write_jsonl(m / "train_log.jsonl", [
        {"event": "start", "attempt": 1, "resume_from": None, "env": {"gpu": "GPU-A"}},
        {"attempt": 1, "step": 0, "epoch": 0.0, "eval_toyl1_token_loss": 2.0, "eval_toyl1_label_tokens": 100,
         "eval_toymt_token_loss": 1.1, "eval_toymt_label_tokens": 90, "eval_toyrp_token_loss": 1.5,
         "eval_toyrp_label_tokens": 80, "val_seconds": 3.0},
        {"attempt": 1, "step": 1, "epoch": 1.0, "eval_toyl1_token_loss": 0.5, "eval_toyl1_label_tokens": 100,
         "eval_toymt_token_loss": 0.3, "eval_toymt_label_tokens": 90, "eval_toyrp_token_loss": 1.6,
         "eval_toyrp_label_tokens": 80, "val_seconds": 3.0},
        {"attempt": 1, "step": 1, "epoch": 1.0, "train_runtime": 60.0, "train_loss": 1.5}])
    for tag, gens in (("toyl1", [(r, gold(r)) for r in l1v]),
                      ("toymt", [(r, shifted(r) if i < 2 else gold(r)) for i, r in enumerate(mtv)]),
                      ("toyl1test", [(r, gold(r)) for r in test])):
        write_jsonl(m / f"gen_ep1_{tag}_greedy.jsonl", [{"id": r["id"], "sample": 0, "gen_ids": g, "eos": True}
                                                        for r, g in gens])
    s = tmp_path / "single"
    s.mkdir()
    (s / "run_args.json").write_text(json.dumps({"data": str(l1), "batch_order": "shuffled", "batch": 64}))
    write_jsonl(s / "train_log.jsonl", [
        {"event": "start", "attempt": 1, "resume_from": None, "env": {"gpu": "GPU-B"}},
        {"attempt": 1, "step": 0, "epoch": 0.0, "eval_token_loss": 2.0, "eval_label_tokens": 100},
        {"attempt": 1, "step": 1, "epoch": 1.0, "eval_token_loss": 0.8, "eval_label_tokens": 100},
        {"attempt": 1, "step": 1, "epoch": 1.0, "train_runtime": 30.0, "train_loss": 1.2}])
    write_jsonl(s / "gen_ep1_toyl1_greedy.jsonl", [{"id": r["id"], "sample": 0, "gen_ids": shifted(r) if i < 3
                                                    else gold(r), "eos": True} for i, r in enumerate(l1v)])
    return {"l1": l1, "mt": mt, "rp": rp, "test": tf, "multi": m, "single": s}


def test_eval_several_files_scores_each_file_alone(mixed_run):
    m = mixed_run["multi"]
    assert EV.main(["--run", str(m), "--data", str(mixed_run["l1"]), "--n-boot", "50"]) == 0
    assert EV.main(["--run", str(m), "--data", str(mixed_run["mt"]), "--n-boot", "50"]) == 0
    l1md, mtmd = (m / "metrics_toyl1.md").read_text(), (m / "metrics_toymt.md").read_text()
    assert not (m / "metrics.md").exists()
    assert "gen_ep1_toyl1_greedy.jsonl" in l1md and "toymt" not in l1md.split("\n", 3)[3]
    assert "| exact window (all notes incl. durations) | 100.0% |" in l1md  # MT generations of the same ids ignored
    assert "| exact window (all notes incl. durations) | 60.0% |" in mtmd  # 2 of 5 shifted
    assert (m / "eval_gen_ep1_toyl1_greedy.tsv").exists() and (m / "eval_gen_ep1_toymt_greedy.tsv").exists()
    # --gen still picks any file: the MT generations scored against the L1 targets of the same ids -- what the old
    # default (every gen_*.jsonl) would have done silently in this directory
    assert EV.main(["--run", str(m), "--data", str(mixed_run["l1"]), "--gen", "gen_ep1_toymt_greedy.jsonl",
                    "--out", str(m / "x.md"), "--n-boot", "50"]) == 0
    assert "| exact window (all notes incl. durations) | 0.0% |" in (m / "x.md").read_text()


def test_compare_several_files_uses_the_file_of_data(mixed_run):
    m, s = mixed_run["multi"], mixed_run["single"]
    assert CMP.main(["--data", str(mixed_run["l1"]), "--runs", str(m), str(s), "--out-name", "cmp.md",
                     "--n-boot", "50"]) == 0
    text = (m / "cmp.md").read_text()
    assert "trained on `toyl1.jsonl` + `toymt.jsonl` + `toyrp.jsonl`, compared through `toyl1.jsonl`" in text
    assert "passes of ≤ 10,000 tokens / 4,096 label tokens" in text
    assert "| multi ep1 | 0.5000 | 100.0" in text and "| single ep1 | 0.8000 | " in text  # its L1 val loss
    assert "| `multi` | 9 / " in text  # train rows of all three files (4 + 3 + 2)
    assert CMP.main(["--data", str(mixed_run["mt"]), "--runs", str(m), "--out-name", "cmp_mt.md", "--n-boot", "50"]) == 0
    text = (m / "cmp_mt.md").read_text()
    assert "compared through `toymt.jsonl`" in text and "| multi ep1 | 0.3000 | 93.3" in text  # F1 (2 of 5 shifted)
    # the test split: generations tagged with the test file; the val loss shown is that of the only L1 file (†)
    assert CMP.main(["--data", str(mixed_run["test"]), "--split", "test", "--runs", str(m), "--out-name",
                     "cmp_test.md", "--n-boot", "50"]) == 0
    text = (m / "cmp_test.md").read_text()
    assert "compared through `toyl1.jsonl`" in text and "| multi ep1 | 0.5000 † | 100.0" in text


def test_compare_several_files_without_a_match_exits(mixed_run, tmp_path):
    other = write_jsonl(tmp_path / "toyother.jsonl", note_rows("L1", "val", 6, "v", 2))
    (mixed_run["multi"] / "run_args.json").write_text(json.dumps(
        {"data": [str(mixed_run["l1"]), str(other), str(mixed_run["rp"])], "batch": 64}))  # two L1 files
    with pytest.raises(SystemExit, match="none has the tag"):
        CMP.main(["--data", str(mixed_run["test"]), "--split", "test", "--runs", str(mixed_run["multi"]),
                  "--out-name", "x.md", "--n-boot", "20"])


# --------------------------------------------------------------------------- smoke verdict


def smoke_dir(tmp_path, three_files, monkeypatch):
    """runs/smoke_s5d/<job> as smoke_s5d.sbatch leaves it (both parts), with numbers that pass: A and B equal, the
    step-0 val losses of the runs on OSCAR, parity steps summing to mt_full's logged label tokens."""
    l1, mt, rp = three_files
    monkeypatch.setattr(SC, "SFT", [str(l1), str(mt)])
    monkeypatch.setattr(SC, "REPLAY", {"r10": str(rp), "r20": str(rp)})
    j = tmp_path / "job"
    tags = ["toyl1", "toymt", "toyrp"]

    def val(vals, secs=30.0):
        return {**{f"eval_{t}_token_loss": v for t, v in zip(tags, vals)}, "val_seconds": secs}

    def train_line(s, att, loss=None):
        return {"attempt": att, "step": s, "epoch": s / 519, "loss": 1.0 - 0.01 * s if loss is None else loss,
                "grad_norm": 0.5, "label_tokens": 5000 + 37 * s, "input_tokens": 30_000 + 101 * s,
                "seconds": 2.0 + 0.0001 * (30_000 + 101 * s)}

    start = {"event": "start", "env": {"gpu": "GPU-X"}}
    v0 = val([2.0149, 1.1464, 1.30])
    v30 = val([1.50, 0.90, 1.32])
    for name, attempts in (("a", [(1, range(1, 31))]), ("b", [(1, range(1, 11)), (2, range(11, 31))])):
        d = j / name
        d.mkdir(parents=True)
        (d / "run_args.json").write_text(json.dumps({"data": [str(l1), str(mt), str(rp)]}))
        lines = []
        for att, steps in attempts:
            lines.append({**start, "attempt": att})
            if att == 1:
                lines.append({"attempt": 1, "step": 0, "epoch": 0.0, **v0})
            lines += [train_line(s, att) for s in steps]
            lines.append({"attempt": att, "step": steps[-1], "epoch": steps[-1] / 519, **(v30 if steps[-1] == 30
                                                                                          else val([1.8, 1.0, 1.31]))})
            lines.append({"event": "end", "attempt": att, "step": steps[-1], "peak_gib": 14.2})
        write_jsonl(d / "train_log.jsonl", lines)
    for t in ("toyl1", "toymt"):
        (j / "a" / f"metrics_{t}.md").write_text("x")
    # parity: steps 1 / 2-10 / 11-20 add up to mt_full's logged label tokens and mean losses
    tok = {1: 26_113, **{s: 14_893 for s in range(2, 10)}, 10: 14_896, **{s: 14_478 for s in range(11, 20)}, 20: 14_485}
    los = {1: 0.9498, **{s: 1.2028 for s in range(2, 11)}, **{s: 1.0720 for s in range(11, 21)}}
    for name in ("fixed", "passes"):
        d = j / name
        d.mkdir()
        lines = [{**start, "attempt": 1}, {"attempt": 1, "step": 0, "epoch": 0.0, "eval_token_loss": 1.1464}]
        lines += [{"attempt": 1, "step": s, "epoch": s / 192, "loss": los[s], "grad_norm": 0.4,
                   "label_tokens": tok[s]} for s in range(1, 21)]
        lines += [{"attempt": 1, "step": 20, "epoch": 20 / 192, "eval_token_loss": 0.95}]
        if name == "passes":
            lines.append({"event": "end", "attempt": 1, "step": 20, "peak_gib": 9.1})
        write_jsonl(d / "train_log.jsonl", lines)
    return j


def edit_log(path: Path, fn):
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    write_jsonl(path, [fn(r) for r in recs])


def test_smoke_check_pass_and_failures(tmp_path, three_files, monkeypatch, capsys):
    j = smoke_dir(tmp_path, three_files, monkeypatch)
    assert SC.main([str(j)]) == 0
    out = capsys.readouterr().out
    assert out.rstrip().endswith("SMOKE PASS") and len(out.splitlines()) <= 30
    assert "fits a 24 GB card" in out and "label tokens of steps 1-30 equal" in out and "min/epoch" in out
    if (ROOT / "runs" / "mt_full" / "train_log.jsonl").exists():
        assert "vs mt_full's train_log" in out and "-> OK" in out.split("vs mt_full")[1].splitlines()[0]
    # the resumed run took another path at step 15
    edit_log(j / "b" / "train_log.jsonl", lambda r: {**r, "loss": r["loss"] + 0.05} if r.get("step") == 15 and "loss" in r else r)
    assert SC.main([str(j)]) == 1 and "resume" in capsys.readouterr().out.splitlines()[-1]
    edit_log(j / "b" / "train_log.jsonl", lambda r: {**r, "loss": r["loss"] - 0.05} if r.get("step") == 15 and "loss" in r else r)
    # too much memory for a 24 GB card
    edit_log(j / "a" / "train_log.jsonl", lambda r: {**r, "peak_gib": 21.5} if r.get("event") == "end" else r)
    assert SC.main([str(j)]) == 1 and "peak GPU memory" in capsys.readouterr().out.splitlines()[-1]
    edit_log(j / "a" / "train_log.jsonl", lambda r: {**r, "peak_gib": 14.2} if r.get("event") == "end" else r)
    # passes put a row into another step
    edit_log(j / "passes" / "train_log.jsonl", lambda r: {**r, "label_tokens": r["label_tokens"] + 7} if r.get("step") == 4 and "loss" in r else r)
    assert SC.main([str(j)]) == 1 and "fixed vs passes" in capsys.readouterr().out.splitlines()[-1]
    assert SC.main([str(tmp_path / "nothing")]) == 1
