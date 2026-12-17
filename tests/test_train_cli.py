"""S1 pipeline tests without torch: train/generate.py --dry-run -> scripts/21_eval_sft.py, train/sft_lora.py
--dry-run, train/smoke_check.py. Use data/sft/l1_v0.jsonl (S0 output). Run: python -m pytest tests/ -q"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from relabel.sftfmt import EOS, LLAMA_VOCAB_SIZE

ROOT = Path(__file__).resolve().parents[1]
L1 = ROOT / "data" / "sft" / "l1_v0.jsonl"
needs_data = pytest.mark.skipif(not L1.exists(), reason="data/sft/l1_v0.jsonl not built (S0)")


def run(*args, ok=True):
    p = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    if ok:
        assert p.returncode == 0, p.stdout + p.stderr
    return p


def tsv_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


@needs_data
def test_generate_dry_run_is_scored_100(tmp_path):
    for mode in ("greedy", "sample"):
        run("train/generate.py", "--data", L1, "--run", tmp_path, "--mode", mode, "--limit", 5, "--dry-run")
    g = [json.loads(line) for line in (tmp_path / "gen_base_l1_sample.jsonl").read_text().splitlines()]
    assert len(g) == 20 and all(set(r) == {"id", "sample", "gen_ids", "eos"} and r["eos"] for r in g)
    assert [r["sample"] for r in g[:4]] == [0, 1, 2, 3] and g == sorted(g, key=lambda r: (r["id"], r["sample"]))
    meta = json.loads((tmp_path / "gen_meta" / "gen_base_l1_sample.json").read_text())
    assert meta["dry_run"] and meta["samples"] == 4 and meta["windows"] == 5
    run("scripts/21_eval_sft.py", "--run", tmp_path, "--data", L1)
    for name in ("gen_base_l1_greedy", "gen_base_l1_sample"):
        rows = tsv_rows(tmp_path / f"eval_{name}.tsv")
        assert rows and all(r["valid"] == "1" and r["exact"] == "1" for r in rows)
    # existing output is kept unless --overwrite
    p = run("train/generate.py", "--data", L1, "--run", tmp_path, "--mode", "greedy", "--limit", 5, "--dry-run")
    assert "skipped" in p.stdout


def test_generate_max_len_for_caption_rows(tmp_path):
    """--max-new-tokens 2046 --max-len 4096 (the benchmark's setting): exactly 2046 new tokens after any prompt,
    as the constraint benchmark generates; with the default --max-len 2048 the prompt still counts against the cap."""
    data = tmp_path / "bench_v0_t.jsonl"
    rows = [{"id": f"c{i}", "lakh_id": f"c{i}", "split": "eval", "level": "CAP", "format": "caption", "n_bars": None,
             "bpm": None, "win_quant": None, "n_notes": None, "programs": None, "text": "x",
             "input_ids": [128000] + [1000] * (n - 2) + [183282], "n_prompt": n} for i, n in enumerate((100, 150))]
    data.write_text("".join(json.dumps(r) + "\n" for r in rows))
    common = ["train/generate.py", "--data", data, "--split", "eval", "--mode", "sample", "--samples", 1, "--no-eos",
              "--max-new-tokens", 2046, "--dry-run"]
    run(*common, "--run", tmp_path / "a", "--max-len", 4096)
    run(*common, "--run", tmp_path / "b")

    def lengths(d):
        lines = (tmp_path / d / "gen_base_benchv0t_sample.jsonl").read_text().splitlines()
        return [len(json.loads(line)["gen_ids"]) for line in lines]

    assert lengths("a") == [2046, 2046]
    assert lengths("b") == [1896, 1896]  # one batch: 2048 - 150 = 1898, filler of whole triplets
    assert json.loads((tmp_path / "a" / "gen_meta" / "gen_base_benchv0t_sample.json").read_text())["max_len"] == 4096


@needs_data
def test_baseline_mode_drops_notes_after_the_window(tmp_path):
    """The original never stops: no EOS and notes past the window. --baseline still scores the window exactly;
    the SFT mode calls the same generation invalid."""
    rows = []
    with L1.open() as fh:
        for line in fh:
            r = json.loads(line)
            if r["split"] == "val":
                rows.append(r)
            if len(rows) == 3:
                break
    with (tmp_path / "gen_base_l1_greedy.jsonl").open("w") as fh:
        for r in rows:
            gold = r["input_ids"][r["n_prompt"]:]
            assert gold[-1] == EOS
            after = int((r["n_bars"] * 4 * 60 / r["bpm"] + 1) * 100)  # 1 s after the window, in 10 ms
            extra = [LLAMA_VOCAB_SIZE + after, LLAMA_VOCAB_SIZE + 10_050, LLAMA_VOCAB_SIZE + 11_000 + 64]
            fh.write(json.dumps({"id": r["id"], "sample": 0, "gen_ids": gold[:-1] + extra, "eos": False}) + "\n")
    run("scripts/21_eval_sft.py", "--run", tmp_path, "--data", L1, "--out", tmp_path / "base.md", "--baseline")
    assert all(r["valid"] == "1" and r["exact"] == "1" for r in tsv_rows(tmp_path / "eval_gen_base_l1_greedy.tsv"))
    run("scripts/21_eval_sft.py", "--run", tmp_path, "--data", L1, "--out", tmp_path / "sft.md")
    sft = tsv_rows(tmp_path / "eval_gen_base_l1_greedy.tsv")
    assert all(r["valid"] == "0" and "no_eos" in r["errors"] and "onset_outside" in r["errors"] for r in sft)


@needs_data
def test_sft_lora_dry_run(tmp_path):
    p = run("train/sft_lora.py", "--data", L1, "--run", tmp_path / "r", "--dry-run")
    out = p.stdout
    assert "train 14,312 rows, val 279" in out and "micro 16 x accum 4" in out and "224 steps/epoch" in out
    assert "total 672 steps" in out and "OK" in out
    assert "batch order shuffled (epoch 1): 224 steps" in out and "MISMATCH" not in out
    assert not (tmp_path / "r").exists()  # a dry run writes nothing
    p = run("train/sft_lora.py", "--data", L1, "--run", tmp_path / "r", "--dry-run", "--min-win-quant", "0.9")
    assert "train 9,098 rows, val 279" in p.stdout and "143 steps/epoch" in p.stdout
    assert "batch order shuffled (epoch 1): 143 steps" in p.stdout
    p = run("train/sft_lora.py", "--data", L1, "--run", tmp_path / "r", "--dry-run", "--batch-order", "sorted")
    assert "batch order sorted" in p.stdout and "MISMATCH" not in p.stdout


def _fake_smoke(d: Path, a_losses, b1_steps=range(1, 11), b2_steps=range(11, 21), a_val=(1.5, 1.2)):
    """Files of a smoke job as sft_lora.py writes them; a_val = run A's val loss at (step 0, step 20) or None."""
    for sub, recs in (("a", [(1, s, v) for s, v in zip(range(1, 21), a_losses)]),
                      ("b", [(1, s, 3.0) for s in b1_steps] + [(2, s, 2.0) for s in b2_steps])):
        (d / sub).mkdir(parents=True)
        with (d / sub / "train_log.jsonl").open("w") as fh:
            fh.write(json.dumps({"event": "start", "attempt": 1}) + "\n")
            if sub == "a" and a_val:
                fh.write(json.dumps({"attempt": 1, "step": 0, "epoch": 0.0, "eval_token_loss": a_val[0]}) + "\n")
            for att, s, v in recs:
                fh.write(json.dumps({"attempt": att, "step": s, "epoch": s / 224, "loss": v,
                                     "label_tokens": 6400 - 170 * s}) + "\n")
            if sub == "a" and a_val:
                fh.write(json.dumps({"attempt": 1, "step": 20, "epoch": 20 / 224, "eval_token_loss": a_val[1]}) + "\n")
            if sub == "b":
                fh.write(json.dumps({"attempt": 1, "step": 10, "epoch": 10 / 224, "eval_token_loss": 1.3}) + "\n")
    for name, n in (("gen_step20_l1_greedy", 5), ("gen_step20_l1_sample", 20), ("gen_base_l1_greedy", 5)):
        with (d / f"{name}.jsonl").open("w") as fh:
            for i in range(n):
                fh.write(json.dumps({"id": f"w{i // 4}", "sample": i % 4, "gen_ids": [1, 2], "eos": True}) + "\n")
    for m in ("metrics_step20.md", "metrics_base.md"):
        (d / m).write_text("x")


def test_smoke_check(tmp_path):
    _fake_smoke(tmp_path / "ok", [4.0 - 0.1 * i for i in range(20)])
    p = run("train/smoke_check.py", tmp_path / "ok")
    assert "SMOKE PASS" in p.stdout and "1.5000 -> step 20 1.2000 (B at step 10: 1.3000)" in p.stdout
    # train loss rising over length-grouped batches is reported, not judged: the val loss decides
    _fake_smoke(tmp_path / "trainrise", [1.2 + 0.015 * i for i in range(20)])
    p = run("train/smoke_check.py", tmp_path / "trainrise")
    assert "SMOKE PASS" in p.stdout and "6,060 -> 3,170 label tokens per step" in p.stdout
    _fake_smoke(tmp_path / "rise", [4.0 - 0.1 * i for i in range(20)], a_val=(1.2, 1.3))
    p = run("train/smoke_check.py", tmp_path / "rise", ok=False)
    assert p.returncode == 1 and "FAIL (1) val loss falls" in p.stdout
    _fake_smoke(tmp_path / "flat", [4.0 - 0.1 * i for i in range(20)], a_val=(1.2, 1.195))  # < 0.01: noise
    p = run("train/smoke_check.py", tmp_path / "flat", ok=False)
    assert p.returncode == 1 and "FAIL (1) val loss falls" in p.stdout
    _fake_smoke(tmp_path / "noval", [4.0 - 0.1 * i for i in range(20)], a_val=None)  # log of the old script
    p = run("train/smoke_check.py", tmp_path / "noval", ok=False)
    assert p.returncode == 1 and "FAIL (1) run A has no val loss" in p.stdout
    _fake_smoke(tmp_path / "noresume", [4.0 - 0.1 * i for i in range(20)], b2_steps=range(1, 21))
    p = run("train/smoke_check.py", tmp_path / "noresume", ok=False)
    assert p.returncode == 1 and "FAIL (2)" in p.stdout
