"""S5a test set: --split for scripts/21_eval_sft.py and scripts/22_compare_sft.py (default val = the old behaviour;
--split test scores the test windows, generated from the test token file itself), and the new options of the data
scripts (04/12 --exclude-files and --tag, 05 / 12_render --split, 20 --datasets l1_test,mt_test). Synthetic token
rows: no data files needed. Run: python -m pytest tests/ -q"""

import importlib.util
import json
import random
import sys
from pathlib import Path

import pandas as pd
import pytest

from relabel.sfteval import ENote, notes_to_ids
from relabel.sftfmt import MIDI_BOS

ROOT = Path(__file__).resolve().parents[1]


def _load(file_name: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, ROOT / "scripts" / file_name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = _load("21_eval_sft.py", "eval_sft_s5a")
CMP = _load("22_compare_sft.py", "compare_sft_s5a")


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def toy_rows(split: str, n: int, prefix: str, seed: int) -> list[dict]:
    """L1 token rows of 2-bar windows at 100 BPM (6 notes of program 33 each); win_quant alternates 0.5 / 1.0."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        notes = sorted({ENote(rng.randrange(32), 2, rng.randint(40, 80), 33) for _ in range(6)})
        rows.append({"id": f"{prefix}{i}", "lakh_id": "x", "split": split, "level": "L1", "format": "bars",
                     "n_bars": 2, "bpm": 100, "win_quant": 1.0 if i % 2 else 0.5, "n_notes": len(notes),
                     "programs": [33], "input_ids": [128000, 5, MIDI_BOS] + notes_to_ids(notes, 100), "n_prompt": 3})
    return rows


def gold(r: dict) -> list[int]:
    return r["input_ids"][r["n_prompt"]:]


def shifted(r: dict) -> list[int]:
    """The gold answer with the first onset moved by 150 ms (one 1/16 at 100 BPM): that note is wrong, the window is
    not exact."""
    ids = list(gold(r))
    ids[0] += 15
    return ids


# --------------------------------------------------------------------------- 21_eval_sft.py --split


@pytest.fixture()
def toy_mixed(tmp_path):
    """One token file with train, val and test rows, and a run directory."""
    train, val, test = toy_rows("train", 4, "tr", 1), toy_rows("val", 6, "v", 2), toy_rows("test", 8, "t", 3)
    data = tmp_path / "mixed.jsonl"
    write_jsonl(data, train + val + test)
    run = tmp_path / "run"
    run.mkdir()
    return {"data": data, "run": run, "train": train, "val": val, "test": test, "dir": tmp_path}


def test_eval_split_test_scores_only_the_test_rows(toy_mixed):
    d, run = toy_mixed, toy_mixed["run"]
    write_jsonl(run / "gen_ep3_toytest_greedy.jsonl", [{"id": r["id"], "gen_ids": gold(r)} for r in d["test"]])
    assert EV.main(["--run", str(run), "--data", str(d["data"]), "--split", "test", "--n-boot", "50"]) == 0
    md = (run / "metrics.md").read_text()
    assert "Split **test** (`--split`)." in md
    assert "ids per split: test 8/8" in md  # only the test rows are counted, not train / val
    assert "| note F1 (onset + pitch + instrument) | 100.0% | 100.0–100.0 |" in md
    assert "| pass (valid and exact) | 100.0% |" in md
    tsv = (run / "eval_gen_ep3_toytest_greedy.tsv").read_text().splitlines()
    assert len(tsv) == 9 and {line.split("\t")[0] for line in tsv[1:]} == {r["id"] for r in d["test"]}
    # without --split (= val) the same generations are refused: they are test rows
    with pytest.raises(SystemExit, match="test rows of .* not val"):
        EV.main(["--run", str(run), "--data", str(d["data"]), "--gen", "gen_ep3_toytest_greedy.jsonl",
                 "--out", str(run / "m.md")])


def test_eval_split_default_val_ignores_the_other_rows(toy_mixed):
    """Default --split val on a file with train + val + test rows scores exactly as on a val-only file."""
    d, run = toy_mixed, toy_mixed["run"]
    val_only = d["dir"] / "val_only.jsonl"
    write_jsonl(val_only, d["val"])
    gens = [{"id": r["id"], "gen_ids": gold(r) if i % 3 else shifted(r)} for i, r in enumerate(d["val"])]
    write_jsonl(run / "gen_ep1_toy_greedy.jsonl", gens)
    out = {}
    for name, data, extra in (("mixed", d["data"], []), ("val", val_only, []), ("explicit", d["data"], ["--split", "val"])):
        sub = d["dir"] / name
        sub.mkdir()
        assert EV.main(["--run", str(run), "--data", str(data), "--out", str(sub / "metrics.md"), "--n-boot", "50"]
                       + extra) == 0
        md = (sub / "metrics.md").read_text().splitlines()
        out[name] = (md[3:], (sub / "eval_gen_ep1_toy_greedy.tsv").read_text())  # md[2] names the --data file
        assert "Split **" not in md[2] and "ids per split: val 6/6" in "\n".join(md)
    assert out["mixed"] == out["val"] == out["explicit"]
    assert "| pass (valid and exact) | 66.7% |" in "\n".join(out["val"][0])  # 2 of 6 shifted
    # a file without rows of the split
    with pytest.raises(SystemExit, match="no test rows"):
        EV.main(["--run", str(run), "--data", str(val_only), "--split", "test", "--out", str(run / "x.md")])
    # an id that is in no row at all is still refused as before
    write_jsonl(run / "gen_unknown_greedy.jsonl", [{"id": "nope", "gen_ids": []}])
    with pytest.raises(SystemExit, match="not in"):
        EV.main(["--run", str(run), "--data", str(d["data"]), "--gen", "gen_unknown_greedy.jsonl"])


# --------------------------------------------------------------------------- 22_compare_sft.py --split


def make_run(path, train_file, gens_by_tag, losses=(2.5, 1.0)):
    """A pulled run trained on ``train_file``: run_args.json, train_log.jsonl (val loss at step 0 and after epoch 1)
    and greedy ep1 generation files {data tag: [(row, gen_ids)]}."""
    path.mkdir()
    (path / "run_args.json").write_text(json.dumps({"data": str(train_file), "batch_order": "shuffled", "batch": 64}))
    write_jsonl(path / "train_log.jsonl", [
        {"event": "start", "attempt": 1, "resume_from": None, "env": {"gpu": "GPU-A"}},
        {"attempt": 1, "step": 0, "epoch": 0.0, "eval_token_loss": losses[0], "eval_label_tokens": 100},
        {"attempt": 1, "step": 10, "epoch": 1.0, "eval_token_loss": losses[1], "eval_label_tokens": 100},
        {"attempt": 1, "step": 10, "epoch": 1.0, "train_runtime": 60.0, "train_loss": 1.5}])
    for tag, gens in gens_by_tag.items():
        write_jsonl(path / f"gen_ep1_{tag}_greedy.jsonl",
                    [{"id": r["id"], "sample": 0, "gen_ids": g, "eos": True} for r, g in gens])


@pytest.fixture()
def toy_runs(tmp_path):
    """Two runs trained on toy_train.jsonl (train + val rows), each with val generations (tag toytrain) and test
    generations from the separate test token file toy_test.jsonl (tag toytest); run_b gets 2 test windows wrong."""
    train, val, test = toy_rows("train", 4, "tr", 1), toy_rows("val", 6, "v", 2), toy_rows("test", 8, "t", 3)
    train_file, test_file = tmp_path / "toy_train.jsonl", tmp_path / "toy_test.jsonl"
    write_jsonl(train_file, train + val)
    write_jsonl(test_file, test)
    make_run(tmp_path / "run_a", train_file, {"toytrain": [(r, gold(r)) for r in val],
                                               "toytest": [(r, gold(r)) for r in test]})
    make_run(tmp_path / "run_b", train_file, {"toytrain": [(r, gold(r)) for r in val],
                                               "toytest": [(r, shifted(r) if i < 2 else gold(r))
                                                           for i, r in enumerate(test)]}, losses=(2.5, 0.5))
    return {"dir": tmp_path, "train": train_file, "test": test_file, "runs": [tmp_path / "run_a", tmp_path / "run_b"]}


def row(text, start):
    return next(line for line in text.splitlines() if line.startswith(start))


def test_compare_split_test_uses_the_test_generations(toy_runs):
    t, runs = toy_runs, [str(r) for r in toy_runs["runs"]]
    assert CMP.main(["--data", str(t["test"]), "--split", "test", "--runs", *runs, "--out-name", "cmp_test.md",
                     "--n-boot", "50"]) == 0
    text = (t["runs"][0] / "cmp_test.md").read_text()
    assert text == (t["runs"][1] / "cmp_test.md").read_text()
    assert f"Test windows of `{t['test']}`: all (8)" in text
    assert "trained on `toy_train.jsonl`" in text and "same val targets" not in text
    assert "Split `test` (`--split`): scored once, at the end" in text
    assert "## 1. Val loss and scores per epoch (all test windows)" in text
    assert "Error types (greedy; notes summed over the test windows)" in text
    # scores: run_a = gold everywhere; run_b has 2 of 8 windows wrong
    assert "| 100.0 [100.0–100.0] |" in row(text, "| run_a ep1 |")
    assert "| 75.0 [" in row(text, "| run_b ep1 |")  # greedy exact 6/8
    assert "Δexact" in text and "| run_a − run_b, ep1 | all (8) | greedy |" in text
    # val losses are the runs' own (val windows, not these): marked †
    assert "| 1.0000 † |" in row(text, "| run_a ep1 |") and "| 0.5000 † |" in row(text, "| run_b ep1 |")
    assert "`run_a` 6 windows" in text


def test_compare_default_val_is_unchanged_by_test_generations(toy_runs):
    t, runs = toy_runs, [str(r) for r in toy_runs["runs"]]
    assert CMP.main(["--data", str(t["train"]), "--runs", *runs, "--out-name", "cmp_val.md", "--n-boot", "50"]) == 0
    text = (t["runs"][0] / "cmp_val.md").read_text()
    assert f"Val windows of `{t['train']}`: all (6)" in text and "Test windows" not in text
    assert "Main result = last epoch (choosing the epoch on this val would be optimistic)." in text
    assert "## 1. Val loss and scores per epoch (all val windows)" in text
    # the val generations score 100 on both runs; the val losses are on these windows (no †)
    assert "| 1.0000 | 100.0 [100.0–100.0] |" in row(text, "| run_a ep1 |")
    assert "| 0.5000 | 100.0 [100.0–100.0] |" in row(text, "| run_b ep1 |")
    # explicit --split val gives the same report
    assert CMP.main(["--data", str(t["train"]), "--runs", *runs, "--out-name", "cmp_val2.md", "--n-boot", "50",
                     "--split", "val"]) == 0
    assert (t["runs"][0] / "cmp_val2.md").read_text() == text


def test_compare_split_test_needs_test_generations_and_rows(toy_runs):
    t, runs = toy_runs, [str(r) for r in toy_runs["runs"]]
    for p in t["runs"][1].glob("gen_*_toytest_*.jsonl"):
        p.unlink()
    with pytest.raises(SystemExit, match="no gen_\\*_toytest_\\*.jsonl"):
        CMP.main(["--data", str(t["test"]), "--split", "test", "--runs", *runs, "--out-name", "x.md"])
    with pytest.raises(SystemExit, match="no val rows"):  # the test file has no val rows: --split test is needed
        CMP.main(["--data", str(t["test"]), "--runs", *runs, "--out-name", "x.md"])


# --------------------------------------------------------------------------- 04 / 12: --exclude-files, --tag

W4 = _load("04_make_windows.py", "make_windows_s5a")
W12 = _load("12_make_windows_mt.py", "make_windows_mt_s5a")
IDS = [f"{i:032x}" for i in range(1, 41)]


def test_read_lakh_ids_formats(tmp_path):
    pd.DataFrame({"lakh_id": IDS[:3], "x": [1, 2, 3]}).to_parquet(tmp_path / "a.parquet")
    write_jsonl(tmp_path / "b.jsonl", [{"id": f"{i}_0", "lakh_id": i} for i in IDS[2:5]])
    (tmp_path / "c.txt").write_text(f"# the v0 sample\n{IDS[5]}\n\n{IDS[6]}  # a comment\n")
    got = W4.read_lakh_ids([tmp_path / "a.parquet", tmp_path / "b.jsonl", tmp_path / "c.txt"])
    assert got == set(IDS[:7])
    (tmp_path / "bad.txt").write_text("not-an-md5\n")
    with pytest.raises(ValueError, match="not lakh_ids"):
        W4.read_lakh_ids([tmp_path / "bad.txt"])


def test_sample_v0_excludes_before_sampling():
    v0 = pd.DataFrame({"lakh_id": IDS, "path": [f"p{i}" for i in range(len(IDS))]})
    pool, s = W4.sample_v0(v0, 10, 0)
    assert pool is v0 and list(s.lakh_id) == list(v0.sample(n=10, random_state=0).lakh_id)  # T4's v0 call
    excl = set(v0.sample(n=10, random_state=0).lakh_id)
    pool, s = W4.sample_v0(v0, 8, 1, excl)
    assert len(pool) == 30 and not set(s.lakh_id) & excl
    assert list(s.lakh_id) == list(v0[~v0.lakh_id.isin(excl)].sample(n=8, random_state=1).lakh_id)
    # a bigger sample with the same seed starts with the smaller one (S5a chose --n-files by window counts)
    _, s12 = W4.sample_v0(v0, 12, 1, excl)
    assert list(s12.lakh_id[:8]) == list(s.lakh_id)


V0_FILES = ROOT / "data" / "index" / "v0_files.parquet"


@pytest.mark.skipif(not V0_FILES.exists(), reason="data/index/v0_files.parquet missing (T2)")
def test_mt_sample_is_the_l1_sample():
    """12_make_windows_mt.py's l1_sample == 04_make_windows.py's call with the same --n-files / --seed / exclusions."""
    v0 = pd.read_parquet(V0_FILES, columns=["lakh_id", "path"])
    excl = set(v0.lakh_id.iloc[:500])
    v0_mt, pool, s_mt = W12.l1_sample(1, 30, excl)
    _, s_l1 = W4.sample_v0(v0, 30, 1, excl)
    assert len(v0_mt) == len(v0) and len(pool) == len(v0) - 500
    assert list(s_mt.lakh_id) == list(s_l1.lakh_id) and not set(s_mt.lakh_id) & excl
    _, _, s_v0 = W12.l1_sample(0, 5000)  # v0: T4's 5,000 files
    assert list(s_v0.lakh_id) == list(v0.sample(n=5000, random_state=0).lakh_id)


def test_output_suffix():
    assert W4.output_suffix("", 0) == "" and W4.output_suffix("test", 0) == "_test"
    assert W4.output_suffix("", 200) == "_limit200" and W4.output_suffix("test", 50) == "_test_limit50"


@pytest.mark.parametrize("script", ["04_make_windows.py", "12_make_windows_mt.py"])
def test_exclude_files_needs_a_tag(script, monkeypatch, tmp_path):
    mod = W4 if script.startswith("04") else W12
    monkeypatch.setattr(sys, "argv", [script, "--exclude-files", str(tmp_path / "ids.txt")])
    with pytest.raises(SystemExit, match="needs --tag"):
        mod.main()
    monkeypatch.setattr(sys, "argv", [script, "--tag", "te_st"])
    with pytest.raises(SystemExit, match="letters and digits"):
        mod.main()


# --------------------------------------------------------------------------- 05 / 12_render / 20


def test_render_l1_split_tables():
    r5 = _load("05_render_l1.py", "render_l1_s5a")
    df = pd.DataFrame({"n_bars": [1, 2, 2, 1, 3], "split": ["train", "train", "val", "train", "val"]})
    assert r5._by_split(df, "n_bars").splitlines() == [  # the v0 layout, unchanged
        "| n_bars | train | train share | val | val share |", "|---|---|---|---|---|",
        "| 1 | 2 | 66.7% | 0 | 0.0% |", "| 2 | 1 | 33.3% | 1 | 50.0% |", "| 3 | 0 | 0.0% | 1 | 50.0% |"]
    test = df.assign(split="test")
    assert r5._by_split(test, "n_bars", splits=("test",)).splitlines()[:3] == [
        "| n_bars | test | test share |", "|---|---|---|", "| 1 | 2 | 40.0% |"]


@pytest.mark.parametrize("script,argv,msg", [
    ("05_render_l1.py", ["--split", "val"], "bypass the hash split"),
    ("12_render_mt.py", ["--split", "train"], "bypass the hash split"),
    ("12_render_mt.py", ["--name", "mt_test"], "change --name and --mido-name together"),
])
def test_render_refuses_ambiguous_names(script, argv, msg, monkeypatch):
    mod = _load(script, script.replace(".py", "_s5a_cli"))
    monkeypatch.setattr(sys, "argv", [script] + argv)
    with pytest.raises(SystemExit, match=msg):
        mod.main()


def test_build_sft_test_group(monkeypatch, tmp_path):
    b20 = _load("20_build_sft.py", "build_sft_s5a")
    assert b20.V0_DATASETS == ("l1_v0", "l1_mido_v0", "mt_v0", "mt_mido_v0")
    assert b20.DATASETS["l1_test"] == ("L1", "bars", None) and b20.DATASETS["mt_test"] == ("MT", "bars", None)
    monkeypatch.setattr(sys, "argv", ["20_build_sft.py", "--datasets", "l1_v0,l1_test"])
    with pytest.raises(SystemExit, match="separate runs"):
        b20.main()
    # the test group's summary: a test column, no per-run training table
    st = [("test", 1.0, 30, 100, 40, 10), ("test", 0.5, 31, 120, 50, 11)]
    built = {"l1_test": {"stats": st, "ids": ["a_0", "b_0"], "file": "data/sft/l1_test_rest.jsonl", "md5": "m"}}
    info = {"pad_rest": True, "tokenizer": "tok.json", "orig": "l1_test 2/2", "cross": "–", "limit_note": "",
            "group": "test"}
    b20.write_summary(tmp_path / "s.md", built, info)
    text = (tmp_path / "s.md").read_text()
    assert text.startswith("# SFT token files: test set (S5a)")
    assert "| file | rows | test | level | format | md5 |" in text
    assert "| `data/sft/l1_test_rest.jsonl` | 2 | 2 | L1 | bars | `m` |" in text
    assert "| l1_test | 120 | – | 0 |" in text and "Training tokens per epoch" not in text
    assert "--split test" in text
