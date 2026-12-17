#!/usr/bin/env python
"""S5a: checks and report of the test set -> data/sft/test_set_report.md, plus runs/s5a_checks/ (the answers scored
by scripts/21_eval_sft.py --split test).

The test set (PLAN.md S5a) was made with the v0 scripts and new options only:
  04_make_windows.py / 12_make_windows_mt.py --exclude-files data/index/windows_l1_files.parquet --n-files 100
      --seed 1 --tag test                       -> data/windows/{l1,mt}_test/, data/index/windows_{l1,mt}*_test*
  05_render_l1.py --name l1_test --split test / 12_render_mt.py --name mt_test --split test --no-mido
                                                -> data/out/{l1,mt}_test.jsonl
  20_build_sft.py --datasets l1_test,mt_test --pad-rest -> data/sft/{l1,mt}_test_rest.jsonl
This script only reads those (and the v0 files they are compared with).

Checks (a failure is marked FAIL in the report and the script exits 1):
  1. disjoint: the test lakh_ids share nothing with v0's 5,000 sampled files (windows_l1_files.parquet), the L1 / MT
     v0 windows, every v0 jsonl in data/out and data/sft, MidiCaps' test_set and the 896 MIDI-LLM eval IDs; every
     test lakh_id is a v0 file (MidiCaps train split); L1 and MT test windows come from the same 100 sampled files;
     every row has split "test"; ids unique; the .mid files are under data/windows/{l1,mt}_test/; the data/out and
     data/sft test files have the same ids in the same order.
  2. answers: every row's target (input_ids[n_prompt:]) fed back as its generation (greedy: one per window; sample:
     the same 4 times) and scored by 21_eval_sft.py --split test -> every generation valid, ended with EOS, exact.
  3. caps: every target fits the new-token cap of its generation batch as train/generate.py forms batches (prompts
     longest first, 64 sequences per batch: greedy 64 windows, sample 16; cap = sftdata.max_new_tokens_for(level,
     longest prompt of the batch)); the same for val, for reference.
Report (descriptive, nothing is chosen on it): test vs val (train for reference) -- windows, files, n_bars, notes,
parts (MT), BPM, win_quant, rest bars, instruments, templates, text / MIDI / prompt / label / total tokens, REST rows
-- with a file-level permutation p-value (test and val files relabelled at random, 2,000 times; windows of one file
stay together): the mean for numbers, the total variation distance for categories. Exact duplicates: test (and val)
windows whose target ids equal a v0 train window's (the same music in another Lakh file; not filtered, as in v0).

Usage (midi-data env, repo root): python scripts/24_test_set_report.py
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relabel import sftdata  # noqa: E402

IDX, OUT, SFT = ROOT / "data" / "index", ROOT / "data" / "out", ROOT / "data" / "sft"
LEVELS = {
    "L1": {"windows": IDX / "windows_l1_test.parquet", "files": IDX / "windows_l1_files_test.parquet",
           "out": OUT / "l1_test.jsonl", "sft": SFT / "l1_test_rest.jsonl", "v0_out": OUT / "l1_v0.jsonl",
           "v0_sft": SFT / "l1_v0_rest.jsonl", "win_dir": "data/windows/l1_test/"},
    "MT": {"windows": IDX / "windows_mt_test.parquet", "files": IDX / "windows_mt_files_test.parquet",
           "out": OUT / "mt_test.jsonl", "sft": SFT / "mt_test_rest.jsonl", "v0_out": OUT / "mt_v0.jsonl",
           "v0_sft": SFT / "mt_v0_rest.jsonl", "win_dir": "data/windows/mt_test/"},
}
V0_SAMPLE = IDX / "windows_l1_files.parquet"  # the 5,000 files v0 sampled (04: --n-files 5000 --seed 0)
V0_WINDOWS = (IDX / "windows_l1.parquet", IDX / "windows_mt.parquet")
V0_JSONL = tuple(OUT / f"{n}.jsonl" for n in ("l1_v0", "l1_mido_v0", "mt_v0", "mt_mido_v0")) + tuple(
    SFT / f"{n}{s}.jsonl" for n in ("l1_v0", "l1_mido_v0", "mt_v0", "mt_mido_v0") for s in ("", "_rest"))
FILES, V0 = IDX / "files.parquet", IDX / "v0_files.parquet"
EVAL_IDS = ROOT / "data" / "raw" / "midillm_eval_lakh_ids.txt"
CHECK_DIR = ROOT / "runs" / "s5a_checks"
REPORT = SFT / "test_set_report.md"
LAKH_RE = re.compile(r'"lakh_id":\s*"([0-9a-f]{32})"')
N_PERM = 2000
QS = (0.05, 0.25, 0.5, 0.75, 0.95)


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def lakh_ids_of(path: Path) -> set[str]:
    """lakh_ids of a jsonl (regex per line: the big files are not parsed) or a parquet."""
    if path.suffix == ".parquet":
        return set(pd.read_parquet(path, columns=["lakh_id"]).lakh_id)
    out = set()
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            m = LAKH_RE.search(line[:400])
            if not m:
                raise ValueError(f"{path}: a line without lakh_id")
            out.add(m[1])
    return out


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def target_key(r: dict) -> str:
    return hashlib.sha1(",".join(map(str, r["input_ids"][r["n_prompt"]:])).encode()).hexdigest()


# --------------------------------------------------------------------------- tables


def frame(out_rows: list[dict], sft_rows: list[dict], level: str) -> pd.DataFrame:
    """One row per window: data/out fields + data/sft lengths (joined by id)."""
    sft = {r["id"]: r for r in sft_rows}
    rows = []
    for r in out_rows:
        s, a = sft[r["id"]], r["attrs"]
        n_label = len(s["input_ids"]) - s["n_prompt"]
        rows.append({
            "id": r["id"], "lakh_id": r["lakh_id"], "split": r["split"], "n_bars": r["n_bars"],
            "n_notes": a["n_notes"], "bpm": a["bpm"], "win_quant": a["win_quant"],
            "rest_bars": a["n_rest_bars"] > 0, "template_id": r["template_id"],
            "instrument": a["instrument"] if level == "L1" else None,
            "n_parts": a.get("n_parts", 1), "text_tokens": r["n_text_tokens"], "midi_tokens": r["n_midi_tokens"],
            "prompt_tokens": s["n_prompt"], "label_tokens": n_label, "total_tokens": len(s["input_ids"]),
            "rest_row": n_label > r["n_midi_tokens"] + 1, "pitch_span": a["pitch_max"] - a["pitch_min"],
        })
    return pd.DataFrame(rows)


def perm_p(df: pd.DataFrame, col: str, kind: str, n_perm: int = N_PERM, seed: int = 0) -> tuple[float, float]:
    """(observed statistic, file-level permutation p-value) for test vs val rows of ``df``: kind "mean" = |difference
    of the means| (NaN left out), "tv" = total variation distance of the category shares. The test / val labels of
    whole files are shuffled (as many test files as before), so the windows of one file stay together."""
    files, g = np.unique(df.lakh_id.to_numpy(), return_inverse=True)
    is_test = np.zeros(len(files), bool)
    is_test[g[(df.split == "test").to_numpy()]] = True
    if kind == "mean":
        x = df[col].astype(float).to_numpy()
        ok = ~np.isnan(x)
        per_file = np.stack([np.bincount(g[ok], x[ok], len(files)), np.bincount(g[ok], minlength=len(files))], 1)

        def stat(lab):
            a, b = per_file[lab].sum(0), per_file[~lab].sum(0)
            return abs(a[0] / a[1] - b[0] / b[1])
    else:
        _, c = np.unique(df[col].astype(str).to_numpy(), return_inverse=True)
        per_file = np.zeros((len(files), c.max() + 1))
        np.add.at(per_file, (g, c), 1)

        def stat(lab):
            a, b = per_file[lab].sum(0), per_file[~lab].sum(0)
            return 0.5 * np.abs(a / a.sum() - b / b.sum()).sum()
    obs = stat(is_test)
    rng = np.random.default_rng(seed)
    hits = sum(stat(rng.permutation(is_test)) >= obs - 1e-12 for _ in range(n_perm))
    return float(obs), (1 + hits) / (1 + n_perm)


def numeric_table(df: pd.DataFrame, cols: list[tuple[str, str]]) -> list[str]:
    L = ["| what | split | mean | q5 | q25 | q50 | q75 | q95 | min–max | p (test vs val) |",
         "|---|---|---:|---:|---:|---:|---:|---:|---|---:|"]
    tv = df[df.split.isin(["test", "val"])]
    for col, label in cols:
        _, p = perm_p(tv, col, "mean")
        for k, sp in enumerate(("test", "val", "train")):
            s = df.loc[df.split == sp, col].astype(float)
            q = s.quantile(list(QS))
            L.append(f"| {label if k == 0 else ''} | {sp} | {s.mean():,.3g} | "
                     + " | ".join(f"{x:,.4g}" for x in q) + f" | {s.min():,.4g}–{s.max():,.4g} | "
                     + (f"{p:.2f}" if k == 0 else "") + " |")
    return L


def share_table(df: pd.DataFrame, col: str, label: str, top: int = 8, order=None) -> list[str]:
    tv = df[df.split.isin(["test", "val"])]
    dist, p = perm_p(tv, col, "tv")
    vals = df[col].value_counts()
    keys = list(order) if order is not None else list(vals.index[:top])
    other = [k for k in vals.index if k not in keys]
    L = [f"{label}: total variation distance test vs val {dist:.3f}, permutation p = {p:.2f}.", "",
         "| split | " + " | ".join(str(k) for k in keys) + (" | other |" if other else " |"),
         "|---|" + "---:|" * (len(keys) + bool(other))]
    for sp in ("test", "val", "train"):
        s = df.loc[df.split == sp, col]
        sh = s.value_counts(normalize=True)
        cells = [f"{sh.get(k, 0.0):.1%}" for k in keys] + ([f"{sh[sh.index.isin(other)].sum():.1%}"] if other else [])
        L.append(f"| {sp} ({len(s):,}) | " + " | ".join(cells) + " |")
    return L


# --------------------------------------------------------------------------- checks


def check_disjoint(levels: dict) -> tuple[list[str], list[str]]:
    """(report lines, failures)."""
    L, fails = [], []
    test_ids = {lv: set(d["out"].lakh_id) for lv, d in levels.items()}
    all_test = set().union(*test_ids.values())
    files = {lv: set(pd.read_parquet(LEVELS[lv]["files"], columns=["lakh_id"]).lakh_id) for lv in levels}
    sample = files["L1"]

    def line(what, n):
        """A count that must be 0."""
        if n:
            fails.append(what)
        return f"| {what} | {n:,} | {'ok' if n == 0 else 'FAIL'} |"

    L += ["| check | count | |", "|---|---:|---|"]
    v0_sample = set(pd.read_parquet(V0_SAMPLE, columns=["lakh_id"]).lakh_id)
    L.append(line(f"test files (the 100 sampled, `{LEVELS['L1']['files'].name}`) ∩ v0's 5,000 sampled files "
                  f"(`{V0_SAMPLE.name}`, {len(v0_sample):,})", len(sample & v0_sample)))
    for p in V0_WINDOWS + V0_JSONL:
        ids = lakh_ids_of(p)
        L.append(line(f"test lakh_ids ∩ `{rel(p)}` ({len(ids):,} files)", len(all_test & ids)))
    src = pd.read_parquet(FILES, columns=["lakh_id", "split"]).set_index("lakh_id").split
    mc_test = set(src[src == "test"].index)
    L.append(line(f"test lakh_ids ∩ MidiCaps test_set ({len(mc_test):,} files)", len(all_test & mc_test)))
    eval_ids = {s.strip() for s in EVAL_IDS.read_text().split() if s.strip()}
    L.append(line(f"test lakh_ids ∩ MIDI-LLM eval IDs ({len(eval_ids):,})", len(all_test & eval_ids)))
    v0 = set(pd.read_parquet(V0, columns=["lakh_id"]).lakh_id)
    L.append(line("test lakh_ids not in v0_files (MidiCaps train, v0 filter)", len(all_test - v0)))
    L.append(line("sampled test files: L1 files table ≠ MT files table (symmetric difference)", len(files["L1"] ^ files["MT"])))
    for lv, d in levels.items():
        df = d["out"]
        L.append(line(f"{lv}: windows whose file is not one of the 100 sampled", int((~df.lakh_id.isin(sample)).sum())))
        L.append(line(f"{lv}: rows with split ≠ test (data/out + data/sft)",
                      int((df.split != "test").sum()) + sum(r["split"] != "test" for r in d["sft_rows"])))
        L.append(line(f"{lv}: duplicate ids", int(df.id.duplicated().sum())))
        L.append(line(f"{lv}: .mid not under `{LEVELS[lv]['win_dir']}`",
                      sum(not r["midi_path"].startswith(LEVELS[lv]["win_dir"]) for r in d["out_rows"])))
        n_mid = len(list((ROOT / LEVELS[lv]["win_dir"]).glob("*.mid")))
        L.append(line(f"{lv}: .mid files in `{LEVELS[lv]['win_dir']}` ({n_mid}) ≠ rows ({len(df)})", abs(n_mid - len(df))))
        L.append(line(f"{lv}: data/out vs data/sft id order differs",
                      int([r["id"] for r in d["out_rows"]] != [r["id"] for r in d["sft_rows"]])))
    return L, fails


def check_answers(levels: dict, ev) -> tuple[list[str], list[str]]:
    """Feed the targets back as generations and score them with 21_eval_sft.py --split test."""
    L, fails = [], []
    CHECK_DIR.mkdir(parents=True, exist_ok=True)
    L += ["| data | mode | generations | valid | EOS | exact | metrics |", "|---|---|---:|---:|---:|---:|---|"]
    for lv, d in levels.items():
        path = LEVELS[lv]["sft"]
        tag = sftdata.data_tag(path)
        for mode, k in (("greedy", 1), ("sample", 4)):
            recs = [{"id": r["id"], "sample": s, "gen_ids": r["input_ids"][r["n_prompt"]:], "eos": True}
                    for r in d["sft_rows"] for s in range(k)]
            sftdata.write_jsonl(CHECK_DIR / sftdata.gen_filename("gold", tag, mode), recs)
        out = CHECK_DIR / f"metrics_test_{lv.lower()}.md"
        rc = ev.main(["--run", str(CHECK_DIR), "--data", str(path), "--split", "test", "--gen", f"gen_gold_{tag}_*.jsonl",
                      "--out", str(out), "--n-boot", "200"])
        for mode in ("greedy", "sample"):
            tsv = CHECK_DIR / f"eval_gen_gold_{tag}_{mode}.tsv"
            with tsv.open(newline="") as fh:
                rows = list(csv.DictReader(fh, delimiter="\t"))
            n = len(rows)
            v, e, x = (sum(r[c] == "1" for r in rows) for c in ("valid", "eos", "exact"))
            ok = rc == 0 and n == len(d["sft_rows"]) * (4 if mode == "sample" else 1) and v == e == x == n
            if not ok:
                fails.append(f"answers {lv} {mode}")
            L.append(f"| `{path.name}` | {mode} | {n:,} | {v / n:.1%} | {e / n:.1%} | {x / n:.1%} | "
                     f"`{rel(out)}` {'ok' if ok else 'FAIL'} |")
    return L, fails


def check_caps(levels: dict, val_rows: dict) -> tuple[list[str], list[str]]:
    L, fails = [], []
    L += ["| data | mode | batches | cap per batch (min–max) | answer max | min slack (cap − answer) | answers over the cap |",
          "|---|---|---:|---|---:|---:|---:|"]
    for lv in levels:
        for name, rows in ((LEVELS[lv]["sft"].name, levels[lv]["sft_rows"]), (f"{LEVELS[lv]['v0_sft'].name} val", val_rows[lv])):
            plens = [r["n_prompt"] for r in rows]
            alens = [len(r["input_ids"]) - r["n_prompt"] for r in rows]
            for mode, k in (("greedy", 1), ("sample", 4)):
                caps, over, slack = [], 0, []
                for idx in sftdata.length_batches(plens, max(1, 64 // k)):
                    cap = sftdata.max_new_tokens_for(lv, max(plens[i] for i in idx))
                    caps.append(cap)
                    for i in idx:
                        slack.append(cap - alens[i])
                        over += alens[i] > cap
                if over and "val" not in name:
                    fails.append(f"caps {lv} {mode}")
                L.append(f"| `{name}` | {mode} | {len(caps)} | {min(caps):,}–{max(caps):,} | {max(alens):,} | "
                         f"{min(slack):,} | {over} {'ok' if not over else ('FAIL' if 'val' not in name else '')} |")
    return L, fails


def duplicates(levels: dict, v0_rows: dict) -> list[str]:
    L = ["| level | test windows with a v0 train window's exact target | val windows with a v0 train window's exact target |",
         "|---|---:|---:|"]
    for lv in levels:
        train = {target_key(r) for r in v0_rows[lv] if r["split"] == "train"}
        val = [r for r in v0_rows[lv] if r["split"] == "val"]
        t = sum(target_key(r) in train for r in levels[lv]["sft_rows"])
        v = sum(target_key(r) in train for r in val)
        L.append(f"| {lv} | {t} of {len(levels[lv]['sft_rows'])} ({t / len(levels[lv]['sft_rows']):.1%}) | "
                 f"{v} of {len(val)} ({v / max(len(val), 1):.1%}) |")
    return L


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S5a: test set checks and report")
    ap.parse_args(argv)
    t0 = time.time()
    spec = importlib.util.spec_from_file_location("eval_sft", ROOT / "scripts" / "21_eval_sft.py")
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)

    levels, v0_rows, val_rows, frames = {}, {}, {}, {}
    for lv, p in LEVELS.items():
        out_rows, sft_rows = read_jsonl(p["out"]), read_jsonl(p["sft"])
        levels[lv] = {"out_rows": out_rows, "sft_rows": sft_rows, "out": pd.DataFrame(out_rows)}
        v0_out, v0_rows[lv] = read_jsonl(p["v0_out"]), read_jsonl(p["v0_sft"])
        val_rows[lv] = [r for r in v0_rows[lv] if r["split"] == "val"]
        frames[lv] = pd.concat([frame(out_rows, sft_rows, lv), frame(v0_out, v0_rows[lv], lv)], ignore_index=True)

    disj, f1 = check_disjoint(levels)
    ans, f2 = check_answers(levels, ev)
    caps, f3 = check_caps(levels, val_rows)
    dup = duplicates(levels, v0_rows)
    fails = f1 + f2 + f3

    L = ["# S5a test set — checks and comparison with val", "",
         f"Written by `scripts/24_test_set_report.py` ({time.strftime('%Y-%m-%d')}). **Use once, at the end of S5** "
         "(the final checkpoint, with `l1_full_shuf` ep3 and `mt_full` ep3 as references); nothing is chosen on it. "
         f"Checks: **{'all pass' if not fails else 'FAIL: ' + ', '.join(fails)}**.", ""]
    L += ["## Files", "", "| file | rows / windows | md5 |", "|---|---:|---|"]
    for lv, p in LEVELS.items():
        w = pd.read_parquet(p["windows"])
        f = pd.read_parquet(p["files"])
        L.append(f"| `{rel(p['windows'])}` | {len(w):,} windows from {int((f.n_windows > 0).sum())} of {len(f)} files | "
                 f"`{md5(p['windows'])}` |")
        for key in ("out", "sft"):
            L.append(f"| `{rel(p[key])}` | {len(levels[lv]['out_rows']):,} | `{md5(p[key])}` |")
    L += ["", "Made with (repo root, midi-data env; v0's outputs are untouched):", "", "```bash",
          "nice -n 10 python scripts/04_make_windows.py --exclude-files data/index/windows_l1_files.parquet --n-files 100 --seed 1 --tag test",
          "nice -n 10 python scripts/12_make_windows_mt.py --exclude-files data/index/windows_l1_files.parquet --n-files 100 --seed 1 --tag test",
          "nice -n 10 python scripts/05_render_l1.py --index data/index/windows_l1_test.parquet --name l1_test --split test --no-review",
          "nice -n 10 python scripts/12_render_mt.py --index data/index/windows_mt_test.parquet --name mt_test --split test --no-mido --no-review --l1-jsonl data/out/l1_test.jsonl",
          "nice -n 10 python scripts/20_build_sft.py --datasets l1_test,mt_test --pad-rest",
          "python scripts/24_test_set_report.py", "```", "",
          "The 100 files: `v0_files` (111,329) minus v0's 5,000 sampled files leaves 106,329; pandas samples 100 of "
          "them with seed 1 (the per-file window draws use seed 1 too). Every window rule and the template rule are "
          "v0's. 100 files give 250–300 windows for both L1 and MT, as the card asks (a bigger sample with the same "
          "seed starts with the smaller one; only the window counts were looked at, on a scratch copy).", ""]
    L += ["## 1. Disjoint from everything used so far", ""] + disj + [""]
    L += ["## 2. Answers fed back as generations (`21_eval_sft.py --split test`)", "",
          "Every row's target ids, unchanged, as the generation (greedy: 1 per window; sample: the same 4 times), "
          f"in `{rel(CHECK_DIR)}/` (`gen_gold_*`, `eval_*.tsv`, `metrics_test_*.md`).", ""] + ans + [""]
    L += ["## 3. Answers fit the generation cap of their batch", "",
          "Batches as `train/generate.py` forms them (prompts longest first, 64 sequences per batch); cap = "
          "`sftdata.max_new_tokens_for(level, longest prompt of the batch)` (L1 300; MT 2048 − that prompt, whole "
          "triplets). Val rows of the v0 token files for reference.", ""] + caps + [""]
    L += ["## 4. Distributions: test vs val (train for reference)", "",
          "p = file-level permutation test (the test and val files relabelled at random, "
          f"{N_PERM:,} times; windows of one file stay together): difference in means for numbers, total variation "
          "distance for categories. Descriptive only; about 1 in 20 p-values falls under 0.05 by chance.", ""]
    for lv, df in frames.items():
        files = df.groupby("split").lakh_id.nunique()
        wins = df.split.value_counts()
        L += [f"### {lv}", "", "| split | windows | files | windows per file |", "|---|---:|---:|---:|"]
        L += [f"| {sp} | {wins[sp]:,} | {files[sp]:,} | {wins[sp] / files[sp]:.2f} |" for sp in ("test", "val", "train")]
        L += [""] + share_table(df, "n_bars", "n_bars", order=[1, 2, 3, 4]) + [""]
        if lv == "MT":
            df["parts"] = df.n_parts.clip(upper=8).map(lambda x: "8+" if x == 8 else str(x))
            L += share_table(df, "parts", "parts per window", order=["2", "3", "4", "5", "6", "7", "8+"]) + [""]
        else:
            L += share_table(df, "instrument", "instrument (GM family)", top=7) + [""]
        L += share_table(df, "template_id", "template", order=[0, 1, 2, 3, 4]) + [""]
        cols = [("n_notes", "notes"), ("bpm", "BPM"), ("win_quant", "win_quant"), ("pitch_span", "pitch span"),
                ("text_tokens", "text tokens"), ("midi_tokens", "MIDI tokens"), ("prompt_tokens", "prompt (n_prompt)"),
                ("label_tokens", "label tokens (MIDI + REST + EOS)"), ("total_tokens", "total (input_ids)")]
        if lv == "MT":
            cols.insert(1, ("n_parts", "parts"))
        L += numeric_table(df, cols) + [""]
        L += ["| split | win_quant < 0.9 | windows with a rest bar | rows with REST tokens |", "|---|---:|---:|---:|"]
        for sp in ("test", "val", "train"):
            s = df[df.split == sp]
            L.append(f"| {sp} | {(s.win_quant < 0.9).mean():.1%} | {s.rest_bars.mean():.1%} | {s.rest_row.mean():.1%} |")
        L.append("")
    L += ["## 5. Exact duplicates of training windows (not filtered)", "",
          "Lakh has several files of one song (different md5). A window whose target ids (notes, timing at its BPM, "
          "programs) equal a v0 train window's is the same music the model was trained on. Neither val nor test "
          "removes them (the split is by file, as in v0); the val share is the reference.", ""] + dup + [""]
    REPORT.write_text("\n".join(L), encoding="utf-8")

    print(f"[24] checks: {'all pass' if not fails else 'FAIL ' + ', '.join(fails)}")
    for lv, df in frames.items():
        t, v = df[df.split == "test"], df[df.split == "val"]
        print(f"[24] {lv}: test {len(t)} windows / {t.lakh_id.nunique()} files, val {len(v)} / {v.lakh_id.nunique()}; "
              f"notes q50 {t.n_notes.median():.0f} vs {v.n_notes.median():.0f}; total tokens q50 "
              f"{t.total_tokens.median():.0f} vs {v.total_tokens.median():.0f}")
    print(f"[24] duplicates: " + "; ".join(x.split("|")[1].strip() + ": " + x.split("|")[2].strip() for x in dup[2:]))
    print(f"[24] wrote {rel(REPORT)} and {rel(CHECK_DIR)}/ in {time.time() - t0:.0f} s")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
