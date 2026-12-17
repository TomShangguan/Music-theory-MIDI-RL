#!/usr/bin/env python
"""Full-data SFT build (2026-12-06): checks and counts after train/jobs/build_all.sbatch <tag>.

The full build runs v0's data pipeline on every eligible file (data/index/v0_files.parquet minus the 100 S5a test files
and the replay val files) instead of v0's 5,000; val stays v0's and the replay rows are drawn as v0's replay_r10.
Reads data/index/windows_{l1,mt}{,_files}_<tag>.parquet, data/out/{l1,mt}_<tag>.jsonl, data/sft/{l1,mt}_<tag>_rest.jsonl,
data/sft/replay_<tag>_r10.jsonl and v0's files; writes data/sft/full_data_<tag>_report.md; exit 1 if a check fails.

Checks (count = 0 everywhere, or "equal"):
  * no L1 / MT / replay row from a test file, a replay val file (L1 / MT), a MidiCaps test_set file, a MIDI-LLM eval id,
    or a caption / benchmark file in data/sft (cap_eval200, bench_v0_*); replay rows not from v0's 5,000 files;
  * the val rows of l1/mt_<tag>_rest.jsonl are v0's val rows, line for line; replay val = v0's replay val;
  * every train row of v0 (l1/mt_v0_rest.jsonl) is in the new file, the same line (the full data contain v0);
  * every row from a file outside v0's 5,000 is train;
  * tag v0chk: the new token files are v0's byte for byte, and the windows tables equal v0's (but for midi_path).
Counts: files, files without a window (why), windows / rows, tokens per epoch (input / label) per file, length
quantiles, steps per epoch at batch 64 and the time at the measured A40 / L40S speeds.

  python scripts/39_full_data_report.py --tag all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IDX, OUT, SFT = ROOT / "data" / "index", ROOT / "data" / "out", ROOT / "data" / "sft"
EVAL_IDS = ROOT / "data" / "raw" / "midillm_eval_lakh_ids.txt"
ID_IN_LINE = re.compile(r'"(?:lakh_id|caption_id)":\s*"([0-9a-f]{32})"')
SPEEDS = {"A40 (sft_v0, 5,078 input tokens/s)": 5078, "L40S (teammate's run, 8,410 input tokens/s)": 8410}
BATCH = 64


def md5(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_ids(p: Path) -> set[str]:
    with p.open(encoding="utf-8") as fh:
        return {m.group(1) for line in fh if (m := ID_IN_LINE.search(line[:400]))}


def scan(p: Path, keep_ids: set[str] | None = None):
    """Stream a token file: per-row (id, lakh_id, split, total length, label length) and the raw lines of ``keep_ids``
    and of every val row."""
    rows, lines = [], {}
    with p.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            rid, lakh, split = r["id"], r["lakh_id"], r["split"]
            n, n_prompt = len(r["input_ids"]), r["n_prompt"]
            rows.append((rid, lakh, split, n, n - n_prompt))
            if split == "val" or (keep_ids is not None and rid in keep_ids):
                lines[rid] = line
    return pd.DataFrame(rows, columns=["id", "lakh_id", "split", "n", "n_label"]), lines


def qline(s: pd.Series) -> str:
    q = s.quantile([0.5, 0.95, 0.99]).tolist()
    return f"{int(s.min()):,} | {q[0]:,.0f} | {q[1]:,.0f} | {q[2]:,.0f} | {int(s.max()):,} | {s.mean():,.1f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    t0 = time.time()
    tag = a.tag
    fails: list[str] = []
    L = [f"# Full-data SFT build `{tag}`: checks and counts", "",
         f"Written by `scripts/39_full_data_report.py --tag {tag}` ({time.strftime('%Y-%m-%d')}), after "
         f"`train/jobs/build_all.sbatch {tag}`. Per-step details: `data/index/windows_l1_{tag}_summary.md`, "
         f"`windows_mt_{tag}_summary.md`, `data/out/l1_{tag}_summary.md`, `data/sft/summary_{tag}_rest.md`, "
         f"`data/sft/summary_replay_{tag}.md`.", ""]

    # ------------------------------------------------------------------ file sets
    v0_files = pd.read_parquet(IDX / "v0_files.parquet", columns=["lakh_id"]).lakh_id
    v0_sample = set(pd.read_parquet(IDX / "windows_l1_files.parquet", columns=["lakh_id"]).lakh_id)
    test = (set(pd.read_parquet(IDX / "windows_l1_files_test.parquet", columns=["lakh_id"]).lakh_id)
            | set(pd.read_parquet(IDX / "windows_mt_files_test.parquet", columns=["lakh_id"]).lakh_id))
    rep_val = {s.strip() for s in (IDX / "replay_val_lakh_ids.txt").read_text().splitlines()
               if s.strip() and not s.startswith("#")}
    split_of = pd.read_parquet(IDX / "files.parquet", columns=["lakh_id", "split"]).set_index("lakh_id").split
    mc_test = set(split_of[split_of != "train"].index)
    eval_ids = {s.strip() for s in EVAL_IDS.read_text().split() if s.strip()}
    caption_files = {p.name: file_ids(p) for p in sorted(SFT.glob("*.jsonl"))
                     if p.name.startswith(("bench_", "cap_"))}

    # ------------------------------------------------------------------ windows
    L += ["## 1. Files and windows", "",
          "| | files in the sample | with ≥ 1 window | windows | windows per file (mean) |", "|---|---:|---:|---:|---:|"]
    why = {}
    for lv in ("l1", "mt"):
        f = pd.read_parquet(IDX / f"windows_{lv}_files_{tag}.parquet")
        w = pd.read_parquet(IDX / f"windows_{lv}_{tag}.parquet", columns=["window_id", "lakh_id"])
        L.append(f"| {lv.upper()} | {len(f):,} | {int((f.n_windows > 0).sum()):,} | {len(w):,} | "
                 f"{len(w) / max(int((f.n_windows > 0).sum()), 1):.2f} |")
        why[lv] = f.loc[f.n_windows == 0, "why_none"].fillna("?").value_counts()
        if tag == "v0chk":  # the windows themselves must be v0's
            for kind in ("", "_files"):
                new = pd.read_parquet(IDX / f"windows_{lv}{kind}_{tag}.parquet")
                old = pd.read_parquet(IDX / f"windows_{lv}{kind}.parquet")
                cols = [c for c in old.columns if c != "midi_path"]
                same = (list(new.columns) == list(old.columns) and len(new) == len(old)
                        and new[cols].reset_index(drop=True).equals(old[cols].reset_index(drop=True)))
                if not same:
                    fails.append(f"windows_{lv}{kind}_{tag}.parquet differs from v0's windows_{lv}{kind}.parquet")
    L += ["", "Files without a window:", "", "| level | reason | files |", "|---|---|---:|"]
    L += [f"| {lv.upper()} | {k} | {v:,} |" for lv, vc in why.items() for k, v in vc.items()]
    L += ["", f"Candidate reject reasons: see the two `windows_*_{tag}_summary.md` (same table as the v0 report).", ""]

    # ------------------------------------------------------------------ token files
    keep = {}
    for lv in ("l1", "mt"):
        with (SFT / f"{lv}_v0_rest.jsonl").open(encoding="utf-8") as fh:
            keep[lv] = {json.loads(line)["id"]: line for line in fh}
    tok, lines = {}, {}
    for lv in ("l1", "mt"):
        tok[lv], lines[lv] = scan(SFT / f"{lv}_{tag}_rest.jsonl", set(keep[lv]))
    rep, rep_lines = scan(SFT / f"replay_{tag}_r10.jsonl")
    v0rep, v0rep_lines = scan(SFT / "replay_r10.jsonl")

    checks: list[tuple[str, int | str]] = []
    lm = set(tok["l1"].lakh_id) | set(tok["mt"].lakh_id)
    rp = set(rep.lakh_id)
    for name, s in (("S5a test files (L1 ∪ MT, 100)", test), ("MidiCaps test_set files", mc_test),
                    ("MIDI-LLM eval ids (896)", eval_ids)):
        checks.append((f"L1 / MT files ∩ {name}", len(lm & s)))
        checks.append((f"replay files ∩ {name}", len(rp & s)))
    checks.append(("L1 / MT files ∩ replay val files (200)", len(lm & rep_val)))
    checks.append(("replay files ∩ v0's 5,000 files", len(rp & v0_sample)))
    for name, s in caption_files.items():
        checks.append((f"L1 / MT / replay files ∩ data/sft/{name} ({len(s):,} files)", len((lm | rp) & s)))
    checks.append(("L1 / MT files not in v0_files.parquet", len(lm - set(v0_files))))
    for lv in ("l1", "mt"):
        t = tok[lv]
        new_val = [lines[lv][i] for i in t.id[t.split == "val"]]
        old_val = [line for line in keep[lv].values() if '"split":"val"' in line[:200]]
        checks.append((f"{lv.upper()}: val rows equal v0's ({len(old_val)}), line for line", "equal" if new_val == old_val
                       else f"differ ({len(new_val)} rows)"))
        old_train = [i for i, line in keep[lv].items() if '"split":"train"' in line[:200]]
        missing = sum(1 for i in old_train if lines[lv].get(i) != keep[lv][i])
        checks.append((f"{lv.upper()}: v0 train rows ({len(old_train):,}) missing or changed", missing))
        outside = t[~t.lakh_id.isin(v0_sample)]
        checks.append((f"{lv.upper()}: rows from files outside v0's 5,000 that are not train", int((outside.split != "train").sum())))
        checks.append((f"{lv.upper()}: duplicate ids", int(t.id.duplicated().sum())))
    new_rv = [rep_lines[i] for i in rep.id[rep.split == "val"]]
    old_rv = [v0rep_lines[i] for i in v0rep.id[v0rep.split == "val"]]
    checks.append(("replay: val rows equal v0's replay_r10 val (200)", "equal" if new_rv == old_rv else "differ"))
    n_rep_tr, n_lm_tr = int((rep.split == "train").sum()), int(sum((tok[lv].split == "train").sum() for lv in tok))
    checks.append(("replay train rows / all train rows (target 10%)", f"{n_rep_tr / (n_rep_tr + n_lm_tr):.2%}"))
    if tag == "v0chk":
        for lv in ("l1", "mt"):
            same = md5(SFT / f"{lv}_{tag}_rest.jsonl") == md5(SFT / f"{lv}_v0_rest.jsonl")
            checks.append((f"{lv}_{tag}_rest.jsonl = {lv}_v0_rest.jsonl byte for byte", "equal" if same else "differ"))
    for name, v in checks:
        if (isinstance(v, int) and v) or (isinstance(v, str) and v.startswith("differ")):
            fails.append(f"{name}: {v}")
    L += ["## 2. Checks", "", "| check | result |", "|---|---|"]
    L += [f"| {k} | {v if isinstance(v, str) else f'{v:,}'}{'' if (v == 0 or v == 'equal' or '%' in str(v)) else ' **FAIL**'} |"
          for k, v in checks]
    L += ["", f"**{'All checks pass.' if not fails else f'{len(fails)} checks FAIL.'}**", ""]

    # ------------------------------------------------------------------ tokens per epoch
    files = {"L1": tok["l1"], "MT": tok["mt"], "replay": rep}
    L += ["## 3. Rows and tokens", "", "| file | train rows | val rows | train input tokens | train label tokens |",
          "|---|---:|---:|---:|---:|"]
    tot_in = tot_lab = tot_rows = 0
    for name, t in files.items():
        tr = t[t.split == "train"]
        tot_in, tot_lab, tot_rows = tot_in + int(tr.n.sum()), tot_lab + int(tr.n_label.sum()), tot_rows + len(tr)
        L.append(f"| {name} | {len(tr):,} | {int((t.split == 'val').sum()):,} | {int(tr.n.sum()):,} | {int(tr.n_label.sum()):,} |")
    L.append(f"| **all** | **{tot_rows:,}** | | **{tot_in:,}** | **{tot_lab:,}** |")
    steps = -(-tot_rows // BATCH)
    L += ["", f"- v0 (sft_v0): 29,493 train rows, 20,890,000 input tokens per epoch, 461 steps per epoch (1,383 in 3 epochs).",
          f"- This build: **{tot_rows / 29_493:.1f}×** the rows and **{tot_in / 20_890_000:.1f}×** the tokens of v0; "
          f"{steps:,} steps per epoch at batch {BATCH} ({steps / 1383:.1f}× sft_v0's whole run).",
          *[f"- One epoch on {k}: about {tot_in / v / 3600:.1f} h." for k, v in SPEEDS.items()], "",
          "Lengths of the train rows (tokens, all of `input_ids`):", "",
          "| file | min | q50 | q95 | q99 | max | mean |", "|---|---:|---:|---:|---:|---:|---:|"]
    L += [f"| {name} | {qline(t[t.split == 'train'].n)} |" for name, t in files.items()]
    L += ["", f"({time.time() - t0:.0f} s)", ""]
    path = SFT / f"full_data_{tag}_report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    print(f"[39] {path.relative_to(ROOT)}: {len(checks)} checks, {len(fails)} failed; train rows {tot_rows:,}, "
          f"input tokens {tot_in:,} ({tot_in / 20_890_000:.1f}x v0), {steps:,} steps/epoch")
    for f in fails:
        print("[39] FAIL", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
