#!/usr/bin/env python
"""S0: score MIDI-LLM generations against the SFT targets -> runs/<run>/metrics.md (PLAN.md "SFT 规范" -> 评测).

Reads runs/<run>/gen_*.jsonl (or --gen files) and the token file they were generated from (--data). Gold notes
are decoded from the token file's target ids (input_ids[n_prompt:]) with the same function as the generations
(relabel.sfteval.ids_to_notes), so feeding the targets back scores 100%.

Generation files (written by train/generate.py, S1): one JSON object per line,
    {"id": "<window id>", "gen_ids": [generated ids only -- no prompt; EOS included if produced], "sample": 0}
"sample" is optional. One line per id = greedy; several lines per id = samples (pass rate, pass@k).
Ids are looked up in --data only (L1 and MT window ids can coincide: score each dataset in its own call,
e.g. --gen 'gen_*_mt_*' --out runs/baseline/metrics_mt.md).

Outputs: metrics.md (one section per generation file: validity, note P/R/F1 with and without duration,
exact windows, pass rates, 95% bootstrap CIs over windows, error types, buckets) and eval_<gen name>.tsv
(one row per generation) next to it.
A run trained on several token files (S5d: run_args.json "data" is a list; its directory holds L1 and MT
generations, whose window ids can coincide): without --gen only the generation files tagged with --data
(``gen_<name>_<tag>_<mode>.jsonl``, tag = ``sftdata.data_tag(--data)``) are scored, and the default output is
metrics_<tag>.md, one per --data. Every other run: all gen_*.jsonl and metrics.md, as before.

Usage (midi-data env):
  python scripts/21_eval_sft.py --run runs/l1_full --data data/sft/l1_v0.jsonl
  python scripts/21_eval_sft.py --run runs/baseline --data data/sft/l1_v0.jsonl --gen 'gen_*_l1_*' \\
      --out runs/baseline/metrics_l1.md --baseline
  --baseline: the original model never stops -> EOS not required, notes with onsets outside the window dropped.
  --limit N: only the first N ids (sorted) of each generation file.
  --split S: the split the generations belong to (default val): only the rows of --data with that split are read,
      and a generated id of another split stops the script. S5a test set, only at the very end of S5:
      python scripts/21_eval_sft.py --run runs/<run> --data data/sft/l1_test_rest.jsonl --split test \\
          --gen 'gen_*_l1testrest_*' --out runs/<run>/metrics_test_l1.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relabel.sftdata import data_tag  # noqa: E402
from relabel.sfteval import (  # noqa: E402
    BUCKET_ORDER,
    bootstrap_ci,
    bucket,
    error_summary,
    ids_to_notes,
    score,
    summarize,
)

GEN_RE = re.compile(r"^gen_(?P<name>[^_]+)_(?P<tag>[^_]+)_(?P<mode>greedy|sample)\.jsonl$")
TSV_COLS =("id", "sample", "valid", "eos", "errors", "n_gold", "n_pred", "tp", "tp_dur", "exact", "missing",
            "extra", "wrong_inst", "pitch_octave", "pitch_other", "onset_shift", "dur_wrong")


def _pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f}%"


def _ci(lo_hi) -> str:
    lo, hi = lo_hi
    return "n/a" if lo != lo else f"{100 * lo:.1f}–{100 * hi:.1f}"


def load_data(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["id"] in rows:
                raise SystemExit(f"[21] duplicate id {r['id']} in {path}")
            rows[r["id"]] = r
    return rows


def run_data_files(run: Path) -> list[str]:
    """Token files of a run's run_args.json (train/sft_lora.py): one, several (S5d), or none (no such file)."""
    p = run / "run_args.json"
    d = json.loads(p.read_text()).get("data") if p.exists() else None
    return list(d) if isinstance(d, list) else [d] if d else []


def tagged_gen_files(run: Path, tag: str) -> list[Path]:
    """The run's generation files of token files tagged ``tag`` (train/generate.py names), sorted."""
    return [f for f in sorted(run.glob("gen_*.jsonl")) if (m := GEN_RE.match(f.name)) and m["tag"] == tag]


def load_gen(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            g = json.loads(line)
            if "id" not in g or "gen_ids" not in g:
                raise SystemExit(f"[21] {path.name}:{n}: each line needs 'id' and 'gen_ids'")
            out.append(g)
    return out


def evaluate(gens: list[dict], data: dict[str, dict], gold: dict, baseline: bool, limit: int) -> list[dict]:
    keep = set(sorted({g["id"] for g in gens})[:limit]) if limit else None
    seen: dict[str, int] = defaultdict(int)
    rows = []
    for g in gens:
        rid = g["id"]
        if keep is not None and rid not in keep:
            continue
        r = data[rid]
        sample = int(g.get("sample", seen[rid]))
        seen[rid] += 1
        dec = ids_to_notes(g["gen_ids"], r["bpm"], r["n_bars"], require_eos=not baseline, keep_outside=not baseline)
        rows.append(score(dec, gold[rid], r["level"], id=rid, sample=sample, split=r["split"], bpm=r["bpm"],
                          n_bars=r["n_bars"], n_notes=r["n_notes"], win_quant=r["win_quant"],
                          n_parts=len(r["programs"])))
    return rows


def section(name: str, rows: list[dict], level: str, data: dict, n_boot: int, seed: int) -> list[str]:
    s = summarize(rows)
    ci = bootstrap_ci(rows, n_boot=n_boot, seed=seed)
    splits = defaultdict(set)
    for r in rows:
        splits[r["split"]].add(r["id"])
    n_split = defaultdict(int)
    for r in data.values():
        n_split[r["split"]] += 1
    cover = ", ".join(f"{sp} {len(ids):,}/{n_split[sp]:,}" for sp, ids in sorted(splits.items()))
    sampled = s["k"] > 1
    L = [f"## `{name}` — {s['n_windows']:,} windows × {'up to ' if sampled else ''}{s['k']} "
         f"({'samples' if sampled else 'greedy'}; ids per split: {cover})", "",
         "| metric | value | 95% CI |", "|---|---:|---|"]
    lines = [("valid (structure, EOS, onsets in window)", "valid"), ("ended with EOS", "eos"),
             ("note F1 (onset + pitch + instrument)", "f1"), ("  precision", "precision"), ("  recall", "recall"),
             ("note F1 with duration", "f1_dur"), ("  precision with duration", "precision_dur"),
             ("  recall with duration", "recall_dur"), ("macro F1 (mean per generation)", "macro_f1"),
             ("exact window (all notes incl. durations)", "exact"), ("pass (valid and exact)", "pass")]
    if sampled:
        lines += [(f"pass@{s['k']} (some sample passes)", "pass_any"),
                  ("windows with mixed outcomes (some but not all pass)", "mixed")]
    L += [f"| {label} | {_pct(s[key])} | {_ci(ci[key])} |" for label, key in lines]

    e = error_summary(rows)
    st = ", ".join(f"{k} {v:,}" for k, v in e["structural"].items()) or "none"
    nt = e["notes"]
    sh = ", ".join(f"{k:+d}: {v:,}" for k, v in e["onset_shift"].items()) or "–"
    L += ["", f"Structural problems (generations with each): {st}.", "",
          f"Note errors (gold notes {sum(r['n_gold'] for r in rows):,}, predicted {sum(r['n_pred'] for r in rows):,}): "
          f"onset shifted {nt['onset_shift']:,} (by 1/16s, pred − gold: {sh}); wrong pitch "
          f"{nt['pitch_octave'] + nt['pitch_other']:,} (octave {nt['pitch_octave']:,}); wrong instrument "
          f"{nt['wrong_inst']:,}; missing {nt['missing']:,}; extra {nt['extra']:,}; right note, wrong duration "
          f"{nt['dur_wrong']:,}.", "",
          "| bucket | windows | valid | F1 | F1 with duration | exact | pass |", "|---|---:|---:|---:|---:|---:|---:|"]
    keys = ["bpm", "n_bars", "n_notes", "win_quant"] + (["n_parts"] if level == "MT" else [])
    for key in keys:
        groups = defaultdict(list)
        for r in rows:
            groups[bucket(key, r[key])].append(r)
        for label in BUCKET_ORDER[key]:
            if label in groups:
                b = summarize(groups[label])
                L.append(f"| {key} {label} | {b['n_windows']:,} | {_pct(b['valid'])} | {_pct(b['f1'])} "
                         f"| {_pct(b['f1_dur'])} | {_pct(b['exact'])} | {_pct(b['pass'])} |")
    return L + [""]


def write_tsv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as fh:
        fh.write("\t".join(TSV_COLS) + "\n")
        for r in rows:
            vals = dict(r)
            vals["errors"] = ";".join(f"{k}={v}" for k, v in r["errors"].items())
            vals["onset_shift"] = ";".join(f"{k:+d}={v}" for k, v in r["onset_shift"].items())
            for k in ("valid", "eos", "exact"):
                vals[k] = int(r[k])
            fh.write("\t".join(str(vals[c]) for c in TSV_COLS) + "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S0: score generations against the SFT targets -> metrics.md")
    ap.add_argument("--run", required=True, help="runs/<run> directory (gen_*.jsonl inside)")
    ap.add_argument("--data", required=True, help="data/sft/<name>.jsonl the generations came from")
    ap.add_argument("--gen", nargs="*", default=None, help="generation files or globs inside --run (default "
                    "gen_*.jsonl; a run trained on several token files: gen_*_<tag of --data>_*.jsonl)")
    ap.add_argument("--out", default=None, help="default <run>/metrics.md (<run>/metrics_<tag>.md for a run trained "
                                                "on several token files)")
    ap.add_argument("--baseline", action="store_true", help="original model: no EOS needed, outside notes dropped")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="only the first N ids (sorted) of each generation file")
    ap.add_argument("--split", default="val", help="split of the generated windows (default val; S5a: test): only "
                                                   "these rows of --data are read")
    a = ap.parse_args(argv)
    t0 = time.time()
    run = Path(a.run)
    data_path = Path(a.data)
    tag = data_tag(data_path)
    several = len(run_data_files(run)) > 1
    out = Path(a.out) if a.out else run / (f"metrics_{tag}.md" if several else "metrics.md")

    files: list[Path] = []
    for pat in a.gen or ["gen_*.jsonl"]:
        p = Path(pat)
        hits = [p] if p.is_file() else sorted(run.glob(pat))
        files += [h for h in hits if h not in files]
    if several and not a.gen:  # S5d: L1 and MT generations side by side; only those of --data
        files = tagged_gen_files(run, tag)
    if not files:
        sys.exit(f"[21] no generation files in {run} matching {a.gen or ['gen_*.jsonl']}" if not several or a.gen else
                 f"[21] no generation files of {data_path.name} in {run} (gen_*_{tag}_*.jsonl); --gen picks others")

    all_rows = load_data(data_path)
    data = {k: r for k, r in all_rows.items() if r["split"] == a.split}
    if not data:
        sys.exit(f"[21] no {a.split} rows in {data_path} (splits there: {sorted({r['split'] for r in all_rows.values()})})")
    levels = {r["level"] for r in data.values()}
    if len(levels) != 1:
        sys.exit(f"[21] {data_path} mixes levels {sorted(levels)}")
    level = levels.pop()

    gens = {f: load_gen(f) for f in files}
    need = {g["id"] for gs in gens.values() for g in gs}
    missing = sorted(need - set(all_rows))
    if missing:
        sys.exit(f"[21] {len(missing)} generated ids are not in {data_path} (e.g. {missing[:3]})")
    other = sorted(need - set(data))
    if other:
        sys.exit(f"[21] {len(other)} generated ids are {all_rows[other[0]]['split']} rows of {data_path}, not "
                 f"{a.split} (e.g. {other[:3]}): pass --split")
    gold = {}
    for rid in sorted(need):
        r = data[rid]
        gold[rid] = ids_to_notes(r["input_ids"][r["n_prompt"]:], r["bpm"], r["n_bars"])
        if not gold[rid].valid:
            sys.exit(f"[21] gold target of {rid} does not decode cleanly: {gold[rid].errors} (bug in data/sft?)")

    try:
        data_rel = data_path.resolve().relative_to(ROOT)
    except ValueError:
        data_rel = data_path
    inst = "GM family (16 + drums)" if level == "L1" else "GM program"
    mode = ("**baseline**: EOS not required; notes with onsets outside the window dropped" if a.baseline else
            "SFT: EOS required; onsets outside the window make the generation invalid and count as extra notes")
    L = [f"# Metrics — `{run.name}`", "",
         f"Data `{data_rel}` (level {level}; instruments compared by {inst}). Decoder and metrics "
         f"`relabel/sfteval.py`; notes snapped to the 1/16 grid with each window's BPM. Mode: {mode}. "
         f"95% CI: bootstrap over windows ({a.n_boot:,} resamples, seed {a.seed})."
         + (f" `--limit {a.limit}`." if a.limit else "")
         + (f" Split **{a.split}** (`--split`)." if a.split != "val" else ""), ""]
    report = []
    for f, gs in gens.items():
        rows = evaluate(gs, data, gold, a.baseline, a.limit)
        L += section(f.name, rows, level, data, a.n_boot, a.seed)
        write_tsv(out.parent / f"eval_{f.stem}.tsv", rows)
        s = summarize(rows)
        report.append(f"[21] {f.name}: {s['n_windows']:,} windows x {s['k']}; valid {_pct(s['valid'])}, "
                      f"F1 {_pct(s['f1'])}, F1+dur {_pct(s['f1_dur'])}, exact {_pct(s['exact'])}, pass {_pct(s['pass'])}"
                      + (f", pass@{s['k']} {_pct(s['pass_any'])}" if s["k"] > 1 else ""))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L), encoding="utf-8")
    print("\n".join(report[:25]))
    print(f"[21] wrote {out} (+ eval_*.tsv) in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
