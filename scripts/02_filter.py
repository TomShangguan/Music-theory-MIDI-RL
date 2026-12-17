"""T2: v0 filter over data/index/files.parquet (output of scripts/01_build_index.py).

Rules are applied in the order of PLAN.md section 1 "v0 过滤条件", preceded by a parse sanity rule.
Every threshold is a command-line flag.

  0 parse_ok      parse_error is null, and n_note_on - n_unclosed_notes == n_notes. The second part drops
                  the 12 files with an end_of_track event mid-track, where symusic sees a truncated song.
  1 split         split == "train" (this also excludes all 896 MIDI-LLM eval IDs, which are test_set).
  2 time_sig      4/4 occurs in the file (user decision 2026-11-03: meter is checked per window in T4,
                  which cuts windows only inside 4/4 stretches). --whole-file-44 restores the original
                  rule (exactly one time signature, 4/4). A file with NO time-signature event is rejected
                  by default: MidiCaps labels all 16,030 such files "4/4", i.e. only the MIDI default,
                  not evidence of the meter. --allow-missing-timesig accepts them.
  3 tempo         OFF by default (user decision 2026-11-03: T4 requires a constant tempo inside each
                  window). --max-tempos N turns the file-level rule on (original spec value: 1); then a
                  file with no tempo event counts as one tempo (MIDI default 120 BPM) unless
                  --require-tempo-event is given.
  4 quant         OFF by default: on 2026-11-03 the user decided to keep well- and badly-quantized files
                  alike (quant_score stays in the table). --min-quant X turns the rule on (spec value was 0.9).
  5 unclosed      n_unclosed_notes <= --max-unclosed (default 0).
  6 duration      --min-dur <= duration_s <= --max-dur (default 10 s .. 900 s).
  7 nondrum       n_nonDrum_tracks >= --min-nondrum-tracks (default 1).

Outputs (with --limit N the names get a _limitN suffix):
  data/index/v0_files.parquet        kept files, all columns of files.parquet
  data/index/v0_filter_reasons.parquet  every file: lakh_id, split, kept, first_fail, fails ("|"-joined)
  data/index/v0_funnel.md            funnel table (files left after each rule) + flags used

Usage:
  python scripts/02_filter.py --limit 200     # dev: random 200 rows of files.parquet (seed 0)
  python scripts/02_filter.py                 # full
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INDEX_DIR = ROOT / "data" / "index"


def build_rules(df: pd.DataFrame, a: argparse.Namespace) -> list[tuple[str, str, pd.Series]]:
    """[(name, description, pass_mask)] in application order. NA counts as fail."""
    consistent = (df["n_note_on"] - df["n_unclosed_notes"]) == df["n_notes"]
    if a.whole_file_44:
        ts_ok, ts_desc = (df["n_time_sigs"] == 1) & (df["time_sigs"] == "4/4"), "one time signature, 4/4"
    else:
        ts_ok = df["time_sigs"].str.split("|").map(lambda v: isinstance(v, list) and "4/4" in v).astype("boolean")
        ts_desc = "4/4 occurs in the file (meter checked per window in T4)"
    if a.allow_missing_timesig:
        ts_ok = ts_ok | (df["n_time_sigs"] == 0)
    min_tempos = 1 if a.require_tempo_event else 0
    rules = [
        ("parse_ok", "parsed by symusic and mido, note counts consistent",
         df["parse_error"].isna() & consistent),
        ("split", "split == train", df["split"] == "train"),
        ("time_sig", ts_desc + (" (or no time-signature event)" if a.allow_missing_timesig else ""), ts_ok),
        *([("tempo", f"{min_tempos}..{a.max_tempos} distinct tempos",
            df["n_tempos"].between(min_tempos, a.max_tempos))] if a.max_tempos is not None else []),
        *([("quant", f"quant_score >= {a.min_quant}", df["quant_score"] >= a.min_quant)]
          if a.min_quant is not None else []),
        ("unclosed", f"n_unclosed_notes <= {a.max_unclosed}", df["n_unclosed_notes"] <= a.max_unclosed),
        ("duration", f"{a.min_dur} s <= duration_s <= {a.max_dur} s", df["duration_s"].between(a.min_dur, a.max_dur)),
        ("nondrum", f"n_nonDrum_tracks >= {a.min_nondrum_tracks}", df["n_nonDrum_tracks"] >= a.min_nondrum_tracks),
    ]
    return [(n, d, m.fillna(False).astype(bool)) for n, d, m in rules]


def main() -> None:
    ap = argparse.ArgumentParser(description="T2 v0 filter")
    ap.add_argument("--index", type=Path, default=INDEX_DIR / "files.parquet")
    ap.add_argument("--limit", type=int, default=0, help="random sample of N rows (seed 0) for dev runs")
    ap.add_argument("--allow-missing-timesig", action="store_true",
                    help="also accept files with no time-signature event (MIDI default 4/4)")
    ap.add_argument("--whole-file-44", action="store_true",
                    help="original rule: exactly one time signature, 4/4 (default: 4/4 occurs; T4 checks windows)")
    ap.add_argument("--max-tempos", type=int, default=None,
                    help="file-level tempo rule, off by default (T4 checks windows); original spec value 1")
    ap.add_argument("--require-tempo-event", action="store_true",
                    help="reject files with no tempo event (default: they count as 120 BPM)")
    ap.add_argument("--min-quant", type=float, default=None,
                    help="off by default (user decision 2026-11-03); the original spec value was 0.9")
    ap.add_argument("--max-unclosed", type=int, default=0)
    ap.add_argument("--min-dur", type=float, default=10.0)
    ap.add_argument("--max-dur", type=float, default=900.0)
    ap.add_argument("--min-nondrum-tracks", type=int, default=1)
    a = ap.parse_args()

    t0 = time.time()
    df = pd.read_parquet(a.index)
    if a.limit:
        df = df.sample(n=min(a.limit, len(df)), random_state=0).sort_values("path").reset_index(drop=True)
    sfx = f"_limit{a.limit}" if a.limit else ""
    out_files = INDEX_DIR / f"v0_files{sfx}.parquet"
    out_reasons = INDEX_DIR / f"v0_filter_reasons{sfx}.parquet"
    out_funnel = INDEX_DIR / f"v0_funnel{sfx}.md"

    rules = build_rules(df, a)
    names = [n for n, _, _ in rules]
    fail = pd.DataFrame({n: ~m for n, _, m in rules})
    kept = ~fail.any(axis=1)
    first_fail = fail.idxmax(axis=1).where(~kept)  # first True column = first failed rule
    fails = fail.apply(lambda r: "|".join(c for c in names if r[c]), axis=1)

    reasons = pd.DataFrame({
        "lakh_id": df["lakh_id"], "split": df["split"], "kept": kept,
        "first_fail": first_fail.astype("string"), "fails": fails.replace("", pd.NA).astype("string"),
    })
    df[kept].reset_index(drop=True).to_parquet(out_files, index=False)
    reasons.to_parquet(out_reasons, index=False)

    # funnel: cumulative, plus how many each rule rejects on its own (among all files)
    n = len(df)
    lines = [f"# v0 filter funnel ({out_files.name})", "",
             f"- Input `{a.index.relative_to(ROOT) if a.index.is_relative_to(ROOT) else a.index}`: {n:,} rows"
             + (f" (`--limit {a.limit}`, random sample, seed 0)" if a.limit else "") + f"; {time.strftime('%Y-%m-%d')}.",
             "- Flags: " + " ".join(f"--{k.replace('_', '-')}={v}" for k, v in vars(a).items() if k not in ("index", "limit")),
             "", "| # | rule | condition | files left | dropped here | fails this rule (alone) |",
             "|---|---|---|---|---|---|"]
    mask = pd.Series(True, index=df.index)
    prev = n
    short = []
    for i, (name, desc, m) in enumerate(rules):
        mask &= m
        left = int(mask.sum())
        lines.append(f"| {i} | {name} | {desc} | {left:,} | {prev - left:,} | {int((~m).sum()):,} |")
        short.append(f"{name:9s} {left:>8,}  (-{prev - left:,})")
        prev = left
    kept_n = int(kept.sum())
    lines += ["", f"**Kept: {kept_n:,} of {n:,} ({kept_n / max(n, 1):.1%}); "
              f"of the train split: {kept_n / max(int((df['split'] == 'train').sum()), 1):.1%}.**", ""]
    kd = df[kept]
    if kept_n:
        lines += ["Kept files at a glance: "
                  f"median duration {kd['duration_s'].median():.0f} s, median notes {kd['n_notes'].median():.0f}, "
                  f"median non-drum tracks {kd['n_nonDrum_tracks'].median():.0f}, has_drums {kd['has_drums'].mean():.0%}, "
                  f"bpm q5/q50/q95 {kd['bpm'].quantile(0.05):.0f}/{kd['bpm'].median():.0f}/{kd['bpm'].quantile(0.95):.0f}."]
    out_funnel.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"[02] input {n:,} rows -> kept {kept_n:,} ({kept_n / max(n, 1):.1%})")
    for s in short:
        print("[02]   " + s)
    print(f"[02] wrote {out_files.relative_to(ROOT)}, {out_reasons.name}, {out_funnel.name}  ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    sys.exit(main())
