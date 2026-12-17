"""T5: render the L1 windows as text, split train/val, write the jsonl, summary, review sample and data card.

Input : data/index/windows_l1.parquet (T4, one row per window), the window .mid files (data/windows/l1/),
        relabel/textfmt.py (T3), the Llama 3.2 tokenizer.json (HF cache or --tokenizer).
Output: data/out/l1_v0.jsonl          one line per window (fields below)
        data/out/l1_v0_summary.md     counts and distributions
        data/out/l1_v0_review.md      20 random samples for a manual check (10 win_quant >= 0.9, 10 < 0.9)
        data/out/README.md            data card
(with --limit N: a seeded random sample of N windows, files named *_limitN.*)

Per window:
  * template: ONE template, template_id = sha256("l1_v0/template:" + window_id) mod 5 (reproducible, ~1/5 each).
  * text: notes read from the window .mid (tpq = out_tpq = 480), rendered with
    relabel.textfmt.notes_to_text(notes, {program, bpm, n_bars, tpq: out_tpq}, template_id).
  * split: val if sha256("l1_v0/split:" + lakh_id) mod 10000 < 200 (2%), else train; all windows of a file
    share the file's split.
  * checks, as ASSERTIONS (T4 already passed all of them; a failure here is a bug): the .mid header
    (tpq, one non-drum track, program, tempo == bpm, 4/4 only); the .mid notes are already quantized
    and their count == n_notes; text_to_notes(text, out_tpq) == quantize(notes, out_tpq, n_bars, out_tpq);
    the body has n_bars bars; n_rest_bars and instrument match the index; Llama 3.2 tokens of the chosen
    text <= --max-text-tokens (400) and inside T4's [min, max] over the 5 templates; n_midi_tokens ==
    3 * n_notes <= 1500 and text + MIDI <= 2048; every lakh_id is in MidiCaps' train split and not a
    MIDI-LLM eval ID; no lakh_id in both train and val.
    Every failure is written to logs/05_failures*.tsv and the script exits 1 WITHOUT writing outputs
    (nothing is dropped silently).
  * win_quant is recorded in attrs, never filtered on (user decision, 2026-11-03).

jsonl fields: id (= window_id), lakh_id, split, level ("L1"), template_id, start_bar, n_bars, text,
  midi_path (relative to CSCI2470), n_text_tokens (chosen template, no special tokens), n_midi_tokens,
  attrs {program, instrument, bpm, n_notes, pitch_min, pitch_max, n_rest_bars, win_quant, n_merged,
  src_track, start_tick, src_tpq}.

Test set (S5a): --index windows_l1_test.parquet --name l1_test --split test --no-review writes data/out/l1_test.jsonl
and l1_test_summary.md only: every line gets split "test"; template_id keeps the l1_v0 rule and salt; the checks are
the same; README.md (the v0 data card) is written only with the default --name.

Full-data build (2026-12-06, all eligible files instead of v0's 5,000): --index windows_l1_all.parquet --name l1_all
--val-only-from data/index/windows_l1_files.parquet --no-review. A file not listed in --val-only-from (lakh_ids: a
.parquet / .jsonl with lakh_id, or text with one id per line) is always train; the hash rule above still decides among
the listed ones, so val keeps exactly v0's files and windows. Template rule and salt stay l1_v0's.

Usage:
  nice -n 10 python scripts/05_render_l1.py --limit 200      # dev
  nice -n 10 python scripts/05_render_l1.py                  # all windows
  nice -n 10 python scripts/05_render_l1.py --index data/index/windows_l1_test.parquet --name l1_test \\
      --split test --no-review                               # S5a test set
  python scripts/05_render_l1.py --index data/index/windows_l1_all.parquet --name l1_all \\
      --val-only-from data/index/windows_l1_files.parquet --no-review   # full data (OSCAR: train/jobs/build_all.sbatch)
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

import pandas as pd
import symusic
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relabel.textfmt import (  # noqa: E402
    N_TEMPLATES,
    STEPS_PER_BAR,
    STEPS_PER_BEAT,
    TEMPLATES,
    instrument_name,
    notes_to_text,
    parse_body,
    quantize,
    text_to_notes,
)
from relabel.tokens import find_tokenizer  # noqa: E402

INDEX = ROOT / "data" / "index" / "windows_l1.parquet"
FILES = ROOT / "data" / "index" / "files.parquet"
EVAL_IDS = ROOT / "data" / "raw" / "midillm_eval_lakh_ids.txt"
OUT_DIR = ROOT / "data" / "out"
LOG_DIR = ROOT / "logs"

NAME = "l1_v0"
LEVEL = "L1"
TEMPLATE_SALT = f"{NAME}/template"
SPLIT_SALT = f"{NAME}/split"
SPLIT_MOD = 10_000
MAX_MIDI_TOKENS = 1500
MAX_TOTAL_TOKENS = 2048
QUANT_OK = 0.9  # win_quant threshold used for reporting / the review sample only (not a filter)


def stable_hash(salt: str, key: str) -> int:
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:16], 16)


def rel(path: Path) -> str:
    """``path`` relative to CSCI2470 when it is inside, else as given."""
    p = Path(path).resolve()
    return str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(path)


def pick_template(window_id: str) -> int:
    return stable_hash(TEMPLATE_SALT, window_id) % N_TEMPLATES


def pick_split(lakh_id: str, val_bp: int, val_only: set[str] | None = None) -> str:
    """val by the hash rule; with ``val_only`` (--val-only-from) a file outside that set is always train."""
    if val_only is not None and lakh_id not in val_only:
        return "train"
    return "val" if stable_hash(SPLIT_SALT, lakh_id) % SPLIT_MOD < val_bp else "train"


def read_ids(path) -> set[str]:
    """lakh_ids of a .parquet (``lakh_id`` column), .jsonl (``lakh_id`` key) or text file (one id per line)."""
    p = Path(path)
    if p.suffix == ".parquet":
        got = set(pd.read_parquet(p, columns=["lakh_id"]).lakh_id.astype(str))
    elif p.suffix == ".jsonl":
        with p.open(encoding="utf-8") as fh:
            got = {json.loads(line)["lakh_id"] for line in fh if line.strip()}
    else:
        got = {s.split("#", 1)[0].strip() for s in p.read_text(encoding="utf-8").splitlines()} - {""}
    if not got or any(not re.fullmatch(r"[0-9a-f]{32}", s) for s in got):
        sys.exit(f"[05] {p}: no lakh_ids, or entries that are not md5s")
    return got


# --------------------------------------------------------------------------- one window

def render_window(r, val_bp: int, split: str | None = None,
                  val_only: set[str] | None = None) -> tuple[dict | None, list[tuple[str, str]]]:
    """(record without token counts, [(check, detail), ...]) for one index row; ``split`` (--split) replaces the
    train/val hash; ``val_only`` (--val-only-from) sends every file outside it to train."""
    fails: list[tuple[str, str]] = []
    tpq, n_bars, program, bpm = int(r.out_tpq), int(r.n_bars), int(r.program), int(r.bpm)
    sc = symusic.Score(str(ROOT / r.midi_path))
    tracks = [t for t in sc.tracks if len(t.notes)]
    header = {
        "tpq": int(sc.ticks_per_quarter), "n_tracks": len(tracks),
        "is_drum": [bool(t.is_drum) for t in tracks], "program": [int(t.program) for t in tracks],
        "tempos": [round(float(t.qpm), 3) for t in sc.tempos],
        "time_sigs": [(int(t.numerator), int(t.denominator)) for t in sc.time_signatures],
    }
    # tempo: the unrounded qpm, as T4's verify_window: a .mid stores microseconds per quarter, so 254 BPM reads back as
    # 254.0005 (60e6 / 236,220), which the 3-decimal rounding above turns into 254.001 (2026-12-06 full-data build)
    if (header["tpq"] != tpq or header["n_tracks"] != 1 or header["is_drum"] != [False]
            or header["program"] != [program] or len(header["tempos"]) != 1
            or abs(float(sc.tempos[0].qpm) - bpm) > 1e-3 or header["time_sigs"] != [(4, 4)]):
        fails.append(("mid_header", json.dumps(header)))
        return None, fails

    # (pitch, start, dur) in quantize's order: by (start, pitch, dur)
    notes = sorted(((int(n.pitch), int(n.time), int(n.duration)) for n in tracks[0].notes),
                   key=lambda x: (x[1], x[0], x[2]))
    q = [tuple(x) for x in quantize(notes, tpq, n_bars, tpq)]
    if len(notes) != int(r.n_notes):
        fails.append(("mid_n_notes", f"{len(notes)} notes in .mid, index says {r.n_notes}"))
    if q != notes:
        fails.append(("mid_not_quantized", f"quantize changes {len(set(q) ^ set(notes))} notes"))

    template_id = pick_template(r.window_id)
    meta = {"program": program, "bpm": bpm, "n_bars": n_bars, "tpq": tpq}
    text = notes_to_text(notes, meta, template_id)
    back = [tuple(x) for x in text_to_notes(text, tpq)]
    if back != q:
        fails.append(("round_trip", f"text gives {len(back)} notes, quantize gives {len(q)}; "
                                    f"{len(set(back) ^ set(q))} differ"))
    body_bars, _ = parse_body(text, tpq)
    if body_bars != n_bars:
        fails.append(("body_bars", f"body has {body_bars} bars, n_bars={n_bars}"))

    bar_ticks = STEPS_PER_BAR * tpq // STEPS_PER_BEAT
    n_rest_bars = n_bars - len({s // bar_ticks for _, s, _ in notes})
    if n_rest_bars != int(r.n_rest_bars):
        fails.append(("n_rest_bars", f"{n_rest_bars} != index {r.n_rest_bars}"))
    inst = instrument_name(program, False)
    if inst != r.instrument:
        fails.append(("instrument", f"{inst} != index {r.instrument}"))
    n_midi = int(r.n_midi_tokens)
    if n_midi != 3 * len(notes) or n_midi > MAX_MIDI_TOKENS:
        fails.append(("midi_tokens", f"n_midi_tokens={n_midi}, notes={len(notes)}"))

    wq = None if pd.isna(r.win_quant) else round(float(r.win_quant), 6)
    pitches = [p for p, _, _ in notes]
    rec = {
        "id": r.window_id, "lakh_id": r.lakh_id, "split": split or pick_split(r.lakh_id, val_bp, val_only),
        "level": LEVEL,
        "template_id": template_id, "start_bar": int(r.start_bar), "n_bars": n_bars, "text": text,
        "midi_path": r.midi_path, "n_text_tokens": None, "n_midi_tokens": n_midi,
        "attrs": {
            "program": program, "instrument": inst, "bpm": bpm, "n_notes": len(notes),
            "pitch_min": min(pitches) if pitches else None, "pitch_max": max(pitches) if pitches else None,
            "n_rest_bars": n_rest_bars, "win_quant": wq, "n_merged": int(r.n_raw_notes) - len(notes),
            "src_track": int(r.src_track), "start_tick": int(r.start_tick), "src_tpq": int(r.src_tpq),
        },
    }
    return rec, fails


# --------------------------------------------------------------------------- markdown helpers

def _q(s: pd.Series, qs=(0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)) -> str:
    s = s.dropna().astype(float)
    if s.empty:
        return "(no values)"
    v = s.quantile(list(qs))
    return ("| " + " | ".join(f"q{int(q * 100)}" for q in qs) + " |\n|" + "---|" * len(qs) + "\n| "
            + " | ".join(f"{x:.4g}" for x in v) + " |")


def _vc(s: pd.Series, top: int = 20, sort_index: bool = False) -> str:
    vc = s.value_counts(dropna=False)
    if sort_index:
        vc = vc.sort_index()
    n = max(len(s), 1)
    lines = ["| value | count | share |", "|---|---|---|"]
    lines += [f"| {k} | {c:,} | {c / n:.1%} |" for k, c in vc.head(top).items()]
    if len(vc) > top:
        rest = int(vc.iloc[top:].sum())
        lines.append(f"| (other {len(vc) - top}) | {rest:,} | {rest / n:.1%} |")
    return "\n".join(lines)


def _by_split(df: pd.DataFrame, col: str, sort_index: bool = True, splits=("train", "val")) -> str:
    ct = pd.crosstab(df[col], df["split"])
    for s in splits:
        if s not in ct:
            ct[s] = 0
    ct = ct[list(splits)]
    if not sort_index:
        ct = ct.loc[df[col].value_counts().index]
    lines = [f"| {col} | " + " | ".join(f"{s} | {s} share" for s in splits) + " |", "|---|" + "---|---|" * len(splits)]
    tot = ct.sum()
    for k, row in ct.iterrows():
        lines.append(f"| {k} | " + " | ".join(f"{row[s]:,} | {row[s] / max(tot[s], 1):.1%}" for s in splits) + " |")
    return "\n".join(lines)


def flatten(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame([{k: v for k, v in r.items() if k != "attrs"} | r["attrs"] for r in records])
    df["win_quant"] = df["win_quant"].astype(float)
    return df


# --------------------------------------------------------------------------- reports

def write_summary(df: pd.DataFrame, path: Path, info: dict) -> None:
    n_lt = int((df.win_quant < QUANT_OK).sum())
    splits = info.get("splits", ("train", "val"))
    rule = (f"split = `{info['split']}` for every line (`--split`)" if info.get("split") else
            f"split = val if sha256(\"{SPLIT_SALT}:\" + lakh_id) mod {SPLIT_MOD} < {info['val_bp']}"
            + (f" and the file is one of the {info['val_only'][1]:,} listed in `{info['val_only'][0]}` "
               "(`--val-only-from`; every other file is train)" if info.get("val_only") else ""))
    L = [f"# {info.get('title', 'L1 v0')} summary ({info['jsonl']})", "",
         f"- {info['date']}; input `{info['index']}` ({info['n_index']:,} rows{info['limit_note']}); "
         f"{info['elapsed_s']:.0f} s.",
         f"- **{len(df):,} lines** written; **assertion failures: 0** (round trip, .mid header/notes, "
         f"token budgets, split checks).",
         f"- tokenizer: `{info['tokenizer']}` (Llama 3.2, counted without special tokens).",
         f"- template_id = sha256(\"{TEMPLATE_SALT}:\" + id) mod {N_TEMPLATES}; {rule}.", ""]
    files = df.groupby("split").lakh_id.nunique()
    wins = df.split.value_counts()
    L += ["## split", "", "| split | windows | files | windows share |", "|---|---|---|---|"]
    L += [f"| {s} | {wins.get(s, 0):,} | {files.get(s, 0):,} | {wins.get(s, 0) / len(df):.2%} |" for s in splits]
    L += ["", f"lakh_ids in both splits: {info['overlap']} (must be 0). "
          "All lakh_ids are in MidiCaps' train split; none is a MIDI-LLM eval ID.", ""]
    L += ["## template_id", "", _by_split(df, "template_id", splits=splits), ""]
    L += ["## instrument (GM family)", "", _by_split(df, "instrument", sort_index=False, splits=splits), ""]
    L += ["## n_bars", "", _by_split(df, "n_bars", splits=splits), ""]
    L += ["## notes per window", "", _q(df.n_notes), "", "median by n_bars: "
          + ", ".join(f"{k} bar(s): {v:.0f}" for k, v in df.groupby("n_bars").n_notes.median().items()), ""]
    L += ["## text tokens (chosen template, no special tokens)", "", _q(df.n_text_tokens), "",
          f"- max {int(df.n_text_tokens.max())} (budget 400); text + MIDI tokens max "
          f"{int((df.n_text_tokens + df.n_midi_tokens).max())} (budget 2048).",
          "- median by template: " + ", ".join(f"{k}: {v:.0f}" for k, v in df.groupby("template_id").n_text_tokens.median().items()), ""]
    L += ["## MIDI tokens (anticipation, 3 per note)", "", _q(df.n_midi_tokens), ""]
    L += ["## bpm (integer)", "", _q(df.bpm), ""]
    L += ["## pitch range", "", "pitch_min:", "", _q(df.pitch_min), "", "pitch_max:", "", _q(df.pitch_max), "",
          "span (pitch_max - pitch_min):", "", _q(df.pitch_max - df.pitch_min), ""]
    L += ["## n_rest_bars (bars with no new onset; text writes `rest`)", "",
          _vc(df.n_rest_bars.astype(str) + " of " + df.n_bars.astype(str), sort_index=True), ""]
    L += ["## win_quant (share of source onsets within +-1/32 beat of the 1/16 grid) -- recorded, not filtered", "",
          _q(df.win_quant), "",
          f"- win_quant < {QUANT_OK}: **{n_lt:,} ({n_lt / len(df):.1%})**; "
          + ", ".join(f"{s} {(df[df.split == s].win_quant < QUANT_OK).mean():.1%}" for s in splits) + ".",
          f"- win_quant null (no source onset inside the window; all notes started just before it): "
          f"{int(df.win_quant.isna().sum())}.", ""]
    L += ["## n_merged (= n_raw_notes - n_notes)", "",
          "Positive: source notes merged or dropped by quantization (e.g. a fast run squeezed onto one 1/16). "
          "Negative: notes that start just before the window (within 1/32 note) round onto bar 1, beat 1; "
          "n_raw_notes only counts onsets inside the window.", "",
          "| n_merged | count | share |", "|---|---|---|"]
    vc = df.n_merged.clip(-3, 5).value_counts().sort_index()
    L += [f"| {({-3: '<= -3', 5: '>= 5'}).get(k, k)} | {c:,} | {c / len(df):.1%} |" for k, c in vc.items()] + [""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def raw_path(lakh_id: str) -> str:
    return f"data/raw/midicaps/lmd_full/{lakh_id[0]}/{lakh_id}.mid"


def write_review(df: pd.DataFrame, records: dict, path: Path, seed: int, n_each: int = 10) -> list[str]:
    good = df[df.win_quant >= QUANT_OK]
    bad = df[df.win_quant < QUANT_OK]
    pick_g = good.sample(n=min(n_each, len(good)), random_state=seed).sort_values("id")
    pick_b = bad.sample(n=min(n_each, len(bad)), random_state=seed).sort_values("id")
    L = ["# L1 v0 manual review (20 samples)", "",
         f"Random sample (seed {seed}): {len(pick_g)} windows with `win_quant >= {QUANT_OK}` (R01-R{len(pick_g):02d}) "
         f"and {len(pick_b)} with `win_quant < {QUANT_OK}`. All paths are relative to `CSCI2470/`.", "",
         "How to check each sample:", "",
         "1. Open the window `.mid` (MuseScore, a DAW, or any MIDI viewer). `Bar 1` in the text = bar 1 of the window `.mid`.",
         "2. Read the text: `Name+octave@beat (duration in beats)`, C4 = MIDI 60, beats start at 1, 1/16 grid. "
         "Every note of the `.mid` should be in the text (same bar, beat, pitch, length), nothing extra; "
         "bars without a new onset say `rest`. Instrument, tempo and number of bars should match.",
         "3. Optional, mainly for the `< 0.9` group: open the source file at `start_bar` (track `src_track`) and see "
         "what quantization changed (triplets / fast runs pushed onto the 1/16 grid, sometimes into chords).", "",
         "Tick the box if text and `.mid` agree; write a note otherwise.", ""]
    ids = []
    for group, part in ((f"win_quant >= {QUANT_OK}", pick_g), (f"win_quant < {QUANT_OK}", pick_b)):
        L += [f"## {group}", ""]
        for _, r in part.iterrows():
            i = len(ids) + 1
            ids.append(r.id)
            rec = records[r.id]
            a = rec["attrs"]
            L += [f"### R{i:02d} `{r.id}`", "",
                  f"- [ ] text matches the .mid -- note: ",
                  f"- split {rec['split']}, template {rec['template_id']}, {a['instrument']} (program {a['program']}), "
                  f"{a['bpm']} BPM, {rec['n_bars']} bar(s), {a['n_notes']} notes, pitch {a['pitch_min']}-{a['pitch_max']}, "
                  f"rest bars {a['n_rest_bars']}, **win_quant {a['win_quant']:.3f}**, n_merged {a['n_merged']}, "
                  f"{rec['n_text_tokens']} text tokens",
                  f"- window: `{rec['midi_path']}`",
                  f"- source: `{raw_path(rec['lakh_id'])}` track {a['src_track']}, bar {rec['start_bar']} "
                  f"(tick {a['start_tick']} at tpq {a['src_tpq']}), {rec['n_bars']} bar(s)", "",
                  "```text", rec["text"], "```", ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return ids


def write_readme(df: pd.DataFrame, path: Path, info: dict) -> None:
    n = len(df)
    wins = df.split.value_counts()
    files = df.groupby("split").lakh_id.nunique()
    n_lt = int((df.win_quant < QUANT_OK).sum())
    example = df.sort_values("id").iloc[0]
    tmpl_rows = []
    for t, tmpl in enumerate(TEMPLATES):
        tmpl_rows.append(f"| {t} | `{tmpl}` | {int((df.template_id == t).sum()):,} |")
    inst = df.instrument.value_counts()
    L = [f"# L1 v0: note-level text-to-MIDI pairs from Lakh MIDI", "",
         f"`{info['jsonl']}`: **{n:,} pairs** ({wins.get('train', 0):,} train / {wins.get('val', 0):,} val) of "
         "exact note-level text and a single-track MIDI window of 1-4 bars. Built for fine-tuning MIDI-LLM on an "
         "exact text-to-MIDI mapping (CSCI2470 course project). Generated "
         f"{info['date']} by `scripts/05_render_l1.py`; numbers below are computed from the file.", "",
         "Example line (abridged):", "", "```json",
         json.dumps({"id": example.id, "lakh_id": example.lakh_id, "split": example.split, "level": "L1",
                     "template_id": int(example.template_id), "start_bar": int(example.start_bar),
                     "n_bars": int(example.n_bars),
                     "text": example.text if len(example.text) < 160 else example.text[:157] + "...",
                     "midi_path": example.midi_path, "n_text_tokens": int(example.n_text_tokens),
                     "n_midi_tokens": int(example.n_midi_tokens), "attrs": {"...": "..."}}, ensure_ascii=False),
         "```", ""]
    L += ["## Source and licence", "",
          "- MIDI: the [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/) (`lmd_full`, Raffel 2016), "
          "**CC-BY 4.0**, as redistributed with [MidiCaps](https://huggingface.co/datasets/amaai-lab/MidiCaps) "
          "(Melechovsky et al. 2024; captions/metadata **CC BY-SA 4.0**). File ID `lakh_id` = the md5 in the file name.",
          "- Only files in MidiCaps' **train** split are used. MidiCaps' `test_set` files (16,838, 10%) are excluded "
          "entirely; they contain all 896 MIDI-LLM evaluation IDs (`data/raw/midillm_eval_lakh_ids.txt`), "
          "so neither appears here (checked by the script).",
          "- MidiCaps captions are **not** used; every text here is generated from the notes.",
          "- Re-distributing this data: keep the CC-BY attribution to Lakh MIDI; if MidiCaps metadata is included, "
          "CC BY-SA applies to it.", ""]
    L += ["## How it was built", "",
          "1. `01_build_index.py`: per-file statistics for all 168,385 MidiCaps MIDI files.",
          "2. `02_filter.py` (v0 filter): MidiCaps train split; a 4/4 time signature occurs in the file; no unclosed "
          "notes; 10 s - 15 min; at least one non-drum track; parse OK -> 111,329 files. Quantization quality is "
          "**not** filtered on.",
          "3. `04_make_windows.py`: 5,000 files sampled (seed 0); up to 3 non-overlapping windows per file -> "
          "14,591 windows from 4,884 files. A window is one non-drum track, 1-4 bars lying entirely inside a 4/4 "
          "stretch (bars counted from that time-signature event), constant tempo (integer BPM), 4-48 notes after "
          "quantization, every note < 10 s, and text <= 400 Llama 3.2 tokens under all 5 templates. "
          "The window `.mid` is written from the quantized notes: tpq 480, integer BPM, 4/4, one track with the "
          "source GM program, velocity 80 (L1 has no dynamics).",
          "4. `05_render_l1.py`: one template per window, text rendered from the window `.mid`, train/val split, "
          "and all checks repeated as assertions (0 failures).", ""]
    L += ["## Notation", "",
          "- Pitch: `name + octave`, MIDI 60 = **C4**; sharps only (C, C#, D, D#, E, F, F#, G, G#, A, A#, B).",
          "- Time: 4/4 only. `@beat` is the onset inside the bar, beats start at **1**, on a **1/16-note grid** "
          "(1, 1.25, 1.5, ..., 4.75). `(duration)` is in beats, a multiple of 0.25, at least 0.25. A note is written "
          "in the bar of its onset; its duration may cross the bar line; notes are cut at the window end.",
          "- Order: by (beat, pitch) inside a bar. A bar with no new onset is written `rest` (even if a long note "
          "from the previous bar still sounds).",
          "- Instrument: GM program // 8 -> 16 lowercase family names (piano, chromatic percussion, organ, guitar, "
          "bass, strings, ensemble, brass, reed, pipe, synth lead, synth pad, synth effects, ethnic, percussive, "
          "sound effects). No drum tracks in L1. The `.mid` keeps the exact program.",
          "- Tempo: integer BPM (the same value is in the text and the `.mid`).",
          "- Text and `.mid` agree exactly: `relabel.textfmt.text_to_notes(text, 480)` returns the `.mid` notes "
          "(pitch, start tick, duration ticks). Full rules: `docs/text_format.md`.", ""]
    L += ["## Text format and templates", "",
          "The body is fixed and is the only part the parser reads: "
          "`Bar 1: C4@1 (1), E4@2 (1), G4@3 (2). Bar 2: rest. ...`. "
          "Only the opening phrase varies across 5 templates. Each window appears **once**, with "
          f"`template_id = sha256(\"{TEMPLATE_SALT}:\" + id) mod 5` (repeating one MIDI window under 5 texts "
          "would invite overfitting).", "",
          "| id | template | lines |", "|---|---|---|"] + tmpl_rows + [""]
    L += ["## Fields (`l1_v0.jsonl`, one JSON object per line)", "",
          "| field | meaning |", "|---|---|",
          "| `id` | window ID `<lakh_id>_<k>` (k = 0..2, the k-th window kept from that file) |",
          "| `lakh_id` | source file (md5); `data/raw/midicaps/lmd_full/<first char>/<lakh_id>.mid` |",
          f"| `split` | `train` / `val`, by file: val if `sha256(\"{SPLIT_SALT}:\" + lakh_id) mod {SPLIT_MOD} < {info['val_bp']}` (2%) |",
          "| `level` | `\"L1\"` (one track, 1-4 bars, note-level) |",
          "| `template_id` | 0-4, see the table above |",
          "| `start_bar` | first bar of the window in the source file, 1-based, counting bars of all meters from the start |",
          "| `n_bars` | 1-4 |",
          "| `text` | the prompt: template prefix + exact note body |",
          "| `midi_path` | target MIDI, relative to the project root (`data/windows/l1/<id>.mid`) |",
          "| `n_text_tokens` | Llama 3.2 tokens of `text`, without BOS/special tokens (<= 400) |",
          "| `n_midi_tokens` | anticipation (MIDI-LLM) tokens of the `.mid`: 3 per note, no special tokens (<= 144) |",
          "| `attrs.program` | GM program 0-127 of the source track (kept in the `.mid`) |",
          "| `attrs.instrument` | family name used in the text |",
          "| `attrs.bpm` | integer tempo |",
          "| `attrs.n_notes` | notes in the window after quantization (4-48) |",
          "| `attrs.pitch_min`, `attrs.pitch_max` | lowest / highest MIDI pitch (for future range constraints) |",
          "| `attrs.n_rest_bars` | bars written as `rest` |",
          f"| `attrs.win_quant` | share of the source onsets inside the window that lie within +-1/32 beat of the 1/16 grid; "
          f"**recorded, not filtered**; null for {int(df.win_quant.isna().sum())} windows whose notes all start just before the window |",
          "| `attrs.n_merged` | `n_raw_notes - n_notes`: >0 notes merged/dropped by quantization; <0 notes from just before "
          "the window rounded onto bar 1, beat 1 |",
          "| `attrs.src_track` | track index in the source file (symusic order) |",
          "| `attrs.start_tick` | window start in source ticks |",
          "| `attrs.src_tpq` | ticks per quarter of the source file |", "",
          "Model tokens are not stored; each training pipeline (MIDI-LLM, Text2midi) converts text and `.mid` itself.", ""]
    L += ["## Statistics", "",
          f"- train {wins.get('train', 0):,} windows / {files.get('train', 0):,} files; val {wins.get('val', 0):,} "
          f"windows / {files.get('val', 0):,} files; no file in both.",
          f"- n_bars 1/2/3/4: " + " / ".join(f"{int((df.n_bars == b).sum()):,}" for b in (1, 2, 3, 4)) + ".",
          f"- notes per window: median {df.n_notes.median():.0f}, q95 {df.n_notes.quantile(.95):.0f}, max {df.n_notes.max()}.",
          f"- text tokens: median {df.n_text_tokens.median():.0f}, max {df.n_text_tokens.max()}; "
          f"text + MIDI max {int((df.n_text_tokens + df.n_midi_tokens).max())} (budget 2048).",
          f"- BPM {df.bpm.min()}-{df.bpm.max()} (median {df.bpm.median():.0f}).",
          "- instruments: " + ", ".join(f"{k} {v / n:.0%}" for k, v in inst.head(6).items()) + ", others "
          f"{inst.iloc[6:].sum() / n:.0%}.",
          f"- `win_quant < {QUANT_OK}`: **{n_lt:,} ({n_lt / n:.1%})**.",
          f"- details: `{info['summary']}`; 20 samples for a manual check: `{info['review']}`.", ""]
    L += ["## Known limitations", "",
          f"- **Quantization.** All notes are snapped to a 1/16 grid and the text describes the snapped notes "
          f"(the `.mid` is written from them, so text and MIDI agree). For {n_lt / n:.1%} of the windows "
          f"(`win_quant < {QUANT_OK}`) the snapping moved noticeably many notes, so the target differs from the "
          "original performance. Triplets and fast runs/grace notes can be pushed onto the same 1/16 and become "
          "chords (seen in MuseScore spot checks). For a cleaner subset, filter on `attrs.win_quant` "
          "(and/or `attrs.n_merged`).",
          "- **No triplets / swing / other meters.** 4/4 only; durations are multiples of a 1/16.",
          "- **No dynamics or expression.** Velocity is fixed at 80; no pedal, pitch bend or controllers.",
          "- **Single track, no drums.** L1 windows are one non-drum track taken out of context; accompaniment is not "
          "included.",
          "- **Duplicates.** Lakh contains many versions of the same song; they are not de-duplicated, so near-identical "
          "windows can appear in both train and val (the split is by file, not by song).",
          "- **Sampling.** Windows come from 5,000 of the 111,329 v0 files (seed 0), at most 3 per file, chosen at random; "
          "the 400-token text budget favours windows with fewer notes (candidates above ~32 notes can exceed it and "
          "were replaced by other candidates; max 48 notes).",
          "- **Tokenizer.** Token counts use the original `meta-llama/Llama-3.2-1B` `tokenizer.json` (gated, needs "
          "Meta's licence). MIDI-LLM only adds MIDI tokens to that vocabulary, so plain-text counts should be the same, "
          "but this is not yet verified against MIDI-LLM's own tokenizer.",
          "- **Source metadata.** Time signatures and tempos come from the MIDI events; files without any time-signature "
          "event were excluded, not assumed 4/4.", ""]
    L += ["## Reproduce", "",
          "Environment: conda env `midi-data` (Python 3.11), `pip install -r requirements-data.txt`; MidiCaps unpacked "
          "in `data/raw/midicaps/`; Llama 3.2 `tokenizer.json` in the HF cache (or pass `--tokenizer PATH`).", "",
          "```bash",
          "nice -n 10 python scripts/01_build_index.py",
          "nice -n 10 python scripts/02_filter.py",
          "nice -n 10 python scripts/04_make_windows.py",
          "nice -n 10 python scripts/05_render_l1.py",
          "```", "",
          "Each script takes `--limit N` for a dev run. Seeds and hash salts are fixed, so the output is deterministic.", ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description="T5: render L1 jsonl + split + summary/review/data card")
    ap.add_argument("--limit", type=int, default=0, help="dev run on a seeded random sample of N windows")
    ap.add_argument("--seed", type=int, default=0, help="for --limit and the review sample")
    ap.add_argument("--val-bp", type=int, default=200, help=f"val share in 1/{SPLIT_MOD} (default 200 = 2%%)")
    ap.add_argument("--tokenizer", default=None, help="Llama 3.2 tokenizer.json (default: HF cache)")
    ap.add_argument("--max-text-tokens", type=int, default=400)
    ap.add_argument("--index", default=None, help="windows parquet (default: data/index/windows_l1.parquet)")
    ap.add_argument("--name", default=NAME, help=f"output name: data/out/<name>.jsonl, ... (default {NAME}; the "
                                                 "template rule and salt stay l1_v0's); README.md only with the default")
    ap.add_argument("--split", default=None, help="write this split on every line instead of the train/val hash "
                                                  "(S5a: test)")
    ap.add_argument("--no-review", action="store_true", help="do not write <name>_review.md")
    ap.add_argument("--val-only-from", default=None, metavar="PATH",
                    help="lakh_ids that may be val (.parquet / .jsonl with lakh_id, or text); every other file is "
                         "train (full-data build: data/index/windows_l1_files.parquet = v0's 5,000 files)")
    a = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_]+", a.name) or (a.split is not None and not re.fullmatch(r"[a-z]+", a.split)):
        sys.exit(f"[05] bad --name {a.name!r} or --split {a.split!r}")
    if a.split in ("train", "val"):
        sys.exit("[05] --split train/val would bypass the hash split; leave --split out for train/val")
    if a.split and a.val_only_from:
        sys.exit("[05] --split and --val-only-from exclude each other")
    val_only = read_ids(a.val_only_from) if a.val_only_from else None
    a.tokenizer = a.tokenizer or find_tokenizer()
    if not a.tokenizer or not Path(a.tokenizer).exists():
        sys.exit("[05] Llama 3.2 tokenizer.json not found; download meta-llama/Llama-3.2-1B tokenizer files "
                 "or pass --tokenizer PATH")
    t0 = time.time()
    sfx = f"_limit{a.limit}" if a.limit else ""
    index = Path(a.index).resolve() if a.index else INDEX
    v0_name = a.name == NAME

    idx = pd.read_parquet(index)
    n_index = len(idx)
    if a.limit:
        idx = idx.sample(n=min(a.limit, len(idx)), random_state=a.seed)
    idx = idx.sort_values("window_id").reset_index(drop=True)
    print(f"[05] {len(idx):,} windows from {rel(index)} ({n_index:,} rows); tokenizer {a.tokenizer}", flush=True)

    records: list[dict] = []
    fails: list[tuple[str, str, str]] = []
    every = max(len(idx) // 5, 1)
    for i, r in enumerate(idx.itertuples(index=False), 1):
        try:
            rec, f = render_window(r, a.val_bp, a.split, val_only)
        except Exception as ex:  # noqa: BLE001  -- reported, never swallowed
            rec, f = None, [("error", f"{type(ex).__name__}: {ex}")]
        fails += [(r.window_id, c, d) for c, d in f]
        if rec is not None:
            records.append(rec)
        if i % every == 0 or i == len(idx):
            print(f"[05] {i:,}/{len(idx):,} rendered  failures={len(fails)}  {time.time() - t0:.0f}s", flush=True)

    # text tokens of the chosen template (batch), checked against the budget and T4's 5-template range
    tok = Tokenizer.from_file(a.tokenizer)
    enc = tok.encode_batch([rec["text"] for rec in records], add_special_tokens=False)
    rng = idx.set_index("window_id")[["n_text_tokens_min", "n_text_tokens_max"]]
    for rec, e in zip(records, enc):
        n_tok = len(e.ids)
        rec["n_text_tokens"] = n_tok
        lo, hi = rng.loc[rec["id"]]
        if n_tok > a.max_text_tokens or not lo <= n_tok <= hi:
            fails.append((rec["id"], "text_tokens", f"{n_tok} tokens; budget {a.max_text_tokens}; T4 range [{lo}, {hi}]"))
        if n_tok + rec["n_midi_tokens"] > MAX_TOTAL_TOKENS:
            fails.append((rec["id"], "total_tokens", f"{n_tok} + {rec['n_midi_tokens']} > {MAX_TOTAL_TOKENS}"))

    # split / leakage checks
    df = flatten(records) if records else pd.DataFrame(columns=["id", "lakh_id", "split"])
    split_of = df.groupby("lakh_id").split.nunique()
    both = sorted(split_of[split_of > 1].index)
    fails += [(lid, "split_overlap", "lakh_id in train and val") for lid in both]
    src = pd.read_parquet(FILES, columns=["lakh_id", "split"]).set_index("lakh_id").split
    not_train = sorted(set(df.lakh_id) - set(src[src == "train"].index))
    fails += [(lid, "not_midicaps_train", f"split={src.get(lid, 'missing')}") for lid in not_train]
    eval_ids = {s.strip() for s in EVAL_IDS.read_text().split() if s.strip()}
    fails += [(lid, "midillm_eval_id", "") for lid in sorted(set(df.lakh_id) & eval_ids)]

    if fails:
        fpath = LOG_DIR / f"05_failures{'' if v0_name else '_' + a.name}{sfx}.tsv"
        with fpath.open("w", encoding="utf-8") as fh:
            fh.write("id\tcheck\tdetail\n")
            fh.writelines(f"{w}\t{c}\t{d}\n" for w, c, d in fails)
        print(f"[05] ASSERTION FAILURES: {len(fails)} in {len({w for w, _, _ in fails})} windows/files "
              f"-> {fpath.relative_to(ROOT)}; by check {dict(Counter(c for _, c, _ in fails))}")
        print("[05] nothing written to data/out/ (a failure here is a bug: T4 already passed these checks)")
        return 1
    assert len(records) == len(idx), (len(records), len(idx))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl = OUT_DIR / f"{a.name}{sfx}.jsonl"
    with jsonl.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
    summary = OUT_DIR / f"{a.name}{sfx}_summary.md"
    review = OUT_DIR / f"{a.name}{sfx}_review.md"
    readme = OUT_DIR / f"README{sfx}.md"
    info = {"jsonl": str(jsonl.relative_to(ROOT)), "summary": str(summary.relative_to(ROOT)),
            "review": str(review.relative_to(ROOT)), "index": rel(index),
            "n_index": n_index, "limit_note": f"; --limit {a.limit}, seed {a.seed}" if a.limit else "",
            "date": time.strftime("%Y-%m-%d"), "tokenizer": a.tokenizer, "val_bp": a.val_bp,
            "overlap": len(both), "elapsed_s": time.time() - t0}
    if a.split:
        info.update(split=a.split, splits=(a.split,))
    if val_only is not None:
        info["val_only"] = (rel(Path(a.val_only_from)), len(val_only))
    if not v0_name:
        info["title"] = f"L1 {a.name}"
    write_summary(df, summary, info)
    written = [summary.name]
    if not a.no_review:
        review_ids = write_review(df, {rec["id"]: rec for rec in records}, review, a.seed)
        written.append(f"{review.name} ({len(review_ids)} samples)")
    if v0_name:  # the data card describes v0; another --name never touches it
        write_readme(df, readme, info)
        written.append(readme.name)

    # read the jsonl back and re-check the acceptance numbers from the file itself
    back = pd.read_json(jsonl, lines=True)
    tr, va = set(back[back.split == "train"].lakh_id), set(back[back.split == "val"].lakh_id)
    assert len(back) == len(idx) and back.id.is_unique and not (tr & va)
    assert a.split is None or set(back.split) == {a.split}

    wins = df.split.value_counts()
    files = df.groupby("split").lakh_id.nunique()
    print(f"[05] wrote {jsonl.relative_to(ROOT)} ({len(back):,} lines), {', '.join(written)}")
    print(f"[05] assertion failures: 0; lakh_ids in both splits: {len(tr & va)}")
    print("[05] " + "; ".join(f"{s} {wins.get(s, 0):,} windows / {files.get(s, 0):,} files" if k == 0 else
                              f"{s} {wins.get(s, 0):,} / {files.get(s, 0):,}"
                              for k, s in enumerate(info.get("splits", ("train", "val")))))
    print(f"[05] templates {df.template_id.value_counts().sort_index().to_dict()}")
    print(f"[05] text tokens q50={df.n_text_tokens.median():.0f} max={df.n_text_tokens.max()}; "
          f"text+MIDI max={int((df.n_text_tokens + df.n_midi_tokens).max())}; "
          f"win_quant<{QUANT_OK}: {(df.win_quant < QUANT_OK).mean():.1%}")
    print(f"[05] done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
