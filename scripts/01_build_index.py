"""T1: build the per-file index of MidiCaps / Lakh MIDI files.

One row per MIDI under data/raw/midicaps/lmd_full/, written to data/index/files.parquet,
plus a column-distribution summary in data/index/files_summary.md.

Parsing:
  * symusic is the main parser (tpq, notes, tracks, tempos, time signatures, seconds).
  * symusic silently DROPS a note_on that never gets a matching note_off (it pairs FIFO per
    (MIDI track, channel, pitch); a note_off on another channel/track does not close it), so it
    cannot report unclosed notes. mido is therefore run on every file for exactly one thing:
    n_unclosed_notes = (#note_on with velocity > 0) - (#pairs matched per track/channel/pitch).
    As a cross-check, n_note_on - n_unclosed_notes should equal symusic's n_notes. On the full set it
    fails on 12 files: they have an end_of_track meta event in the middle of a track, where symusic
    stops reading (per the MIDI spec) but mido keeps going, so symusic sees a truncated song.

Column conventions (see files_summary.md for the distributions):
  lakh_id           md5 from the file name
  path              relative to data/raw/midicaps/, e.g. lmd_full/0/<md5>.mid
  split             "train" / "test" from train.json's test_set; null if the file is not in train.json
  tpq               ticks per quarter note
  duration_s        end of the last note, in seconds (0 if the file has no notes)
  n_tracks          symusic tracks (split by MIDI track x channel x program) that have >= 1 note
  n_nonDrum_tracks  those of them that are not drums
  n_notes           notes kept by symusic (i.e. properly closed notes)
  n_time_sig_events raw count of time-signature events
  n_time_sigs       distinct time signatures in effect before the last note ends (0 = none in file)
  time_sigs         those values in order of first appearance, joined by "|", e.g. "4/4" or "4/4|3/4"
  n_tempo_events    raw count of tempo events
  n_tempos          distinct tempos (qpm rounded to 0.01) in effect before the last note ends
  bpm               dominant tempo (covers the most ticks up to the last note end), qpm rounded to
                    0.01; 120.0 if the file has no tempo event (MIDI default)
  has_drums         some drum track has >= 1 note
  n_note_on         note_on events with velocity > 0 (mido)
  n_unclosed_notes  note_on events never closed on the same track/channel/pitch (mido)
  quant_score       share of note onsets within +-tpq/32 ticks of the 1/16-note grid (null if no notes)
  quant_score_shifted, quant_shift_ticks
                    diagnostic only (not in the spec): the best quant_score over a global shift of the
                    grid by 0..tpq/4-1 ticks, and that shift. Catches files that are quantized but whose
                    notes all sit a constant number of ticks off the grid (shift 0 wins ties).
  parse_error       null on success; otherwise "symusic: ..." and/or "mido: ..."

"Same-tick" tempo / time-signature events are collapsed (the last one wins) before counting
distinct values, and events that start at or after the last note's end are ignored.

Usage:
  python scripts/01_build_index.py --limit 200          # dev run -> data/index/files_limit200.*
  nice -n 10 python scripts/01_build_index.py           # full run -> data/index/files.parquet
                                                        # (~9 min at 9 workers; default is half the cores)
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import mido
import numpy as np
import pandas as pd
import symusic

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "midicaps"
INDEX_DIR = ROOT / "data" / "index"


# --------------------------------------------------------------------------- helpers

def collapse_events(events: list[tuple[int, object]], end_tick: int | None) -> list[tuple[int, object]]:
    """Sort by tick, keep the last event per tick, drop events at/after end_tick (keeping
    at least the first one). Returns [(tick, value), ...]."""
    if not events:
        return []
    by_tick: dict[int, object] = {}
    for t, v in sorted(events, key=lambda x: x[0]):  # stable sort keeps file order within a tick
        by_tick[t] = v
    seq = sorted(by_tick.items())
    if end_tick is not None and end_tick > 0:
        kept = [e for e in seq if e[0] < end_tick]
        seq = kept if kept else seq[:1]
    return seq


def distinct_in_order(values) -> list:
    out, seen = [], set()
    for v in values:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def dominant_value(seq: list[tuple[int, object]], end_tick: int):
    """Value that covers the most ticks in [first event, end_tick)."""
    if len(seq) == 1:
        return seq[0][1]
    weight: Counter = Counter()
    for i, (t, v) in enumerate(seq):
        nxt = seq[i + 1][0] if i + 1 < len(seq) else max(end_tick, t)
        weight[v] += max(nxt - t, 0)
    if sum(weight.values()) == 0:
        return seq[0][1]
    return weight.most_common(1)[0][0]


def count_unclosed_mido(data: bytes) -> tuple[int, int]:
    """Return (n_note_on, n_unclosed) using the same pairing rule as symusic:
    per (MIDI track, channel, pitch); note_on with velocity 0 counts as note_off;
    a note_off with nothing open is ignored."""
    mf = mido.MidiFile(file=io.BytesIO(data), clip=True)
    n_on = 0
    n_unclosed = 0
    for track in mf.tracks:
        open_count: defaultdict = defaultdict(int)
        for msg in track:
            mtype = msg.type
            if mtype == "note_on":
                key = (msg.channel, msg.note)
                if msg.velocity > 0:
                    n_on += 1
                    open_count[key] += 1
                elif open_count[key] > 0:
                    open_count[key] -= 1
            elif mtype == "note_off":
                key = (msg.channel, msg.note)
                if open_count[key] > 0:
                    open_count[key] -= 1
        n_unclosed += sum(open_count.values())
    return n_on, n_unclosed


def empty_row(rel_path: str) -> dict:
    return {
        "lakh_id": Path(rel_path).stem,
        "path": rel_path,
        "tpq": None,
        "duration_s": None,
        "n_tracks": None,
        "n_nonDrum_tracks": None,
        "n_notes": None,
        "n_time_sig_events": None,
        "n_time_sigs": None,
        "time_sigs": None,
        "n_tempo_events": None,
        "n_tempos": None,
        "bpm": None,
        "has_drums": None,
        "n_note_on": None,
        "n_unclosed_notes": None,
        "quant_score": None,
        "quant_score_shifted": None,
        "quant_shift_ticks": None,
        "parse_error": None,
    }


def symusic_stats(data: bytes, row: dict) -> None:
    score = symusic.Score.from_midi(data)
    tpq = int(score.ticks_per_quarter)
    row["tpq"] = tpq

    onsets, last_end_tick = [], 0
    n_tracks = n_nondrum = n_notes = 0
    has_drums = False
    for tr in score.tracks:
        n = len(tr.notes)
        if n == 0:
            continue
        arr = tr.notes.numpy()
        n_tracks += 1
        n_notes += n
        if tr.is_drum:
            has_drums = True
        else:
            n_nondrum += 1
        onsets.append(arr["time"].astype(np.int64))
        last_end_tick = max(last_end_tick, int((arr["time"].astype(np.int64) + arr["duration"]).max()))
    row["n_tracks"] = n_tracks
    row["n_nonDrum_tracks"] = n_nondrum
    row["n_notes"] = n_notes
    row["has_drums"] = has_drums

    # quantization: distance of each onset to the nearest 1/16 grid point, tolerance tpq/32
    if n_notes > 0 and tpq > 0:
        t = np.concatenate(onsets).astype(np.float64)
        step = tpq / 4.0
        r = np.mod(t, step)
        d = np.minimum(r, step - r)
        row["quant_score"] = float(np.mean(d <= tpq / 32.0 + 1e-9))
        # diagnostic: best score over a global grid shift of 0..ceil(step)-1 ticks
        res_u, res_n = np.unique(r, return_counts=True)
        shifts = np.arange(int(np.ceil(step)), dtype=np.float64)
        x = np.mod(res_u[None, :] - shifts[:, None], step)
        within = np.minimum(x, step - x) <= tpq / 32.0 + 1e-9
        scores = (within * res_n[None, :]).sum(axis=1) / len(t)
        best = int(np.argmax(scores))  # first max -> shift 0 wins ties
        row["quant_score_shifted"] = float(scores[best])
        row["quant_shift_ticks"] = best

    # duration in seconds = end of the last note
    if n_notes > 0:
        sec = score.to("second")
        end_s = 0.0
        for tr in sec.tracks:
            if len(tr.notes):
                a = tr.notes.numpy()
                end_s = max(end_s, float((a["time"] + a["duration"]).max()))
        row["duration_s"] = round(end_s, 3)
    else:
        row["duration_s"] = 0.0

    end_tick = last_end_tick if n_notes > 0 else None

    ts_events = [(int(ts.time), f"{ts.numerator}/{ts.denominator}") for ts in score.time_signatures]
    row["n_time_sig_events"] = len(ts_events)
    ts_seq = collapse_events(ts_events, end_tick)
    ts_vals = distinct_in_order(v for _, v in ts_seq)
    row["n_time_sigs"] = len(ts_vals)
    row["time_sigs"] = "|".join(ts_vals)

    tempo_events = [(int(tp.time), round(float(tp.qpm), 2)) for tp in score.tempos]
    row["n_tempo_events"] = len(tempo_events)
    tp_seq = collapse_events(tempo_events, end_tick)
    row["n_tempos"] = len(distinct_in_order(v for _, v in tp_seq))
    row["bpm"] = float(dominant_value(tp_seq, end_tick or 0)) if tp_seq else 120.0


def process_one(rel_path: str) -> dict:
    row = empty_row(rel_path)
    errors = []
    try:
        data = (RAW / rel_path).read_bytes()
    except Exception as e:  # noqa: BLE001
        row["parse_error"] = f"read: {type(e).__name__}: {e}"[:300]
        return row
    try:
        symusic_stats(data, row)
    except Exception as e:  # noqa: BLE001
        errors.append(f"symusic: {type(e).__name__}: {e}")
    try:
        n_on, n_unclosed = count_unclosed_mido(data)
        row["n_note_on"] = n_on
        row["n_unclosed_notes"] = n_unclosed
    except Exception as e:  # noqa: BLE001
        errors.append(f"mido: {type(e).__name__}: {e}")
    if errors:
        row["parse_error"] = " || ".join(errors)[:300]
    return row


# --------------------------------------------------------------------------- inputs

def list_midi_files() -> list[str]:
    files = []
    base = RAW / "lmd_full"
    for sub in sorted(os.listdir(base)):
        d = base / sub
        if not d.is_dir():
            continue
        with os.scandir(d) as it:
            for e in it:
                if e.name.endswith(".mid") and not e.name.startswith("."):
                    files.append(f"lmd_full/{sub}/{e.name}")
    files.sort()
    return files


def load_splits() -> dict[str, str]:
    """lakh_id -> 'train'/'test', streamed line by line from train.json."""
    splits = {}
    with open(RAW / "train.json", "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            lid = Path(d["location"]).stem
            splits[lid] = "test" if d.get("test_set") else "train"
    return splits


# --------------------------------------------------------------------------- summary

def _q(s: pd.Series, qs=(0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1)) -> str:
    s = s.dropna().astype(float)
    if s.empty:
        return "(no values)"
    vals = s.quantile(list(qs))
    head = "| " + " | ".join(f"q{int(q * 100)}" for q in qs) + " |"
    sep = "|" + "---|" * len(qs)
    body = "| " + " | ".join(f"{v:.4g}" for v in vals) + " |"
    return "\n".join([head, sep, body])


def _vc(s: pd.Series, top: int = 15) -> str:
    vc = s.value_counts(dropna=False)
    n = len(s)
    lines = ["| value | count | share |", "|---|---|---|"]
    for k, c in vc.head(top).items():
        lines.append(f"| {k} | {c:,} | {c / n:.2%} |")
    if len(vc) > top:
        rest = vc.iloc[top:].sum()
        lines.append(f"| (other {len(vc) - top} values) | {rest:,} | {rest / n:.2%} |")
    return "\n".join(lines)


def _bucket(s: pd.Series, edges: list[int]) -> pd.Series:
    labels = []
    for i, lo in enumerate(edges):
        hi = edges[i + 1] if i + 1 < len(edges) else None
        labels.append(str(lo) if hi == lo + 1 else (f"{lo}+" if hi is None else f"{lo}-{hi - 1}"))
    out = pd.cut(s.astype(float), bins=edges + [np.inf], right=False, labels=labels)
    return out.astype(object).where(s.notna(), "null")


def write_summary(df: pd.DataFrame, path: Path, meta: dict) -> list[str]:
    n = len(df)
    ok = df["parse_error"].isna()
    sym_ok = df["n_notes"].notna()
    mido_ok = df["n_unclosed_notes"].notna()
    both = sym_ok & mido_ok
    mismatch = both & ((df["n_note_on"] - df["n_unclosed_notes"]) != df["n_notes"])

    # v0 filter preview (T2 owns the real filter; this is just a funnel to sanity-check numbers)
    steps = [
        ("all files", pd.Series(True, index=df.index)),
        ("parsed by both symusic and mido", both),
        ("split == train", df["split"] == "train"),
        ("exactly one time signature, 4/4", (df["n_time_sigs"] == 1) & (df["time_sigs"] == "4/4")),
        ("exactly one tempo", df["n_tempos"] == 1),
        ("quant_score >= 0.9", df["quant_score"] >= 0.9),
        ("n_unclosed_notes == 0", df["n_unclosed_notes"] == 0),
        ("10 s <= duration_s <= 900 s", df["duration_s"].between(10, 900)),
        ("n_nonDrum_tracks >= 1", df["n_nonDrum_tracks"] >= 1),
    ]
    funnel, mask = [], pd.Series(True, index=df.index)
    for name, cond in steps:
        mask = mask & cond.fillna(False).astype(bool)
        funnel.append((name, int(mask.sum())))
    no_ts = (df["n_time_sigs"] == 0)
    alt_mask = mask | (
        both & (df["split"] == "train") & no_ts & (df["n_tempos"] == 1) & (df["quant_score"] >= 0.9)
        & (df["n_unclosed_notes"] == 0) & df["duration_s"].between(10, 900) & (df["n_nonDrum_tracks"] >= 1)
    ).fillna(False)

    err = df.loc[~ok, "parse_error"].map(
        lambda e: " + ".join(f"{a}: {b}" for a, b in re.findall(r"(symusic|mido|read): (\w+)", e)))
    err_detail = df.loc[~ok, "parse_error"].str.slice(0, 120)

    L = []
    L.append(f"# files index summary ({meta['out_name']})\n")
    L.append(f"- Generated by `scripts/01_build_index.py` on {meta['date']}; {n:,} rows; "
             f"wall time {meta['elapsed_min']:.1f} min with {meta['workers']} workers.")
    L.append(f"- MIDI files on disk: {meta['n_disk']:,}; processed: {n:,}"
             + (f" (`--limit {meta['limit']}`, random sample, seed 0)" if meta["limit"] else "") + ".")
    L.append(f"- train.json rows: {meta['n_json']:,}; files on disk not in train.json: {meta['disk_not_json']:,}; "
             f"train.json rows without a file: {meta['json_not_disk']:,}.")
    L.append(f"- parse_error set: {(~ok).sum():,} ({(~ok).mean():.3%}); symusic failed: {(~sym_ok).sum():,}; "
             f"mido failed: {(~mido_ok).sum():,}.")
    L.append(f"- Cross-check `n_note_on - n_unclosed_notes == n_notes` (mido vs symusic) fails on "
             f"{int(mismatch.sum()):,} of {int(both.sum()):,} files (seen so far: an end_of_track event mid-track, where "
             f"symusic stops reading but mido continues; symusic's view of these files is truncated).")
    L.append("")
    L.append("## v0 filter preview (cumulative; T2 owns the real filter)\n")
    L.append("| step | files left |\n|---|---|")
    for name, c in funnel:
        L.append(f"| {name} | {c:,} |")
    L.append(f"\nIf files with **no** time-signature event (MIDI default 4/4) were also accepted: "
             f"{int(alt_mask.sum()):,}.\n")

    L.append("## split\n")
    L.append(_vc(df["split"].fillna("null")))
    L.append("\n## parse errors (type)\n")
    L.append(_vc(err) if len(err) else "none")
    if len(err_detail):
        L.append("\nMost common messages:\n")
        L.append(_vc(err_detail, top=10))
    L.append("\n## tpq\n")
    L.append(_vc(df["tpq"].fillna(-1).astype(int).astype(str).replace("-1", "null"), top=10))
    L.append("\n## duration_s\n")
    L.append(_q(df["duration_s"]))
    L.append("\n" + _vc(_bucket(df["duration_s"], [0, 10, 30, 60, 120, 300, 600, 901]).rename("duration_s")))
    L.append("\n## n_tracks / n_nonDrum_tracks / n_notes\n")
    for c in ["n_tracks", "n_nonDrum_tracks", "n_notes"]:
        L.append(f"**{c}**\n\n" + _q(df[c]) + "\n")
    L.append("**n_nonDrum_tracks** (buckets)\n\n" + _vc(_bucket(df["n_nonDrum_tracks"], [0, 1, 2, 4, 8, 16])))
    L.append("\n## time signatures\n")
    L.append("**n_time_sigs** (distinct, in effect before last note end)\n\n" + _vc(df["n_time_sigs"].fillna(-1).astype(int)))
    L.append("\n**time_sigs** (top 20)\n\n" + _vc(df["time_sigs"].fillna("null").replace("", "(none)"), top=20))
    L.append("\n**n_time_sig_events** (raw)\n\n" + _vc(_bucket(df["n_time_sig_events"], [0, 1, 2, 3, 6, 11])))
    L.append("\n## tempos\n")
    L.append("**n_tempos** (distinct, in effect before last note end)\n\n"
             + _vc(_bucket(df["n_tempos"], [0, 1, 2, 3, 6, 11, 51])))
    L.append("\n**n_tempo_events** (raw)\n\n" + _vc(_bucket(df["n_tempo_events"], [0, 1, 2, 3, 6, 11, 51])))
    L.append("\n**bpm** (dominant)\n\n" + _q(df["bpm"]))
    L.append("\n**bpm among files with n_tempos == 1** (top 15)\n\n" + _vc(df.loc[df["n_tempos"] == 1, "bpm"]))
    L.append("\n## has_drums\n")
    L.append(_vc(df["has_drums"].astype(object).fillna("null")))
    L.append("\n## n_unclosed_notes\n")
    L.append(_vc(_bucket(df["n_unclosed_notes"], [0, 1, 2, 6, 11, 101])))
    L.append("\nshare of unclosed among note_on (files with >0):\n\n"
             + _q((df["n_unclosed_notes"] / df["n_note_on"].replace(0, np.nan))[df["n_unclosed_notes"] > 0]))
    L.append("\n## quant_score\n")
    L.append(_q(df["quant_score"]))
    L.append("\n" + _vc(pd.cut(df["quant_score"], [-0.01, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999999, 1.0],
                                labels=["<=0.5", "0.5-0.8", "0.8-0.9", "0.9-0.95", "0.95-0.99", "0.99-1", "1.0"])
                         .astype(object).fillna("null").rename("quant_score")))
    rescued = (df["quant_score"] < 0.9) & (df["quant_score_shifted"] >= 0.9)
    L.append("\n**quant_score_shifted** (diagnostic: best over a global grid shift)\n\n" + _q(df["quant_score_shifted"]))
    L.append(f"\nquant_score < 0.9 but quant_score_shifted >= 0.9 (quantized, offset from tick 0): "
             f"{int(rescued.sum()):,} files ({rescued.mean():.2%}); in the v0 preview they are excluded.")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")

    short = [
        f"rows={n:,}  parse_error={(~ok).sum():,} ({(~ok).mean():.3%})  symusic_fail={(~sym_ok).sum():,}  mido_fail={(~mido_ok).sum():,}",
        f"split: {df['split'].value_counts(dropna=False).to_dict()}",
        f"time_sigs top: {df['time_sigs'].value_counts().head(4).to_dict()}",
        f"n_tempos==1: {(df['n_tempos'] == 1).mean():.1%}  unclosed>0: {(df['n_unclosed_notes'] > 0).mean():.1%}  "
        f"quant>=0.9: {(df['quant_score'] >= 0.9).mean():.1%}  has_drums: {df['has_drums'].mean():.1%}",
        f"mido/symusic note-count mismatches: {int(mismatch.sum()):,}   offset-only quantized (quant<0.9, shifted>=0.9): "
        f"{int(((df['quant_score'] < 0.9) & (df['quant_score_shifted'] >= 0.9)).sum()):,}",
        f"v0 preview funnel end: {funnel[-1][1]:,} (with no-time-sig files: {int(alt_mask.sum()):,})",
    ]
    return short


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, default=0, help="process a random sample of N files (seed 0)")
    # default = half the cores: 9 workers on the 10-core laptop maxed the CPU (full run: ~9 min at 9 workers)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", type=Path, default=None, help="output parquet (default depends on --limit)")
    args = ap.parse_args()

    t0 = time.time()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    out = args.out or (INDEX_DIR / ("files.parquet" if not args.limit else f"files_limit{args.limit}.parquet"))
    summary_path = out.with_name(out.stem + "_summary.md")

    files = list_midi_files()
    n_disk = len(files)
    print(f"[01] MIDI files on disk: {n_disk:,}", flush=True)
    if args.limit:
        files = sorted(random.Random(0).sample(files, min(args.limit, len(files))))
    splits = load_splits()
    print(f"[01] train.json rows: {len(splits):,}  ({time.time() - t0:.0f}s)", flush=True)

    rows = []
    every = max(len(files) // 20, 1)
    with Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(process_one, files, chunksize=64), 1):
            rows.append(row)
            if i % every == 0 or i == len(files):
                n_err = sum(r["parse_error"] is not None for r in rows)
                print(f"[01] {i:,}/{len(files):,}  errors={n_err}  {time.time() - t0:.0f}s", flush=True)

    df = pd.DataFrame(rows).sort_values("path").reset_index(drop=True)
    df.insert(2, "split", df["lakh_id"].map(splits))
    int_cols = ["tpq", "n_tracks", "n_nonDrum_tracks", "n_notes", "n_time_sig_events", "n_time_sigs",
                "n_tempo_events", "n_tempos", "n_note_on", "n_unclosed_notes", "quant_shift_ticks"]
    for c in int_cols:
        df[c] = df[c].astype("Int64")
    for c in ["duration_s", "bpm", "quant_score", "quant_score_shifted"]:
        df[c] = df[c].astype("Float64")
    df["has_drums"] = df["has_drums"].astype("boolean")
    for c in ["lakh_id", "path", "split", "time_sigs", "parse_error"]:
        df[c] = df[c].astype("string")
    df.to_parquet(out, index=False)

    disk_ids = {Path(f).stem for f in list_midi_files()} if args.limit else set(df["lakh_id"])
    meta = {
        "out_name": out.name,
        "date": time.strftime("%Y-%m-%d"),
        "elapsed_min": (time.time() - t0) / 60,
        "workers": args.workers,
        "n_disk": n_disk,
        "limit": args.limit,
        "n_json": len(splits),
        "disk_not_json": len(disk_ids - splits.keys()),
        "json_not_disk": len(splits.keys() - disk_ids),
    }
    short = write_summary(df, summary_path, meta)
    print(f"[01] wrote {out.relative_to(ROOT)} ({len(df):,} rows) and {summary_path.relative_to(ROOT)}")
    for line in short:
        print("[01] " + line)
    print(f"[01] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
