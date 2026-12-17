"""T4: cut L1 windows (single non-drum track, 1-4 bars of 4/4 at a constant tempo) from v0 files.

Input : data/index/v0_files.parquet (T2), raw MIDI under data/raw/midicaps/.
Output: data/windows/l1/<lakh_id>_<k>.mid            one single-track window per file
        data/index/windows_l1.parquet                one row per window
        data/index/windows_l1_files.parquet          one row per sampled file (n_windows, why 0)
        data/index/windows_l1_summary.md             distributions + reject reasons
(with --limit N: data/windows/l1_limitN/ and *_limitN.* names)
(with --tag T: data/windows/l1_T/, windows_l1_T.parquet, windows_l1_files_T.parquet, windows_l1_T_summary.md)

Per file (sampled from v0_files, seed 0), up to --max-windows windows, chosen at random
(seeded by lakh_id) from candidates (non-drum track, start bar, n_bars in 1..4):
  * meter: the window lies entirely inside a stretch where the time signature is 4/4. Bar lines are
    counted from that stretch's time-signature event, not from tick 0. Ticks before the first
    time-signature event are never used.
  * tempo: constant inside the window. Tempo events are compared after rounding to integer BPM
    (that is what is written to the .mid and the text); no tempo event = MIDI default 120.
  * notes: relabel.textfmt.quantize(...) defines the window's notes exactly (1/16 grid, cut at the
    window end, overlaps resolved); 4..48 notes after quantization. Windows of one file never overlap.
  * the .mid is written from the quantize output: tpq 480, integer tempo, 4/4, one track with the
    source program, velocity 80 (L1 has no dynamics; anticipation ignores velocity).
  * every window is verified and dropped if any check fails:
      readback   - symusic reads back exactly the quantized notes, program, tempo, 4/4;
      longnote   - every note < 10 s (anticipation truncates durations >= MAX_DUR = 10 s);
      anticip    - anticipation tokens == 3 * notes, <= 1500, no truncation, instrument == program;
      text       - text_to_notes(notes_to_text(...)) == quantize(...) (T3 round trip, template 0);
      text_tokens- the text is <= --max-text-tokens (400) Llama 3.2 tokens with EVERY template, so T5
                   may pick any template (counted without special tokens; measured ~12 tokens per note,
                   so windows above ~32 notes can fail). The tokenizer is the tokenizer.json of
                   meta-llama/Llama-3.2-1B (found in the HF cache, or pass --tokenizer).

Test set (S5a): --exclude-files drops the listed lakh_ids from v0_files BEFORE sampling (the pool shrinks, then
the same pandas call samples --n-files of it with --seed); every other rule is unchanged. The per-file window
draws are seeded with --seed too, as always. --exclude-files needs --tag, so the v0 outputs are never touched.

Usage:
  nice -n 10 python scripts/04_make_windows.py --limit 200      # dev
  nice -n 10 python scripts/04_make_windows.py                  # v0: 5,000 files
  nice -n 10 python scripts/04_make_windows.py --exclude-files data/index/windows_l1_files.parquet \\
      --n-files N --seed 1 --tag test                           # S5a test set (files never used by v0)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import symusic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anticipation import convert as anticip_convert  # noqa: E402
from anticipation.vocab import MAX_DUR, NOTE_OFFSET  # noqa: E402
from relabel.textfmt import N_TEMPLATES, instrument_name, notes_to_text, quantize, text_to_notes  # noqa: E402
from relabel.tokens import find_tokenizer  # noqa: E402  (moved here from this script in T5)
from tokenizers import Tokenizer  # noqa: E402

RAW = ROOT / "data" / "raw" / "midicaps"
INDEX_DIR = ROOT / "data" / "index"
WIN_ROOT = ROOT / "data" / "windows"

OUT_TPQ = 480
VELOCITY = 80
MIN_NOTES, MAX_NOTES = 4, 48
MAX_MIDI_TOKENS = 1500
MAX_NOTE_S = (MAX_DUR - 0.5) / 100.0  # anticipation rounds to 10 ms; >= MAX_DUR ticks is truncated
ATTEMPTS = 60

CFG: dict = {}  # filled in each worker by _init


# --------------------------------------------------------------------------- tempo / meter maps

def _collapse(events):
    by_tick = {}
    for t, v in sorted(events, key=lambda x: x[0]):
        by_tick[t] = v
    return sorted(by_tick.items())


def meter_bar_starts(score, end_tick: int) -> list[tuple[int, int, int]]:
    """All 4/4 bar starts as (tick, global_bar_number_1based, stretch_end_tick)."""
    tpq = score.ticks_per_quarter
    ev = _collapse([(int(t.time), (int(t.numerator), int(t.denominator))) for t in score.time_signatures])
    if not ev:
        return []
    out = []
    bars_before = math.ceil(ev[0][0] / (4 * tpq)) if ev[0][0] > 0 else 0  # numbering only
    for i, (t, (num, den)) in enumerate(ev):
        bar_len = num * 4 * tpq / den
        nxt = ev[i + 1][0] if i + 1 < len(ev) else None
        if nxt is None:  # last stretch: up to the end of the bar that holds the last note end
            n_bars = max(math.ceil((end_tick - t) / bar_len), 0)
            e = t + n_bars * bar_len
        else:
            e = nxt
            n_bars = math.ceil((e - t) / bar_len) if e > t else 0
        if (num, den) == (4, 4):
            for j in range(n_bars):
                b = t + j * 4 * tpq
                if b < min(e, end_tick):
                    out.append((int(b), bars_before + j + 1, int(e)))
        bars_before += n_bars
    return out


def tempo_map(score) -> list[tuple[int, int, float]]:
    """[(start_tick, bpm_int, exact_qpm_at_start)], merged by integer BPM."""
    ev = _collapse([(int(t.time), float(t.qpm)) for t in score.tempos])
    if not ev or ev[0][0] > 0:
        ev = [(0, 120.0)] + ev
    segs = []
    for t, q in ev:
        r = int(round(q))
        if segs and segs[-1][1] == r:
            continue
        segs.append((t, r, q))
    return segs


def tempo_for(segs, b: int, e: int):
    """(bpm_int, exact_qpm) if the tempo is constant on [b, e), else None."""
    starts = [s[0] for s in segs]
    i = int(np.searchsorted(starts, b, side="right")) - 1
    nxt = segs[i + 1][0] if i + 1 < len(segs) else math.inf
    if e > nxt:
        return None
    return segs[i][1], segs[i][2]


# --------------------------------------------------------------------------- one window

def write_window_mid(path: Path, q, program: int, bpm: int) -> None:
    sc = symusic.Score(OUT_TPQ)
    sc.tempos.append(symusic.Tempo(0, float(bpm)))
    sc.time_signatures.append(symusic.TimeSignature(0, 4, 4))
    tr = symusic.Track(program=program, is_drum=False)
    for p, s, d in q:
        tr.notes.append(symusic.Note(int(s), int(d), int(p), VELOCITY))
    sc.tracks.append(tr)
    sc.dump_midi(str(path))


def verify_window(path: Path, q, program: int, bpm: int) -> tuple[str | None, int]:
    """Return (failed_check or None, n_midi_tokens)."""
    sc = symusic.Score(str(path))
    tracks = [t for t in sc.tracks if len(t.notes)]
    got = sorted((int(n.pitch), int(n.time), int(n.duration)) for t in tracks for n in t.notes)
    if (sc.ticks_per_quarter != OUT_TPQ or len(tracks) != 1 or tracks[0].is_drum
            or int(tracks[0].program) != program or got != sorted(tuple(x) for x in q)
            or len(sc.tempos) != 1 or abs(sc.tempos[0].qpm - bpm) > 1e-3
            or [(t.numerator, t.denominator) for t in sc.time_signatures] != [(4, 4)]):
        return "readback", 0
    compound = anticip_convert.midi_to_compound(str(path))
    tokens, truncations = anticip_convert.compound_to_events(compound, stats=True)
    instrs = {(tok - NOTE_OFFSET) // 128 for tok in tokens[2::3]}
    if truncations or len(tokens) != 3 * len(q) or len(tokens) > MAX_MIDI_TOKENS or instrs != {program}:
        return "anticip", len(tokens)
    return None, len(tokens)


def process_file(task: tuple[str, str, int]) -> tuple[list[dict], dict, Counter]:
    lakh_id, rel_path, seed = task
    rej: Counter = Counter()
    frow = {"lakh_id": lakh_id, "n_windows": 0, "why_none": None, "n_bar_starts": 0, "n_tracks_ok": 0}
    try:
        score = symusic.Score(str(RAW / rel_path))
    except Exception as e:  # noqa: BLE001
        frow["why_none"] = f"load: {type(e).__name__}"
        return [], frow, rej
    tpq = int(score.ticks_per_quarter)
    tracks = []
    end_tick = 0
    for ti, tr in enumerate(score.tracks):
        if len(tr.notes) == 0:
            continue
        a = tr.notes.numpy()
        order = np.argsort(a["time"], kind="stable")
        t_arr = a["time"][order].astype(np.int64)
        d_arr = a["duration"][order].astype(np.int64)
        p_arr = a["pitch"][order].astype(np.int64)
        end_tick = max(end_tick, int((t_arr + d_arr).max()))
        if not tr.is_drum and len(t_arr) >= MIN_NOTES:
            tracks.append((ti, int(tr.program), t_arr, d_arr, p_arr))
    bar_starts = meter_bar_starts(score, end_tick)
    tsegs = tempo_map(score)
    frow["n_bar_starts"], frow["n_tracks_ok"] = len(bar_starts), len(tracks)
    if not tracks:
        frow["why_none"] = "no non-drum track with >= 4 notes"
        return [], frow, rej
    if not bar_starts:
        frow["why_none"] = "no 4/4 bar"
        return [], frow, rej

    rng = np.random.default_rng((int(lakh_id[:12], 16) + seed) % (2**63))
    bar = 4 * tpq
    lead = tpq // 4  # notes up to a 1/16 before the window may round into it
    taken: list[tuple[int, int]] = []
    rows = []
    out_dir: Path = CFG["out_dir"]
    for _ in range(ATTEMPTS):
        if len(rows) >= CFG["max_windows"]:
            break
        ti, program, t_arr, d_arr, p_arr = tracks[rng.integers(len(tracks))]
        b, bar_no, stretch_end = bar_starts[rng.integers(len(bar_starts))]
        n_bars = int(rng.integers(1, 5))
        e = b + n_bars * bar
        if e > stretch_end:
            rej["not_4/4_whole_window"] += 1
            continue
        if any(b < te and ts < e for ts, te in taken):
            rej["overlaps_previous_window"] += 1
            continue
        tp = tempo_for(tsegs, b, e)
        if tp is None:
            rej["tempo_changes_in_window"] += 1
            continue
        bpm, src_qpm = tp
        lo, hi = np.searchsorted(t_arr, b - lead), np.searchsorted(t_arr, e)
        if hi - lo < MIN_NOTES or hi - lo > 3 * MAX_NOTES:
            rej["note_count"] += 1
            continue
        rel = [(int(p_arr[i]), int(t_arr[i] - b), int(d_arr[i])) for i in range(lo, hi)]
        try:
            q = [tuple(x) for x in quantize(rel, tpq, n_bars, OUT_TPQ)]
        except ValueError:
            rej["quantize_error"] += 1
            continue
        if not MIN_NOTES <= len(q) <= MAX_NOTES:
            rej["note_count"] += 1
            continue
        max_note_s = max(d for _, _, d in q) / OUT_TPQ * 60.0 / bpm
        if max_note_s >= MAX_NOTE_S or n_bars * 4 * 60.0 / bpm >= 100:
            rej["longnote"] += 1
            continue
        meta = {"program": program, "bpm": bpm, "n_bars": n_bars, "tpq": tpq}
        try:
            texts = [notes_to_text(rel, meta, t) for t in range(N_TEMPLATES)]
            text_ok = [tuple(x) for x in text_to_notes(texts[0], OUT_TPQ)] == q
        except ValueError:
            text_ok = False
        if not text_ok:
            rej["text"] += 1
            continue
        n_tok_text = [len(e.ids) for e in CFG["tok"].encode_batch(texts, add_special_tokens=False)]
        if max(n_tok_text) > CFG["max_text_tokens"]:
            rej["text_tokens"] += 1
            continue
        k = len(rows)
        wid = f"{lakh_id}_{k}"
        path = out_dir / f"{wid}.mid"
        try:
            write_window_mid(path, q, program, bpm)
            failed, n_tok = verify_window(path, q, program, bpm)
        except Exception as ex:  # noqa: BLE001  (e.g. an assert inside anticipation)
            failed, n_tok = f"error:{type(ex).__name__}", 0
        if failed:
            rej[failed] += 1
            path.unlink(missing_ok=True)
            continue
        in_win = t_arr[(t_arr >= b) & (t_arr < e)] - b
        r = np.mod(in_win.astype(np.float64), tpq / 4.0)
        win_quant = float(np.mean(np.minimum(r, tpq / 4.0 - r) <= tpq / 32.0 + 1e-9)) if len(in_win) else float("nan")
        taken.append((b, e))
        rows.append({
            "window_id": wid, "lakh_id": lakh_id, "k": k,
            "midi_path": str(path.relative_to(ROOT)),
            "src_track": ti, "program": program, "instrument": instrument_name(program, False),
            "start_tick": int(b), "start_bar": int(bar_no), "n_bars": n_bars,
            "bpm": bpm, "src_qpm": round(src_qpm, 4),
            "n_notes": len(q), "n_raw_notes": int(len(in_win)), "n_midi_tokens": n_tok,
            "n_rest_bars": n_bars - len({st // (4 * OUT_TPQ) for _, st, _ in q}),
            "n_text_tokens_min": min(n_tok_text), "n_text_tokens_max": max(n_tok_text),
            "max_note_s": round(max_note_s, 3), "win_quant": win_quant, "src_tpq": tpq, "out_tpq": OUT_TPQ,
        })
    frow["n_windows"] = len(rows)
    if not rows:
        frow["why_none"] = "no candidate passed (see reject reasons)"
    return rows, frow, rej


def _init(cfg: dict) -> None:
    CFG.update(cfg)
    CFG["tok"] = Tokenizer.from_file(cfg["tokenizer"])


# --------------------------------------------------------------------------- file sample (shared with 12_make_windows_mt.py)

LAKH_ID_RE = re.compile(r"^[0-9a-f]{32}$")
TAG_RE = re.compile(r"^[A-Za-z0-9]+$")


def read_lakh_ids(paths) -> set[str]:
    """lakh_ids listed in the files ``paths`` (--exclude-files): a .parquet or .jsonl with a ``lakh_id`` column /
    key, or a text file with one id per line (blank lines and '#' comments ignored). Every id must be an md5."""
    ids: set[str] = set()
    for p in map(Path, paths):
        if p.suffix == ".parquet":
            got = pd.read_parquet(p, columns=["lakh_id"]).lakh_id.astype(str).tolist()
        elif p.suffix == ".jsonl":
            with p.open(encoding="utf-8") as fh:
                got = [json.loads(line)["lakh_id"] for line in fh if line.strip()]
        else:
            got = [s.split("#", 1)[0].strip() for s in p.read_text(encoding="utf-8").splitlines()]
            got = [s for s in got if s]
        bad = [s for s in got if not LAKH_ID_RE.match(s)]
        if bad:
            raise ValueError(f"{p}: {len(bad)} entries are not lakh_ids (md5), e.g. {bad[0]!r}")
        ids.update(got)
    return ids


def sample_v0(v0: pd.DataFrame, n_files: int, seed: int, exclude: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(pool, sample): pool = v0 without the ``exclude`` lakh_ids; sample = pool.sample(n_files, seed), in sampled
    order. Without exclusions this is T4's v0 call (the same 5,000 files for seed 0)."""
    pool = v0[~v0.lakh_id.isin(exclude)] if exclude else v0
    return pool, pool.sample(n=min(n_files, len(pool)), random_state=seed)


def output_suffix(tag: str, limit: int) -> str:
    """'' (v0), '_<tag>', '_limit<N>' or '_<tag>_limit<N>': the suffix of every output name."""
    return (f"_{tag}" if tag else "") + (f"_limit{limit}" if limit else "")


# --------------------------------------------------------------------------- summary

def _q(s: pd.Series, qs=(0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)) -> str:
    s = s.dropna().astype(float)
    if s.empty:
        return "(no values)"
    v = s.quantile(list(qs))
    return ("| " + " | ".join(f"q{int(q * 100)}" for q in qs) + " |\n|" + "---|" * len(qs) + "\n| "
            + " | ".join(f"{x:.4g}" for x in v) + " |")


def _vc(s: pd.Series, top: int = 12) -> str:
    vc = s.value_counts(dropna=False)
    n = max(len(s), 1)
    lines = ["| value | count | share |", "|---|---|---|"]
    lines += [f"| {k} | {c:,} | {c / n:.1%} |" for k, c in vc.head(top).items()]
    if len(vc) > top:
        rest = int(vc.iloc[top:].sum())
        lines.append(f"| (other {len(vc) - top}) | {rest:,} | {rest / n:.1%} |")
    return "\n".join(lines)


def write_summary(w: pd.DataFrame, f: pd.DataFrame, rej: Counter, path: Path, meta: dict) -> list[str]:
    L = [f"# L1 windows summary ({meta['out_name']})", "",
         f"- {time.strftime('%Y-%m-%d')}; {meta['n_files']:,} files sampled from `v0_files.parquet` "
         f"({meta['n_pool']:,} rows, seed {meta['seed']}); up to {meta['max_windows']} windows per file; "
         f"{meta['workers']} workers; {meta['elapsed_min']:.1f} min.",
         *([f"- **Excluded before sampling**: {meta['n_excluded']:,} lakh_ids listed in "
            + ", ".join(f"`{p}`" for p in meta["exclude_files"])
            + f" ({meta['n_excluded_v0']:,} of them in `v0_files.parquet`, which has {meta['n_v0']:,} rows); "
            "the sample is drawn from the rest."] if meta.get("exclude_files") else []),
         f"- **{len(w):,} windows** from {int((f.n_windows > 0).sum()):,} files "
         f"({(f.n_windows > 0).mean():.1%} of sampled files gave at least one).",
         "- Every window passed: read-back of the .mid, anticipation tokens = 3 x notes (no truncation, "
         "instrument = program), and the T3 text round trip.", ""]
    L += ["## windows per file", "", _vc(f.n_windows.astype(str)), ""]
    L += ["Files with no window:", "", _vc(f.loc[f.n_windows == 0, "why_none"].fillna("?")), ""]
    L += ["Whole-file 4/4 + one tempo vs. mixed meter / multi-tempo (files with >= 1 window):", "",
          _vc(f.loc[f.n_windows > 0, "simple_file"].map({True: "whole-file 4/4, one tempo", False: "mixed/multi-tempo"})), ""]
    L += ["## n_bars", "", _vc(w.n_bars.astype(str)), ""]
    L += ["## notes per window", "", _q(w.n_notes), "", "notes by n_bars (median): "
          + ", ".join(f"{k} bar(s): {v:.0f}" for k, v in w.groupby("n_bars").n_notes.median().items()), ""]
    L += ["## n_rest_bars (bars with no new onset; text writes `rest`)", "",
          _vc(w.n_rest_bars.astype(str) + " of " + w.n_bars.astype(str)), ""]
    L += ["## MIDI tokens (anticipation)", "", _q(w.n_midi_tokens), ""]
    L += ["## text tokens (Llama 3.2, no special tokens; max over the 5 templates)", "", _q(w.n_text_tokens_max),
          "", f"tokens per note (min template): median {(w.n_text_tokens_min / w.n_notes).median():.1f}; "
          f"text + MIDI tokens max: {int((w.n_text_tokens_max + w.n_midi_tokens).max())} (budget 2048).", ""]
    L += ["## instrument (GM family)", "", _vc(w.instrument, top=17), ""]
    L += ["## bpm (integer, written to .mid and text)", "", _q(w.bpm), ""]
    L += ["## win_quant (share of source onsets within +-1/32 beat of the grid)", "", _q(w.win_quant),
          "", f"windows with win_quant < 0.9: {int((w.win_quant < 0.9).sum()):,} ({(w.win_quant < 0.9).mean():.1%}) "
          "- their notes were moved noticeably by quantization (kept by user decision).", ""]
    L += ["## n_raw_notes - n_notes (notes merged/dropped by quantize)", "", _vc((w.n_raw_notes - w.n_notes).clip(upper=5).astype(str).replace("5", "5+")), ""]
    L += ["## candidate reject reasons (random attempts, all files)", "",
          "| reason | count |", "|---|---|"] + [f"| {k} | {v:,} |" for k, v in rej.most_common()]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return [
        f"windows={len(w):,} from {int((f.n_windows > 0).sum()):,}/{len(f):,} files; per-file {f.n_windows.value_counts().sort_index().to_dict()}",
        f"n_bars {w.n_bars.value_counts().sort_index().to_dict()}",
        f"notes q50={w.n_notes.median():.0f} q95={w.n_notes.quantile(.95):.0f} max={w.n_notes.max()}; "
        f"MIDI tokens max={w.n_midi_tokens.max()}; text tokens (max template) q50={w.n_text_tokens_max.median():.0f} max={w.n_text_tokens_max.max()}",
        f"win_quant<0.9: {(w.win_quant < 0.9).mean():.1%}; rejects: {dict(rej.most_common(6))}",
    ]


# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description="T4: cut L1 windows")
    ap.add_argument("--limit", type=int, default=0, help="dev run on N files (instead of --n-files)")
    ap.add_argument("--n-files", type=int, default=5000)
    ap.add_argument("--max-windows", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--tokenizer", default=None, help="Llama 3.2 tokenizer.json (default: HF cache)")
    ap.add_argument("--max-text-tokens", type=int, default=400)
    ap.add_argument("--exclude-files", nargs="+", default=[], metavar="PATH",
                    help="lakh_ids never sampled (S5a: data/index/windows_l1_files.parquet = v0's 5,000 files): "
                         ".parquet / .jsonl with a lakh_id column, or text with one id per line; needs --tag")
    ap.add_argument("--tag", default="", help="suffix of every output name (data/windows/l1_<tag>/, "
                                              "windows_l1_<tag>.parquet, ...), letters and digits")
    a = ap.parse_args()
    if a.tag and not TAG_RE.match(a.tag):
        sys.exit(f"[04] --tag must be letters and digits, not {a.tag!r}")
    if a.exclude_files and not a.tag:
        sys.exit("[04] --exclude-files needs --tag (new output names; the v0 outputs are never overwritten)")
    a.tokenizer = a.tokenizer or find_tokenizer()
    if not a.tokenizer or not Path(a.tokenizer).exists():
        sys.exit("[04] Llama 3.2 tokenizer.json not found; download meta-llama/Llama-3.2-1B tokenizer files "
                 "or pass --tokenizer PATH")

    t0 = time.time()
    sfx = output_suffix(a.tag, a.limit)
    exclude = read_lakh_ids(a.exclude_files) if a.exclude_files else set()
    out_dir = WIN_ROOT / f"l1{sfx}"
    if out_dir.exists():
        n_old = len(list(out_dir.glob("*.mid")))
        shutil.rmtree(out_dir)  # this script's own output directory only
        print(f"[04] removed previous {out_dir.relative_to(ROOT)} ({n_old:,} .mid)")
    out_dir.mkdir(parents=True)

    v0 = pd.read_parquet(INDEX_DIR / "v0_files.parquet")
    n_files = a.limit or a.n_files
    v0_pool, sample = sample_v0(v0, n_files, a.seed, exclude)
    sample = sample.sort_values("lakh_id")
    assert not set(sample.lakh_id) & exclude
    tasks = [(r.lakh_id, r.path, a.seed) for r in sample.itertuples()]
    if exclude:
        print(f"[04] excluded {len(exclude):,} lakh_ids ({len(v0) - len(v0_pool):,} of them in v0_files) -> pool "
              f"{len(v0_pool):,}; seed {a.seed}", flush=True)
    print(f"[04] {len(tasks):,} files from v0_files ({len(v0_pool):,}); {a.workers} workers -> {out_dir.relative_to(ROOT)}", flush=True)

    rows, frows, rej = [], [], Counter()
    every = max(len(tasks) // 10, 1)
    cfg = {"out_dir": out_dir, "max_windows": a.max_windows, "tokenizer": a.tokenizer, "max_text_tokens": a.max_text_tokens}
    print(f"[04] tokenizer: {a.tokenizer}; text budget {a.max_text_tokens} tokens", flush=True)
    with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        for i, (r, fr, rj) in enumerate(pool.imap_unordered(process_file, tasks, chunksize=8), 1):
            rows += r
            frows.append(fr)
            rej.update(rj)
            if i % every == 0 or i == len(tasks):
                print(f"[04] {i:,}/{len(tasks):,} files  windows={len(rows):,}  {time.time() - t0:.0f}s", flush=True)

    w = pd.DataFrame(rows).sort_values("window_id").reset_index(drop=True)
    f = pd.DataFrame(frows).sort_values("lakh_id").reset_index(drop=True)
    simple = sample.set_index("lakh_id")
    simple = (simple.n_time_sigs == 1) & (simple.time_sigs == "4/4") & (simple.n_tempos <= 1)
    f["simple_file"] = f.lakh_id.map(simple)
    w_path = INDEX_DIR / f"windows_l1{sfx}.parquet"
    f_path = INDEX_DIR / f"windows_l1_files{sfx}.parquet"
    w.to_parquet(w_path, index=False)
    f.to_parquet(f_path, index=False)
    n_mid = len(list(out_dir.glob("*.mid")))
    assert n_mid == len(w), f".mid files on disk ({n_mid}) != rows ({len(w)})"
    meta = {"out_name": w_path.name, "n_files": len(tasks), "n_pool": len(v0_pool), "seed": a.seed,
            "max_windows": a.max_windows, "workers": a.workers, "elapsed_min": (time.time() - t0) / 60,
            "exclude_files": a.exclude_files, "n_excluded": len(exclude), "n_excluded_v0": len(v0) - len(v0_pool),
            "n_v0": len(v0)}
    short = write_summary(w, f, rej, INDEX_DIR / f"windows_l1{sfx}_summary.md", meta)
    print(f"[04] wrote {w_path.relative_to(ROOT)}, {f_path.name}, windows_l1{sfx}_summary.md; {n_mid:,} .mid")
    for s in short:
        print("[04] " + s)
    print(f"[04] done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
