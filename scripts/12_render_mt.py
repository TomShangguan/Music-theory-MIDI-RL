"""T12 (part 2): render the multi-track windows in both text formats, split train/val, check, write the jsonls.

Input : data/index/windows_mt.parquet + data/windows/mt/*.mid (12_make_windows_mt.py), the source MIDI,
        relabel/mtfmt.py (bar/note-name text), relabel/midofmt.py (mido text; used as is, not changed),
        the Llama 3.2 tokenizer.json (HF cache or --tokenizer), data/out/l1_v0.jsonl (split comparison).
Output: data/out/mt_v0.jsonl         bar/note-name text, every window (level "MT")
        data/out/mt_mido_v0.jsonl    mido text of the same .mid, only windows whose mido text <= 1,800 tokens
        data/out/mt_v0_review.md     10 samples (both texts) for a manual check
        data/out/README.md           the multi-track section (between markers; the rest is left alone)
        logs/12_check_src.log        the independent pretty_midi check of 20 windows against the source songs
(with --limit N: a seeded random sample of N windows, files named *_limitN.*; README untouched, the section is
 written to data/out/README_mt_limitN.md instead)

Per window (template, split, then ASSERTIONS -- 12_make_windows_mt.py already passed the per-window ones, so a
failure here is a bug: it is written to logs/12_failures*.tsv and the script exits 1 without writing outputs):
  * template_id = sha256("mt_v0/template:" + window_id) mod 5;
    split = val if sha256("l1_v0/split:" + lakh_id) mod 10000 < 200 -- L1's rule and salt, so a file is on the
    same side in l1_v0, l1_mido_v0, mt_v0 and mt_mido_v0.
  * the .mid: type 1, one track, tpq 480, 4/4, tempo == bpm, one program_change per part at tick 0 on channels
    0-8, 10-15 in program order, note channels == those, nothing unpaired (decoded with mido);
  * text round trip == .mid read back == quantized parts: text_to_parts(text, 480) == the .mid's parts (mido
    decoder) == symusic's reading of the .mid == quantize_parts of the source notes recomputed from the source
    file (same 4/4 bar start, same integer tempo) == quantize_parts(.mid parts) (already quantized);
  * anticipation: tokens == 3 x notes == n_midi_tokens <= 500, no truncation, every note's instrument == its
    part's program (token triples matched to notes, time/duration within 10 ms);
  * mido: text = mt text prefix (before "Bar 1:") + midi_to_mido_text(.mid); mido_text_to_midi(text) has exactly
    the .mid's kept messages, and its parts (mido decoder and symusic) == the .mid's parts;
  * tokens: bar text <= 1,500 and inside 12_make_windows_mt's [min, max] over the 5 templates; text + MIDI <= 2,048.
    mido: kept in mt_mido_v0.jsonl iff its text <= 1,800 tokens and text + MIDI <= 2,048 (others are counted);
  * whole set: no lakh_id in both splits; every lakh_id also in l1_v0.jsonl has the same split there; every
    lakh_id is in MidiCaps' train split and not a MIDI-LLM eval ID;
  * --check-src windows (default 20, seeded), independent of relabel and symusic: notes read with pretty_midi,
    positions in ticks / resolution (pretty_midi's time_to_tick; the exact tempo may drift inside a window while
    still rounding to the same BPM); tempo and time-signature events read with plain mido from ALL tracks
    (pretty_midi only reads them from track 0). The window starts on a bar line with the right bar number by the
    spec's rule (bars restart at each time-signature event; pretty_midi's get_downbeats() is reported, not
    asserted: its grid starts at time 0), the source tempo is constant and rounds to bpm, and per part
    (program) every window note has a source note of that program and pitch within 1/8 beat and every source
    note well inside the window has a window note (durations compared too, reported).

Test set (S5a): --index windows_mt_test.parquet --name mt_test --split test --no-mido --no-review
--l1-jsonl data/out/l1_test.jsonl writes data/out/mt_test.jsonl (bar text only; every line split "test"; template_id
keeps the mt_v0 rule and salt; the same per-window checks, the mido round trip included; the split check against
the L1 test file) and logs/12_check_src_mt_test.log; README.md (the v0 data card) is written only with the default
--name.

Full-data build (2026-12-06, all eligible files instead of v0's 5,000): --index windows_mt_all.parquet --name mt_all
--no-mido --no-review --l1-jsonl data/out/l1_all.jsonl --val-only-from data/index/windows_l1_files.parquet: a file not
listed in --val-only-from is always train, so val keeps exactly v0's files (as 05_render_l1.py --val-only-from).

Usage:
  nice -n 10 python scripts/12_render_mt.py --limit 50      # dev (needs windows_mt.parquet or --index)
  nice -n 10 python scripts/12_render_mt.py                 # all windows
  nice -n 10 python scripts/12_render_mt.py --index data/index/windows_mt_test.parquet --name mt_test --split test \\
      --no-mido --no-review --l1-jsonl data/out/l1_test.jsonl   # S5a test set
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import warnings
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import mido
import numpy as np
import pandas as pd
import pretty_midi
import symusic
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_script(stem: str):
    spec = importlib.util.spec_from_file_location(f"_script_{stem}", ROOT / "scripts" / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


W = _load_script("12_make_windows_mt")  # window .mid layout, decoders, anticipation check, source parts

from relabel.midofmt import TPB_PREFIX, kept_messages, midi_to_bytes, midi_to_mido_text, mido_text_to_midi  # noqa: E402
from relabel.mtfmt import N_TEMPLATES, TEMPLATES, gm_name, parse_parts_body, parts_to_text, quantize_parts, text_to_parts  # noqa: E402
from relabel.tokens import find_tokenizer  # noqa: E402

INDEX_DIR = ROOT / "data" / "index"
RAW = ROOT / "data" / "raw" / "midicaps"
FILES = INDEX_DIR / "files.parquet"
V0 = INDEX_DIR / "v0_files.parquet"
EVAL_IDS = ROOT / "data" / "raw" / "midillm_eval_lakh_ids.txt"
L1_JSONL = ROOT / "data" / "out" / "l1_v0.jsonl"
OUT_DIR = ROOT / "data" / "out"
LOG_DIR = ROOT / "logs"
README = OUT_DIR / "README.md"

NAME = "mt_v0"
MIDO_NAME = "mt_mido_v0"
LEVEL = "MT"
TEMPLATE_SALT = f"{NAME}/template"
SPLIT_SALT = "l1_v0/split"  # L1's salt on purpose: same file -> same split in every version
SPLIT_MOD = 10_000
TPQ = W.OUT_TPQ
BODY_MARK = "Bar 1:"
MAX_TOTAL_TOKENS = 2048
QUANT_OK = 0.9
README_BEGIN = "<!-- BEGIN mt_v0 (written by scripts/12_render_mt.py) -->"
README_END = "<!-- END mt_v0 -->"

CFG: dict = {}


def stable_hash(salt: str, key: str) -> int:
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:16], 16)


def pick_template(window_id: str) -> int:
    return stable_hash(TEMPLATE_SALT, window_id) % N_TEMPLATES


def pick_split(lakh_id: str, val_bp: int, val_only: set[str] | None = None) -> str:
    """val by the hash rule; with ``val_only`` (--val-only-from) a file outside that set is always train."""
    if val_only is not None and lakh_id not in val_only:
        return "train"
    return "val" if stable_hash(SPLIT_SALT, lakh_id) % SPLIT_MOD < val_bp else "train"


def _tup(parts: dict) -> dict:
    return {int(p): [tuple(int(x) for x in n) for n in ns] for p, ns in parts.items()}


# --------------------------------------------------------------------------- one file (all its windows)

def render_file(task: tuple[str, str, list[dict]]) -> list[tuple[dict | None, dict | None, list, dict]]:
    lakh_id, rel_path, rows = task
    out = []
    try:
        score, src_tpq, src_parts, end_tick, _ = W.load_source(RAW / rel_path)
        bar_starts = {b: (no, se) for b, no, se in W.meter_bar_starts(score, end_tick)}
        tsegs = W.tempo_map(score)
    except Exception as ex:  # noqa: BLE001
        return [(None, None, [("source_load", f"{type(ex).__name__}: {ex}")], {"id": r["window_id"]}) for r in rows]
    for r in rows:
        try:
            out.append(render_window(r, src_tpq, src_parts, bar_starts, tsegs))
        except Exception as ex:  # noqa: BLE001  -- reported, never swallowed
            out.append((None, None, [("error", f"{type(ex).__name__}: {ex}")], {"id": r["window_id"]}))
    return out


def render_window(r: dict, src_tpq: int, src_parts: dict, bar_starts: dict, tsegs) -> tuple:
    fails: list[tuple[str, str]] = []
    info: dict = {"id": r["window_id"]}
    n_bars, bpm = int(r["n_bars"]), int(r["bpm"])
    programs = [int(p) for p in r["programs"]]
    path = ROOT / r["midi_path"]

    # the .mid, decoded with mido
    mid = mido.MidiFile(str(path))
    hdr, parts = W.decode_window_midi(mid)
    bad = W.header_problems(hdr, programs, bpm)
    if bad:
        fails.append(("mid_header", "; ".join(bad)))
    if list(parts) != programs or [len(parts[p]) for p in parts] != list(r["part_n_notes"]):
        fails.append(("mid_parts", f"programs {list(parts)} vs index {programs}"))
    if _tup(quantize_parts(parts, TPQ, n_bars, TPQ)) != parts:
        fails.append(("mid_not_quantized", "quantize_parts changes the .mid's notes"))
    _, sparts = W.symusic_parts(symusic.Score(str(path)))
    if sparts != parts:
        fails.append(("mid_symusic", "symusic reads different parts than the mido decoder"))

    # recompute the window from the source file (same rules as 12_make_windows_mt.py)
    b = int(r["start_tick"])
    e = b + n_bars * 4 * src_tpq
    bs = bar_starts.get(b)
    if bs is None or bs[0] != int(r["start_bar"]) or e > bs[1]:
        fails.append(("src_bar", f"start tick {b} is not 4/4 bar {r['start_bar']} for {n_bars} bars"))
    tp = W.tempo_for(tsegs, b, e)
    if tp is None or tp[0] != bpm:
        fails.append(("src_tempo", f"tempo on window {tp} != bpm {bpm}"))
    raw, inside = W.raw_window_parts(src_parts, b, e, src_tpq // 4)
    q_src = _tup(quantize_parts(raw, src_tpq, n_bars, TPQ))
    if q_src != parts:
        fails.append(("vs_source", f"quantized source parts {list(q_src)} differ from the .mid's"))

    # bar / note-name text
    template_id = pick_template(r["window_id"])
    meta = {"bpm": bpm, "n_bars": n_bars, "tpq": TPQ}
    text = parts_to_text(parts, meta, template_id)
    if _tup(text_to_parts(text, TPQ)) != parts:
        fails.append(("round_trip", "text_to_parts(text) != the .mid's parts"))
    if parse_parts_body(text, TPQ)[0] != n_bars:
        fails.append(("body_bars", "body bar count != n_bars"))
    bar_ticks = 4 * TPQ
    n_rest = n_bars - len({s // bar_ticks for ns in parts.values() for _, s, _ in ns})
    if n_rest != int(r["n_rest_bars"]):
        fails.append(("n_rest_bars", f"{n_rest} != index {r['n_rest_bars']}"))

    # anticipation
    failed, n_midi = W.anticipation_check(path, parts, bpm)
    n_notes = sum(len(v) for v in parts.values())
    if failed or n_midi != int(r["n_midi_tokens"]) or n_midi != 3 * n_notes:
        fails.append(("anticipation", f"{failed}; {n_midi} tokens, index {r['n_midi_tokens']}, {n_notes} notes"))

    # mido text of the same .mid
    if text.count(BODY_MARK) != 1:
        fails.append(("prefix", f"{text.count(BODY_MARK)} x {BODY_MARK!r} in the text"))
    prefix = text[: text.index(BODY_MARK)]
    if TPB_PREFIX in prefix:
        fails.append(("prefix", f"prefix contains {TPB_PREFIX!r}"))
    mtext = prefix + midi_to_mido_text(mid)
    back = mido_text_to_midi(mtext)
    if [str(m) for m in back.tracks[0]] != [str(m) for m in kept_messages(mid.tracks[0])] or back.ticks_per_beat != TPQ:
        fails.append(("mido_messages", "mido_text_to_midi(text) messages != the .mid's kept messages"))
    bhdr, bparts = W.decode_window_midi(back)
    bad = W.header_problems(bhdr, programs, bpm)
    if bad or bparts != parts:
        fails.append(("mido_round_trip", "; ".join(bad) or "parts differ"))
    _, bsparts = W.symusic_parts(symusic.Score.from_midi(midi_to_bytes(back)))
    if bsparts != parts:
        fails.append(("mido_symusic", "symusic reads different parts from the rebuilt file"))
    tail = mid.tracks[0][-1]
    trk = mido.MidiTrack(list(back.tracks[0]) + [tail])
    info["bytes_identical"] = midi_to_bytes(mido.MidiFile(type=1, ticks_per_beat=TPQ, tracks=[trk])) == path.read_bytes()
    info["n_mido_lines"] = mtext.count("\n") + 1 - prefix.count("\n")

    # tokens (both texts)
    enc = CFG["tok"].encode_batch([text, mtext], add_special_tokens=False)
    n_text, n_mido = len(enc[0].ids), len(enc[1].ids)
    if n_text > CFG["max_text_tokens"] or not r["n_text_tokens_min"] <= n_text <= r["n_text_tokens_max"]:
        fails.append(("text_tokens", f"{n_text}; budget {CFG['max_text_tokens']}; "
                                     f"range [{r['n_text_tokens_min']}, {r['n_text_tokens_max']}]"))
    if n_text + n_midi > MAX_TOTAL_TOKENS:
        fails.append(("total_tokens", f"{n_text} + {n_midi} > {MAX_TOTAL_TOKENS}"))
    info["n_mido_tokens"] = n_mido

    pitches = [p for ns in parts.values() for p, _, _ in ns]
    wq = None if r["win_quant"] is None or pd.isna(r["win_quant"]) else round(float(r["win_quant"]), 6)
    attrs = {
        "programs": programs, "instruments": [gm_name(p) for p in programs], "n_parts": len(programs),
        "part_n_notes": [len(parts[p]) for p in programs], "bpm": bpm, "n_notes": n_notes,
        "pitch_min": min(pitches), "pitch_max": max(pitches), "n_rest_bars": n_rest, "win_quant": wq,
        "n_merged": int(r["n_raw_notes"]) - n_notes, "src_tracks": [[int(x) for x in t] for t in r["src_tracks"]],
        "start_tick": b, "src_tpq": src_tpq,
    }
    split = CFG.get("split") or pick_split(r["lakh_id"], CFG["val_bp"], CFG.get("val_only"))
    rec = {"id": r["window_id"], "lakh_id": r["lakh_id"], "split": split, "level": LEVEL,
           "template_id": template_id, "start_bar": int(r["start_bar"]), "n_bars": n_bars, "text": text,
           "midi_path": r["midi_path"], "n_text_tokens": n_text, "n_midi_tokens": n_midi, "attrs": attrs}
    mrec = {"id": rec["id"], "lakh_id": rec["lakh_id"], "split": split, "level": LEVEL, "format": "mido",
            "template_id": template_id, "start_bar": rec["start_bar"], "n_bars": n_bars, "text": mtext,
            "midi_path": rec["midi_path"], "n_text_tokens": n_mido, "n_midi_tokens": n_midi, "attrs": attrs}
    return rec, mrec, fails, info


def _init(cfg: dict) -> None:
    CFG.update(cfg)
    CFG["tok"] = Tokenizer.from_file(cfg["tokenizer"])


# --------------------------------------------------------------------------- independent pretty_midi check

EPS = 1e-6
TOL = 0.125  # beats: half a 1/16 step, the most quantization can move an onset or an end


def source_meta_mido(path: Path) -> tuple[dict, dict, set]:
    """Raw events of the source read with plain mido, from ALL tracks (pretty_midi reads tempo and time
    signatures from track 0 only, symusic / anticipation from every track):
    ({tick: qpm}, {tick: (num, den)}, {(pitch, tick)} of zero-length notes (pretty_midi drops those));
    at one tick the last event (track order, then file order) wins."""
    mid = mido.MidiFile(str(path))
    tempo_ev, ts_ev, zero = [], [], set()
    for ti, track in enumerate(mid.tracks):
        now = 0
        open_: dict[tuple[int, int], list[int]] = {}
        for k, m in enumerate(track):
            now += m.time
            if m.type == "set_tempo":
                tempo_ev.append((now, ti, k, mido.tempo2bpm(m.tempo)))
            elif m.type == "time_signature":
                ts_ev.append((now, ti, k, (m.numerator, m.denominator)))
            elif m.type == "note_on" and m.velocity > 0:
                open_.setdefault((m.channel, m.note), []).append(now)
            elif m.type in ("note_on", "note_off") and open_.get((m.channel, m.note)):
                if open_[(m.channel, m.note)].pop(0) == now:
                    zero.add((m.note, now))
    return {t: v for t, _, _, v in sorted(tempo_ev)}, {t: v for t, _, _, v in sorted(ts_ev)}, zero


def pm_check(r: dict, src_path: Path) -> tuple[bool, str]:
    """Notes with pretty_midi, tempo / time signatures with plain mido (all tracks); no relabel, no symusic.
    Bar line, tempo, and per part every note <-> source (see module docstring)."""
    with warnings.catch_warnings():  # "tempo ... on non-zero tracks" warnings about some source files
        warnings.simplefilter("ignore", RuntimeWarning)
        src = pretty_midi.PrettyMIDI(str(src_path))
        win = pretty_midi.PrettyMIDI(str(ROOT / r["midi_path"]))
    tempo_map_, ts, zero = source_meta_mido(src_path)
    # Positions are compared in beats = ticks / resolution (pretty_midi's time_to_tick on each note), not in
    # seconds: the exact tempo may drift inside a window while still rounding to the same integer BPM.
    n_beats = int(r["n_bars"]) * 4
    res, b = src.resolution, int(r["start_tick"])
    e_tick = b + n_beats * res
    t0 = src.tick_to_time(b)
    pm_ts = {int(src.time_to_tick(x.time)): (x.numerator, x.denominator) for x in src.time_signature_changes}
    pm_meta = "same" if pm_ts == ts else "differs: pretty_midi reads track 0 only"
    # bar line by the spec's rule: bars are counted from each time-signature event; before the first one,
    # 4/4 bars from tick 0 (numbering only)
    ev = sorted(ts.items())
    bar_ok = False
    if ev:
        bars_before = -(-ev[0][0] // (4 * res))
        for j, (tt, (num, den)) in enumerate(ev):
            blen = num * 4 * res // den
            nxt = ev[j + 1][0] if j + 1 < len(ev) else None
            if tt <= b and (nxt is None or b < nxt):
                k, rem = divmod(b - tt, blen)
                bar_ok = ((num, den) == (4, 4) and rem == 0 and bars_before + k + 1 == int(r["start_bar"])
                          and (nxt is None or b + n_beats * res <= nxt))
                break
            bars_before += -(-(nxt - tt) // blen)
    # pretty_midi's get_downbeats() lays its beat grid from time 0 and restarts it at tempo changes, so it
    # disagrees with the rule above when a time signature sits off that grid (informational only)
    db = src.get_downbeats()
    i = int(np.argmin(np.abs(db - t0)))
    pm_db = "same" if abs(db[i] - t0) < 1e-3 and i + 1 == int(r["start_bar"]) else \
        f"differs ({src.time_to_tick(db[i]) - b:+d} ticks, downbeat #{i + 1})"
    downbeat_ok = bar_ok
    # tempo: the event in effect at the window start and every event inside the window
    at_start = [v for t, v in sorted(tempo_map_.items()) if t <= b][-1:] or [120.0]
    tempos = {round(v) for v in at_start + [v for t, v in tempo_map_.items() if b < t < e_tick]}
    tempo_ok = tempos == {int(r["bpm"])}

    wres = win.resolution
    win_parts = {}
    for ins in win.instruments:
        win_parts.setdefault((ins.program, ins.is_drum), []).extend(
            (n.pitch, win.time_to_tick(n.start) / wres, win.time_to_tick(n.end) / wres) for n in ins.notes)
    layout_ok = sorted(win_parts) == [(p, False) for p in sorted(int(x) for x in r["programs"])]
    wnotes = [(prog, p, s, e) for (prog, _), ns in win_parts.items() for p, s, e in ns]
    snotes = []
    for ins in src.instruments:
        if ins.is_drum:
            continue
        for n in ins.notes:
            ob = (src.time_to_tick(n.start) - b) / res
            if -TOL - EPS <= ob < n_beats:
                snotes.append((ins.program, n.pitch, ob, (src.time_to_tick(n.end) - b) / res))

    def match(a, pool, same_prog=True):
        return [b for b in pool if b[1] == a[1] and abs(b[2] - a[2]) <= TOL + EPS and (not same_prog or b[0] == a[0])]

    fwd_miss = fwd_other = fwd_zero = rev_miss = rev_other = dur_bad = 0
    for wn in wnotes:
        m = match(wn, snotes)
        if not m:
            if match(wn, snotes, same_prog=False):
                fwd_other += 1  # pretty_midi files a note under the program active at its note-off
            elif abs(wn[3] - wn[2] - 0.25) <= EPS and any(
                    p == wn[1] and abs((t - b) / res - wn[2]) <= TOL + EPS for p, t in zero):
                fwd_zero += 1  # a zero-length source note (pretty_midi drops it; quantize makes it 1/16)
            else:
                fwd_miss += 1
            continue
        # duration: the end rounds to the nearest 1/16 (min 1/16, cut at the window end or at the next
        # same-pitch onset of the part)
        nxt = [x[2] for x in wnotes if x[:2] == wn[:2] and x[2] > wn[2] + EPS]
        ok = any(abs(wn[3] - min(x[3], n_beats)) <= TOL + EPS for x in m)
        ok = ok or (nxt and abs(wn[3] - min(nxt)) <= EPS) or (abs(wn[3] - wn[2] - 0.25) <= EPS
                                                               and any(min(x[3], n_beats) - wn[2] <= 0.25 + TOL for x in m))
        dur_bad += not ok
    for sn in snotes:
        if not 0 <= sn[2] < n_beats - TOL - EPS:
            continue  # near the edges rounding may move the onset out of the window
        if not match(sn, wnotes):
            if match(sn, wnotes, same_prog=False):
                rev_other += 1
            else:
                rev_miss += 1
    notes_ok = layout_ok and fwd_miss == 0 and rev_miss == 0
    ok = downbeat_ok and tempo_ok and notes_ok
    msg = (f"{r['window_id'][:10]}_{r['window_id'].rsplit('_', 1)[1]} bar {r['start_bar']}+{r['n_bars']} "
           f"{len(r['programs'])} parts bpm {r['bpm']} | bar line {'ok' if downbeat_ok else 'FAIL'} "
           f"(get_downbeats: {pm_db}; pretty_midi meta: {pm_meta}) | "
           f"tempo {'ok' if tempo_ok else 'FAIL ' + str(tempos)} | parts {'ok' if layout_ok else 'FAIL'} | "
           f"window->source {len(wnotes) - fwd_miss - fwd_other - fwd_zero}/{len(wnotes)}"
           f"{f' (+{fwd_other} other program)' if fwd_other else ''}"
           f"{f' (+{fwd_zero} zero-length)' if fwd_zero else ''} | source->window "
           f"{'ok' if rev_miss == 0 else f'{rev_miss} MISSING'}{f' (+{rev_other} other program)' if rev_other else ''}"
           f" | durations {len(wnotes) - dur_bad}/{len(wnotes)} | {'PASS' if ok else 'FAIL'}")
    return ok, msg


# --------------------------------------------------------------------------- reports

QS = (0, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1)


def qtable(cols: dict[str, pd.Series]) -> str:
    L = ["| | " + " | ".join(f"q{int(q * 100)}" if 0 < q < 1 else ("min" if q == 0 else "max") for q in QS) + " | mean |",
         "|---|" + "---|" * (len(QS) + 1)]
    for name, s in cols.items():
        s = s.dropna().astype(float)
        v = s.quantile(list(QS))
        L.append(f"| {name} | " + " | ".join(f"{x:,.4g}" for x in v) + f" | {s.mean():,.4g} |")
    return "\n".join(L)


def flatten(records: list[dict]) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in r.items() if k not in ("attrs", "text")} | r["attrs"] for r in records])


def raw_rel(path: str) -> str:
    return f"data/raw/midicaps/{path}"


def write_review(path: Path, recs: list[dict], mrecs: dict, df: pd.DataFrame, src_paths: dict, seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    ids: list[str] = []
    for nb in sorted(df.n_bars.unique()):  # 2 per bar count: one win_quant >= 0.9, one < 0.9 when possible
        for good in (True, False):
            pool = df[(df.n_bars == nb) & ((df.win_quant >= QUANT_OK) == good) & ~df.id.isin(ids)]
            if len(pool):
                ids.append(pool.id.iloc[int(rng.integers(len(pool)))])
    extra = [df.sort_values(["n_parts", "id"]).id.iloc[-1], df.sort_values(["mido_tokens", "id"]).id.iloc[-1]]
    for x in extra + list(df.id.sample(frac=1, random_state=seed)):
        if len(ids) >= 10:
            break
        if x not in ids:
            ids.append(x)
    by_id = {r["id"]: r for r in recs}
    L = [f"# MT v0 review sample ({len(ids)} windows)", "",
         "Each sample: the bar/note-name text (`mt_v0.jsonl`) and the mido text (`mt_mido_v0.jsonl`, if kept) of the same "
         "window `.mid`. To compare with the source, open the source file at `start_bar` (bar numbers count from the "
         "file's first time signature, as in L1). Chosen: 2 per n_bars (win_quant >= 0.9 and < 0.9), the window with the "
         "most parts, and the longest mido text.", ""]
    for n, wid in enumerate(ids, 1):
        rec, a = by_id[wid], by_id[wid]["attrs"]
        m = mrecs.get(wid)
        row = df.set_index("id").loc[wid]
        L += [f"## {n}. `{wid}` ({rec['split']}, template {rec['template_id']})", "",
              f"- {rec['n_bars']} bar(s), {a['n_parts']} parts, {a['n_notes']} notes, {a['bpm']} BPM, win_quant "
              f"{a['win_quant'] if a['win_quant'] is not None else 'n/a'}, n_rest_bars {a['n_rest_bars']}",
              "- parts: " + ", ".join(f"{name} ({p}, {k} notes)" for name, p, k in
                                      zip(a["instruments"], a["programs"], a["part_n_notes"])),
              f"- tokens: text {rec['n_text_tokens']}, mido {int(row.mido_tokens)} "
              f"({'kept' if m else 'NOT in mt_mido_v0.jsonl'}), MIDI {rec['n_midi_tokens']}",
              f"- window: `{rec['midi_path']}`; source: `{raw_rel(src_paths[rec['lakh_id']])}` bar {rec['start_bar']} "
              f"(tick {a['start_tick']}, tpq {a['src_tpq']})", "", "```text", rec["text"], "```", ""]
        mt = (m or {"text": None})["text"]
        if mt is None:
            L += ["(mido text not kept: over the 1,800-token budget)", ""]
        else:
            L += ["<details><summary>mido text</summary>", "", "```text", mt, "```", "", "</details>", ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return ids


def readme_section(df: pd.DataFrame, recs: list[dict], mrecs: dict, info: dict) -> str:
    n = len(df)
    kept = df[df.mido_kept]
    tr, va = int((df.split == "train").sum()), int((df.split == "val").sum())
    ftr, fva = df[df.split == "train"].lakh_id.nunique(), df[df.split == "val"].lakh_id.nunique()
    ex = min((r for r in recs if r["n_bars"] == 1 and r["attrs"]["n_parts"] == 2 and r["id"] in mrecs),
             key=lambda r: (r["attrs"]["n_notes"], r["id"]), default=recs[0])
    exm = mrecs.get(ex["id"])
    tmpl_rows = [f"| {t} | `{TEMPLATES[t]}` | {int((df.template_id == t).sum()):,} |" for t in range(N_TEMPLATES)]
    med = df.groupby("n_bars")[["text_tokens", "mido_tokens", "n_notes"]].median()
    vc_parts = df.n_parts.value_counts().sort_index()
    inst = df.explode("instruments").instruments.value_counts()
    wq_bad = int((df.win_quant < QUANT_OK).sum())
    L = [README_BEGIN, "", "## Multi-track version (`mt_v0.jsonl`, `mt_mido_v0.jsonl`)", "",
         f"`data/out/mt_v0.jsonl`: **{n:,} windows** ({tr:,} train / {va:,} val; {ftr:,} / {fva:,} files) with **all non-drum "
         f"parts** of 1-4 bars, cut from the same 5,000 sampled files as L1. `data/out/mt_mido_v0.jsonl`: the **same `.mid`** "
         f"written as mido text, for the {len(kept):,} windows whose mido text fits 1,800 tokens ({n - len(kept):,} dropped). "
         f"Generated {info['date']} by `scripts/12_make_windows_mt.py` + `scripts/12_render_mt.py` (format library "
         "`relabel/mtfmt.py`, `docs/text_format.md` section 8).", "",
         "### How it was built", "",
         "- **Files and split**: the 5,000 files T4 sampled from `v0_files.parquet` (seed 0); split by L1's rule and salt "
         f"(val if `sha256(\"{SPLIT_SALT}:\" + lakh_id) mod {SPLIT_MOD} < {info['val_bp']}`), so a file is on the same side "
         f"in all four jsonl files ({info['n_common_l1']:,} files are in both `l1_v0` and `mt_v0`; all agree).",
         "- **Windows** (`12_make_windows_mt.py`): up to 3 non-overlapping windows per file; start on a 4/4 bar line (bar lines "
         "counted from the stretch's time-signature event, as T4), whole window in 4/4, constant integer tempo; n_bars drawn "
         "from 1..4, and when a window is over budget the same start is tried one bar shorter, then a new start. Every "
         "non-drum track goes in; **tracks with the same program are merged into one part**; at least 2 parts and 4 notes "
         "after quantization; **at most 15 parts** (one MIDI channel each) -- "
         f"{info['over15']:,} candidate windows in {info['over15_files']:,} files had more and were skipped. "
         "Every note < 10 s, window < 100 s (anticipation limits).",
         "- **Budget**: MIDI <= 500 anticipation tokens (<= 166 notes); bar text <= 1,500 Llama 3.2 tokens with every "
         "template; mido text <= 1,800 (otherwise only the bar version has the window).",
         "- **Target `.mid`** (`data/windows/mt/<lakh_id>_<k>.mid`, shared by both formats): type 1, **one track**, tpq 480, "
         "4/4, integer tempo; one `program_change` per part at tick 0, parts in ascending program order on **channels 0-8, "
         "10-15** (drum channel 9 skipped); notes = `quantize_parts` output (1/16 grid, cut at the window end), velocity 80, "
         "`note_off` velocity 80; at one tick note-offs come before note-ons, then by channel and pitch. Anticipation "
         "assigns each note the program of its channel, so the tokens equal those of a one-track-per-part file.", "",
         "### Text (`mt_v0.jsonl`)", "",
         "Bar-major body, the only part the parser reads (`relabel.mtfmt.text_to_parts`):", "",
         "`Bar 1: acoustic grand piano: C4@1 (1), E4@2 (1); electric bass (finger): C2@1 (2). Bar 2: rest.`", "",
         "- each bar lists the parts that have an onset in it, in ascending program order, as `<GM name>: <notes>`, "
         "separated by `; `; notes are written exactly as in L1 (`pitch@beat (duration)`, sorted by beat then pitch); a "
         "part with no onset in a bar is left out of it; a bar without any onset is `rest`;",
         "- instruments are the exact lowercase **GM names** (`relabel.mtfmt.GM_NAMES`, e.g. `electric bass (finger)`, "
         "`synthstrings 1`), not L1's 16 families: one window often has two parts of the same family.", "",
         "One template per window, `template_id = sha256(\"mt_v0/template:\" + id) mod 5`:", "",
         "| id | template | windows |", "|---|---|---|", *tmpl_rows, "",
         f"Example (`{ex['id']}`, template {ex['template_id']}):", "", "```text", ex["text"], "```", "",
         "### mido text (`mt_mido_v0.jsonl`)", "",
         "`text` = the bar text's template prefix (everything before `Bar 1:`) + `relabel.midofmt.midi_to_mido_text(.mid)` "
         "(unchanged library, same as `l1_mido_v0.jsonl`): `ticks_per_beat=480`, then one mido message per line -- "
         "`time_signature`, `set_tempo`, one `program_change` per part, then `note_on` / `note_off` lines with the channel "
         "in each message (no track separator needed: the file has one track). Parse with "
         "`relabel.midofmt.mido_text_to_midi`. Body = 3 + n_parts + 2 x n_notes lines.", "",
         *(["Same example:", "", "```text", exm["text"], "```", ""] if exm else []),
         f"Kept iff mido text <= 1,800 tokens and text + MIDI <= 2,048: **{len(kept):,} kept, {n - len(kept):,} dropped** "
         f"({(n - len(kept)) / max(n, 1):.1%}; {info['mido_drop_total']:,} of the drops are only for text + MIDI > 2,048). "
         "Lines are in the same order as `mt_v0.jsonl`; `id`, `lakh_id`, `split`, `level`, `template_id`, `start_bar`, "
         "`n_bars`, `midi_path`, `n_midi_tokens`, `attrs` are identical to the bar line with the same `id`; `format` = "
         "`\"mido\"` is added after `level`.", "",
         "### Fields", "",
         "Same top-level fields as `l1_v0.jsonl` (`level` = `\"MT\"`). `attrs`:", "",
         "| field | meaning |", "|---|---|",
         "| `programs`, `instruments` | GM programs (ascending) and GM names of the parts; part *i* is on channel `CHANNELS[i]` = 0-8, 10-15 |",
         "| `n_parts`, `part_n_notes` | number of parts (2-15) and notes per part |",
         "| `bpm` | integer tempo |",
         "| `n_notes`, `pitch_min`, `pitch_max` | notes after quantization (all parts), lowest / highest MIDI pitch |",
         "| `n_rest_bars` | bars written as `rest` (no part has an onset) |",
         f"| `win_quant` | as L1: share of the source onsets in the window within +-1/32 beat of the 1/16 grid; < 0.9 for "
         f"{wq_bad:,} windows ({wq_bad / max(n, 1):.1%}); recorded, not filtered |",
         "| `n_merged` | source onsets in the window minus notes kept (merged / deduplicated by quantization; can be < 0, as L1) |",
         "| `src_tracks` | per part, the source track indices (symusic order) with that program |",
         "| `start_tick`, `src_tpq` | window start in source ticks, source ticks per quarter |", "",
         "### Checks (all assertions, 0 failures)", "",
         "Per window: bar text round trip (`text_to_parts`) == the `.mid` read back (mido decoder and symusic) == "
         "`quantize_parts` of the source notes recomputed from the source file; the `.mid` layout (one track, channels, one "
         "program_change each, tempo, 4/4); anticipation tokens = 3 x notes <= 500 with every note's instrument = its part's "
         "program; `mido_text_to_midi(mido text)` has exactly the `.mid`'s messages and the same parts "
         f"(byte-identical once `end_of_track` is put back: {info['bytes_identical']:,} / {n:,}); token budgets. Whole set: "
         "no file in both splits, the same split as L1 for every shared file, all files in MidiCaps' train split, no MIDI-LLM "
         f"eval ID. Independent pretty_midi check of {info['n_src_check']} windows against the source songs (bar line, "
         f"tempo, every note of every part both ways): {info['n_src_ok']}/{info['n_src_check']} pass (`logs/12_check_src.log`)"
         + (f"; the same check on more windows: {info['wide']} (`logs/12_check_src_wide.log`)" if info.get("wide") else "")
         + ". Notes are read with pretty_midi; tempo and time signatures with mido from all tracks (pretty_midi reads them "
         "from track 0 only). Durations are compared but not asserted: they differ only where overlapping same-pitch "
         "notes are paired differently (pretty_midi closes all of them at the first note-off; symusic and anticipation "
         "pair first in, first out).", "",
         "### Statistics", "",
         "Parts per window: " + ", ".join(f"{k}: {v:,}" for k, v in vc_parts.items()) + ". n_bars: "
         + ", ".join(f"{k}: {v:,}" for k, v in df.n_bars.value_counts().sort_index().items()) + ".", "",
         qtable({"notes": df.n_notes, "MIDI tokens": df.n_midi_tokens, "bar text tokens": df.text_tokens,
                 "bar text + MIDI": df.text_tokens + df.n_midi_tokens, "mido text tokens (all windows)": df.mido_tokens,
                 "mido text tokens (kept)": kept.mido_tokens, "mido text + MIDI (kept)": kept.mido_tokens + kept.n_midi_tokens,
                 "mido / bar text": df.mido_tokens / df.text_tokens}), "",
         "Median by n_bars (notes / bar tokens / mido tokens): " + ", ".join(
             f"{b}: {med.loc[b, 'n_notes']:.0f} / {med.loc[b, 'text_tokens']:.0f} / {med.loc[b, 'mido_tokens']:.0f}"
             for b in med.index) + ". Tokens are Llama 3.2 (no special tokens).", "",
         "Most frequent parts: " + ", ".join(f"{k} {v:,}" for k, v in inst.head(10).items()) + ".", "",
         "### Known limitations (in addition to L1's)", "",
         "- **No drums** (text and MIDI), like L1.",
         "- **Same-program tracks are merged** (anticipation cannot tell them apart): two source tracks with the same program "
         "become one part, and identical notes in both are kept once.",
         "- **Windows are short when many parts play**: a dense arrangement only fits in 1 bar, or not at all (budget); "
         "windows with > 15 parts are skipped. The sample is therefore biased towards thinner textures.",
         "- `rest` means no onset in the bar; parts that are silent in a bar are simply not mentioned, so the text never says "
         "explicitly that a part rests.",
         "- The mido version drops the longest windows, so `mt_mido_v0.jsonl` is not the same set as `mt_v0.jsonl` -- "
         "compare the two formats on the shared ids. Share kept by n_bars: " + ", ".join(
             f"{b}: {v:.0%}" for b, v in df.groupby("n_bars").mido_kept.mean().items()) + "; by parts: " + ", ".join(
             f"{p}: {v:.0%}" for p, v in df.groupby(df.n_parts.clip(upper=8)).mido_kept.mean().items()).replace("8:", "8+:")
         + f"; median notes kept {kept.n_notes.median():.0f} vs {df.n_notes.median():.0f} in all windows.",
         f"- Bar lines follow the time-signature event (T4's rule). In {info['off_grid']:,} windows "
         f"({info['off_grid'] / max(n, 1):.1%}) that event is not on the 1/16 grid counted from tick 0, which is where "
         "most files place their notes; quantization then moves every note by up to 1/8 beat (these windows mostly have "
         f"`win_quant` < 0.9: {info['off_grid_lowq']:.0%}, vs {wq_bad / max(n, 1):.0%} overall). L1 uses the same rule.", "",
         "Reproduce (after T4/T5; rewrites only this section of the README):", "", "```bash",
         "nice -n 10 python scripts/12_make_windows_mt.py",
         "nice -n 10 python scripts/12_render_mt.py", "```", "", README_END]
    return "\n".join(L)


def wide_summary(sfx: str) -> str | None:
    """'pass/N windows' from logs/12_check_src_wide.log (logs/12_check_src_wide_script.py.txt), if it was run."""
    log = LOG_DIR / "12_check_src_wide.log"
    if sfx or not log.exists():
        return None
    last = log.read_text(encoding="utf-8").strip().splitlines()[-1]
    if not last.startswith("# ") or "windows (seed" not in last:
        return None
    d = json.loads(last.split(": ", 1)[1].replace("'", '"'))
    n = d.get("pass", 0) + d.get("FAIL", 0)
    return f"{d.get('pass', 0)}/{n} pass"


def update_readme(section: str) -> str:
    old = README.read_text(encoding="utf-8")
    if README_BEGIN in old:
        i, j = old.index(README_BEGIN), old.index(README_END) + len(README_END)
        new, how = old[:i] + section + old[j:], "replaced"
    else:
        new, how = old.rstrip("\n") + "\n\n" + section + "\n", "appended"
    README.write_text(new, encoding="utf-8")
    return how


# --------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description="T12: render the MT windows as bar text and mido text")
    ap.add_argument("--limit", type=int, default=0, help="dev run on a seeded random sample of N windows")
    ap.add_argument("--index", default=None, help="windows parquet (default: windows_mt.parquet)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-bp", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--max-text-tokens", type=int, default=1500)
    ap.add_argument("--max-mido-tokens", type=int, default=1800)
    ap.add_argument("--check-src", type=int, default=20, help="windows for the independent pretty_midi check")
    ap.add_argument("--name", default=NAME, help=f"output name: data/out/<name>.jsonl, ... (default {NAME}; the "
                                                 "template rule and salt stay mt_v0's); README.md only with the default")
    ap.add_argument("--mido-name", default=MIDO_NAME, help=f"mido output name (default {MIDO_NAME})")
    ap.add_argument("--no-mido", action="store_true", help="do not write the mido jsonl (its checks still run)")
    ap.add_argument("--split", default=None, help="write this split on every line instead of the train/val hash "
                                                  "(S5a: test)")
    ap.add_argument("--l1-jsonl", default=str(L1_JSONL), help="L1 jsonl whose split every shared file must have "
                                                              "(default data/out/l1_v0.jsonl)")
    ap.add_argument("--no-review", action="store_true", help="do not write <name>_review.md")
    ap.add_argument("--val-only-from", default=None, metavar="PATH",
                    help="lakh_ids that may be val (.parquet / .jsonl with lakh_id, or text); every other file is "
                         "train (full-data build: data/index/windows_l1_files.parquet = v0's 5,000 files)")
    a = ap.parse_args()
    if a.split and a.val_only_from:
        sys.exit("[12r] --split and --val-only-from exclude each other")
    if (not re.fullmatch(r"[A-Za-z0-9_]+", a.name) or not re.fullmatch(r"[A-Za-z0-9_]+", a.mido_name)
            or (a.split is not None and not re.fullmatch(r"[a-z]+", a.split))):
        sys.exit(f"[12r] bad --name {a.name!r}, --mido-name {a.mido_name!r} or --split {a.split!r}")
    if a.split in ("train", "val"):
        sys.exit("[12r] --split train/val would bypass the hash split; leave --split out for train/val")
    if (a.name == NAME) != (a.mido_name == MIDO_NAME) and not a.no_mido:
        sys.exit("[12r] change --name and --mido-name together (or pass --no-mido)")
    a.tokenizer = a.tokenizer or find_tokenizer()
    if not a.tokenizer or not Path(a.tokenizer).exists():
        sys.exit("[12r] Llama 3.2 tokenizer.json not found; download meta-llama/Llama-3.2-1B tokenizer files "
                 "or pass --tokenizer PATH")
    t0 = time.time()
    sfx = f"_limit{a.limit}" if a.limit else ""
    v0_name = a.name == NAME
    lsfx = ("" if v0_name else f"_{a.name}") + sfx  # logs/12_check_src<lsfx>.log, logs/12_failures<lsfx>.tsv
    index = Path(a.index).resolve() if a.index else INDEX_DIR / "windows_mt.parquet"
    idx = pd.read_parquet(index)
    n_index = len(idx)
    if a.limit:
        idx = idx.sample(n=min(a.limit, len(idx)), random_state=a.seed)
    idx = idx.sort_values("window_id").reset_index(drop=True)
    files_idx = pd.read_parquet(index.with_name(index.name.replace("windows_mt", "windows_mt_files")))
    src_paths = pd.read_parquet(V0, columns=["lakh_id", "path"]).set_index("lakh_id").path
    print(f"[12r] {len(idx):,} windows from {index.name} ({n_index:,} rows); {a.workers} workers", flush=True)

    rows = idx.to_dict("records")
    by_file: dict[str, list[dict]] = {}
    for r in rows:
        by_file.setdefault(r["lakh_id"], []).append(r)
    tasks = [(lid, src_paths[lid], rs) for lid, rs in by_file.items()]
    cfg = {"tokenizer": a.tokenizer, "max_text_tokens": a.max_text_tokens, "val_bp": a.val_bp, "split": a.split,
           "val_only": W.read_lakh_ids([a.val_only_from]) if a.val_only_from else None}
    if cfg["val_only"] is not None:
        print(f"[12r] --val-only-from {a.val_only_from}: {len(cfg['val_only']):,} files may be val, every other file "
              "is train", flush=True)
    results = {}
    fails: list[tuple[str, str, str]] = []
    every = max(len(tasks) // 5, 1)
    with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        for i, res in enumerate(pool.imap_unordered(render_file, tasks, chunksize=4), 1):
            for rec, mrec, f, info in res:
                fails += [(info["id"], c, d) for c, d in f]
                if rec is not None:
                    results[rec["id"]] = (rec, mrec, info)
            if i % every == 0 or i == len(tasks):
                print(f"[12r] {i:,}/{len(tasks):,} files  failures={len(fails)}  {time.time() - t0:.0f}s", flush=True)
    recs = [results[r["window_id"]][0] for r in rows if r["window_id"] in results]
    infos = {k: v[2] for k, v in results.items()}

    # mido keep rule
    mrecs: dict[str, dict] = {}
    drop_text = drop_total = 0
    for rec in recs:
        m = results[rec["id"]][1]
        if m["n_text_tokens"] > a.max_mido_tokens:
            drop_text += 1
        elif m["n_text_tokens"] + m["n_midi_tokens"] > MAX_TOTAL_TOKENS:
            drop_total += 1
        else:
            mrecs[rec["id"]] = m

    # whole-set checks
    df = flatten(recs) if recs else pd.DataFrame(columns=["id", "lakh_id", "split"])
    split_of = df.groupby("lakh_id").split.nunique()
    fails += [(lid, "split_overlap", "lakh_id in train and val") for lid in sorted(split_of[split_of > 1].index)]
    l1_split = {}
    with Path(a.l1_jsonl).open(encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            l1_split[d["lakh_id"]] = d["split"]
    mt_split = df.groupby("lakh_id").split.first().to_dict()
    common = sorted(set(mt_split) & set(l1_split))
    fails += [(lid, "split_vs_l1", f"mt {mt_split[lid]} vs l1 {l1_split[lid]}") for lid in common if mt_split[lid] != l1_split[lid]]
    src = pd.read_parquet(FILES, columns=["lakh_id", "split"]).set_index("lakh_id").split
    fails += [(lid, "not_midicaps_train", "") for lid in sorted(set(df.lakh_id) - set(src[src == "train"].index))]
    eval_ids = {s.strip() for s in EVAL_IDS.read_text().split() if s.strip()}
    fails += [(lid, "midillm_eval_id", "") for lid in sorted(set(df.lakh_id) & eval_ids)]

    # independent pretty_midi check against the source songs
    n_chk = min(a.check_src, len(idx))
    chk_rows = idx.sample(n=n_chk, random_state=a.seed + 1).to_dict("records") if n_chk else []
    chk_lines, n_src_ok = [], 0
    for r in chk_rows:
        try:
            ok, msg = pm_check(r, RAW / src_paths[r["lakh_id"]])
        except Exception as ex:  # noqa: BLE001
            ok, msg = False, f"{r['window_id']}: error {type(ex).__name__}: {ex}"
        n_src_ok += ok
        chk_lines.append(msg)
        if not ok:
            fails.append((r["window_id"], "pretty_midi_vs_source", msg))
    chk_log = LOG_DIR / f"12_check_src{lsfx}.log"
    chk_log.write_text("\n".join(
        [f"# 12_render_mt.py independent check (notes: pretty_midi; tempo / time signatures: mido, all tracks), {time.strftime('%Y-%m-%d')}, {n_chk} windows "
         f"sampled with seed {a.seed + 1} from {index.name}",
         "# window->source: window notes with a same-program, same-pitch source note within 1/8 beat (zero-length source "
         "notes, which pretty_midi drops, matched via mido); source->window: every source note with onset in "
         "[0, end - 1/8 beat) has one in the window; durations: informational"]
        + ["# bar line: from the time-signature events (mido, all tracks; spec rule); get_downbeats() shown for information"]
        + chk_lines + [f"{n_src_ok}/{n_chk} windows pass all independent checks"]) + "\n", encoding="utf-8")

    if fails:
        fpath = LOG_DIR / f"12_failures{lsfx}.tsv"
        with fpath.open("w", encoding="utf-8") as fh:
            fh.write("id\tcheck\tdetail\n")
            fh.writelines(f"{w}\t{c}\t{d}\n" for w, c, d in fails)
        print(f"[12r] ASSERTION FAILURES: {len(fails)} in {len({w for w, _, _ in fails})} windows/files -> "
              f"{fpath.relative_to(ROOT)}; by check {dict(Counter(c for _, c, _ in fails))}")
        print("[12r] nothing written to data/out/")
        return 1
    assert len(recs) == len(idx), (len(recs), len(idx))

    df["text_tokens"] = df.n_text_tokens
    df["mido_tokens"] = df.id.map(lambda i: infos[i]["n_mido_tokens"])
    df["mido_kept"] = df.id.isin(mrecs)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl, mjsonl = OUT_DIR / f"{a.name}{sfx}.jsonl", OUT_DIR / f"{a.mido_name}{sfx}.jsonl"
    with jsonl.open("w", encoding="utf-8") as fh:
        for rec in recs:
            fh.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
    if not a.no_mido:
        with mjsonl.open("w", encoding="utf-8") as fh:
            for rec in recs:
                if rec["id"] in mrecs:
                    fh.write(json.dumps(mrecs[rec["id"]], ensure_ascii=False, allow_nan=False) + "\n")

    # read back what was written
    back = [json.loads(x) for x in jsonl.read_text(encoding="utf-8").splitlines()]
    mback = [] if a.no_mido else [json.loads(x) for x in mjsonl.read_text(encoding="utf-8").splitlines()]
    by_id = {r["id"]: r for r in back}
    assert [r["id"] for r in back] == [r["window_id"] for r in rows]
    assert a.split is None or {r["split"] for r in back} == {a.split}
    assert a.no_mido or [r["id"] for r in mback] == [r["id"] for r in back if r["id"] in mrecs]
    same = ("id", "lakh_id", "split", "level", "template_id", "start_bar", "n_bars", "midi_path", "n_midi_tokens", "attrs")
    assert all(all(m[k] == by_id[m["id"]][k] for k in same) and m["format"] == "mido" for m in mback)

    written = [f"{jsonl.relative_to(ROOT)} ({len(back):,})"] + ([] if a.no_mido else [f"{mjsonl.name} ({len(mback):,})"])
    review = OUT_DIR / f"{a.name}{sfx}_review.md"
    if not a.no_review:
        ids = write_review(review, recs, mrecs, df, src_paths.to_dict(), a.seed)
        written.append(f"{review.name} ({len(ids)} samples)")
    over15 = int(files_idx.rejects.map(lambda s: json.loads(s).get("over_15_parts", 0)).sum())
    over15_files = int(files_idx.rejects.map(lambda s: json.loads(s).get("over_15_parts", 0) > 0).sum())
    info = {"date": time.strftime("%Y-%m-%d"), "val_bp": a.val_bp, "n_common_l1": len(common), "over15": over15,
            "over15_files": over15_files, "mido_drop_total": drop_total,
            "bytes_identical": sum(bool(v.get("bytes_identical")) for v in infos.values()),
            "n_src_check": n_chk, "n_src_ok": n_src_ok, "wide": wide_summary(sfx) if v0_name else None}
    if v0_name:  # the README section describes v0; another --name never touches README.md
        off = (df.start_tick % (df.src_tpq / 4)) != 0
        info["off_grid"] = int(off.sum())
        info["off_grid_lowq"] = float((df[off].win_quant < QUANT_OK).mean()) if off.any() else 0.0
        section = readme_section(df, recs, mrecs, info)
        if a.limit:
            (OUT_DIR / f"README_mt{sfx}.md").write_text(section + "\n", encoding="utf-8")
            how = f"section written to README_mt{sfx}.md (README.md untouched)"
        else:
            how = "README.md section " + update_readme(section)
    else:
        how = "README.md untouched (--name is not mt_v0)"

    q = lambda s: f"min {s.min():,} q50 {s.median():,.0f} q95 {s.quantile(.95):,.0f} q99 {s.quantile(.99):,.0f} max {s.max():,}"  # noqa: E731
    print(f"[12r] wrote {', '.join(written)}; {how}")
    print(f"[12r] assertions: 0 failures; pretty_midi vs source {n_src_ok}/{n_chk} -> {chk_log.relative_to(ROOT)}")
    split_counts = []
    for k, s in enumerate((a.split,) if a.split else ("train", "val")):
        part = df[df.split == s]
        split_counts.append(f"{s} {len(part):,}" + (" windows / " if k == 0 else " / ") + f"{part.lakh_id.nunique():,}"
                            + (" files" if k == 0 else ""))
    print(f"[12r] split: {', '.join(split_counts)}; "
          f"{len(common):,} files shared with {Path(a.l1_jsonl).stem}, all same split")
    print(f"[12r] windows {len(df):,}, parts {int(df.n_parts.sum()):,}, notes {int(df.n_notes.sum()):,}; "
          f"n_parts {df.n_parts.value_counts().sort_index().to_dict()}")
    print(f"[12r] bar text tokens: {q(df.text_tokens)}")
    print(f"[12r] mido text tokens: {q(df.mido_tokens)}")
    print(f"[12r] MIDI tokens: {q(df.n_midi_tokens)}; bar text+MIDI max {int((df.text_tokens + df.n_midi_tokens).max()):,}")
    print(f"[12r] mido {'would keep (not written: --no-mido)' if a.no_mido else 'kept'} {len(mrecs):,} / dropped "
          f"{len(df) - len(mrecs):,} (text > {a.max_mido_tokens}: {drop_text:,}; "
          f"total > {MAX_TOTAL_TOKENS} only: {drop_total:,}); skipped >15 parts: {over15:,} candidates in {over15_files:,} files")
    print(f"[12r] templates {df.template_id.value_counts().sort_index().to_dict()}; byte-identical mido rebuild "
          f"{info['bytes_identical']:,}/{len(df):,}; done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
