"""T12 (part 1): cut multi-track (MT) windows -- all non-drum parts of 1-4 bars of 4/4 at a constant tempo.

Input : the same 5,000 files as L1 (v0_files.parquet sampled with T4's seed; asserted equal to
        data/index/windows_l1_files.parquet), raw MIDI under data/raw/midicaps/.
Output: data/windows/mt/<lakh_id>_<k>.mid          one window .mid (one track, one channel per part)
        data/index/windows_mt.parquet              one row per window
        data/index/windows_mt_files.parquet        one row per sampled file (n_windows, why 0, reject counts)
        data/index/windows_mt_summary.md           distributions + reject reasons
(with --limit N: the first N files of that sample, data/windows/mt_limitN/ and *_limitN.* names)
(with --tag T: data/windows/mt_T/, windows_mt_T.parquet, windows_mt_files_T.parquet, windows_mt_T_summary.md)

Test set (S5a): --exclude-files and --tag as in 04_make_windows.py (the same pool and pandas sample, so with the
same --n-files / --seed / --exclude-files the files are those of `04_make_windows.py --tag T`; asserted against
windows_l1_files_T.parquet when it exists). Every window rule is unchanged.

Rules (PLAN.md T12 + the multi-track design defaults; T4's rules where T12 does not say otherwise):
  * meter / tempo exactly as T4 (meter_bar_starts / tempo_map / tempo_for are imported from
    04_make_windows.py): the window lies inside one 4/4 stretch (bar lines counted from that stretch's
    time-signature event) and the integer-rounded tempo is constant inside it.
  * parts: every non-drum source track goes in; tracks with the same program are merged into one part
    (relabel.mtfmt.quantize_parts = the exact meaning of the text). At least 2 parts must have notes in
    the window after quantization; at most 15 (one MIDI channel each, channel 9 skipped) -- a window with
    more is skipped and counted (reject reason "over_15_parts"). At least 4 notes in all (T4's minimum).
  * budget: MIDI <= 500 anticipation tokens (<= 166 notes) and text <= 1,500 Llama 3.2 tokens with EVERY
    one of the 5 templates (so 12_render_mt.py may pick any). n_bars is drawn uniformly from 1..4 (as L1);
    over budget -> the same start with one bar less, down to 1 bar; still over -> a new random start.
  * every note < 10 s (anticipation truncates durations >= MAX_DUR) and the window < 100 s.
  * the .mid is written with mido from the quantize_parts output: type 1, ONE track, tpq 480,
    time_signature 4/4, set_tempo = integer BPM, then one program_change per part (parts in ascending
    program order on channels 0-8, 10-15), then the notes (velocity 80; note_off velocity 80 like the
    symusic-written L1 windows; at one tick note-offs before note-ons, then by channel, pitch), end_of_track.
    Both text formats (bar/note-name and mido) are made from this same file by 12_render_mt.py.
  * every window is verified and dropped if a check fails (a failure is counted and reported):
      readback  - mido and symusic both read back exactly the quantized parts (program -> notes), the
                  channel layout, one program_change per channel, tempo, 4/4, tpq 480;
      anticip   - anticipation tokens == 3 x notes, <= 500, no truncation, and every note's instrument ==
                  its part's program (each token triple matched to its note; time/duration within 10 ms);
      text      - text_to_parts(parts_to_text(q, ..., t), 480) == q for all 5 templates.

Usage:
  nice -n 10 python scripts/12_make_windows_mt.py --limit 50     # dev
  nice -n 10 python scripts/12_make_windows_mt.py                # v0: the 5,000 L1 files
  nice -n 10 python scripts/12_make_windows_mt.py --exclude-files data/index/windows_l1_files.parquet \\
      --n-files N --seed 1 --tag test                            # S5a test set (the L1 test files)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import mido
import numpy as np
import pandas as pd
import symusic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_script(stem: str):
    spec = importlib.util.spec_from_file_location(f"_script_{stem}", ROOT / "scripts" / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_T4 = _load_script("04_make_windows")
meter_bar_starts, tempo_map, tempo_for = _T4.meter_bar_starts, _T4.tempo_map, _T4.tempo_for
read_lakh_ids, sample_v0, output_suffix = _T4.read_lakh_ids, _T4.sample_v0, _T4.output_suffix

from anticipation import convert as anticip_convert  # noqa: E402
from anticipation.vocab import DUR_OFFSET, MAX_DUR, NOTE_OFFSET, TIME_OFFSET, TIME_RESOLUTION  # noqa: E402
from relabel.mtfmt import N_TEMPLATES, gm_name, parts_to_text, quantize_parts, text_to_parts  # noqa: E402
from relabel.tokens import find_tokenizer  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

RAW = ROOT / "data" / "raw" / "midicaps"
INDEX_DIR = ROOT / "data" / "index"
WIN_ROOT = ROOT / "data" / "windows"
L1_FILES = INDEX_DIR / "windows_l1_files.parquet"

OUT_TPQ = 480
VELOCITY = 80
MIN_PARTS, MAX_PARTS = 2, 15
MIN_NOTES = 4
MAX_MIDI_TOKENS = 500
MAX_NOTES = MAX_MIDI_TOKENS // 3  # 166
MAX_NOTE_S = (MAX_DUR - 0.5) / 100.0  # anticipation rounds to 10 ms; >= MAX_DUR ticks is truncated
MAX_WINDOW_S = 100.0  # anticipation MAX_TIME_IN_SECONDS
ATTEMPTS = 60
CHANNELS = tuple(c for c in range(16) if c != 9)  # 15 melodic channels; 9 = GM drums
assert len(CHANNELS) == MAX_PARTS

CFG: dict = {}  # filled in each worker by _init


# --------------------------------------------------------------------------- window .mid (shared with 12_render_mt.py)

def channel_map(programs) -> dict[int, int]:
    """program -> channel: ascending programs on channels 0-8, 10-15."""
    progs = sorted(programs)
    if len(progs) > MAX_PARTS:
        raise ValueError(f"{len(progs)} parts > {MAX_PARTS} channels")
    return dict(zip(progs, CHANNELS))


def build_window_midi(q: dict, bpm: int) -> mido.MidiFile:
    """The target MIDI of a window: q = {program: [(pitch, start, dur), ...]} at OUT_TPQ ticks."""
    chan = channel_map(q)
    tr = mido.MidiTrack()
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    for program, ch in chan.items():
        tr.append(mido.Message("program_change", channel=ch, program=program, time=0))
    ev = []  # (tick, 0 = off / 1 = on, channel, pitch)
    for program, notes in q.items():
        ch = chan[program]
        for p, s, d in notes:
            ev.append((int(s), 1, ch, int(p)))
            ev.append((int(s + d), 0, ch, int(p)))
    ev.sort()
    now = 0
    for tick, on, ch, p in ev:
        tr.append(mido.Message("note_on" if on else "note_off", channel=ch, note=p, velocity=VELOCITY, time=tick - now))
        now = tick
    tr.append(mido.MetaMessage("end_of_track", time=0))
    return mido.MidiFile(type=1, ticks_per_beat=OUT_TPQ, tracks=[tr])


def decode_window_midi(mid: mido.MidiFile) -> tuple[dict, dict[int, list[tuple[int, int, int]]]]:
    """(header, parts) of a window MIDI read message by message (mido only, no symusic).

    header: type, tpq, n_tracks, tempos [(tick, tempo)], time_sigs [(tick, num, den)],
    program_changes [(tick, channel, program)], unpaired (note-offs without note-on + notes never closed),
    other (Counter of message types that are not part of the layout), note_channels (sorted set).
    parts: program -> notes (pitch, start, dur) sorted by (start, pitch, dur); a channel's program is the
    one set by its program_change (0 if none).
    """
    hdr = {"type": mid.type, "tpq": int(mid.ticks_per_beat), "n_tracks": len(mid.tracks), "tempos": [],
           "time_sigs": [], "program_changes": [], "unpaired": 0, "other": Counter(), "note_channels": set()}
    prog_of: dict[int, int] = {}
    open_: dict[tuple[int, int], list[int]] = {}
    parts: dict[int, list[tuple[int, int, int]]] = {}
    for track in mid.tracks:
        now = 0
        for m in track:
            now += m.time
            if m.type == "set_tempo":
                hdr["tempos"].append((now, m.tempo))
            elif m.type == "time_signature":
                hdr["time_sigs"].append((now, m.numerator, m.denominator))
            elif m.type == "program_change":
                hdr["program_changes"].append((now, m.channel, m.program))
                prog_of[m.channel] = m.program
            elif m.type == "note_on" and m.velocity > 0:
                hdr["note_channels"].add(m.channel)
                open_.setdefault((m.channel, m.note), []).append(now)
            elif m.type in ("note_on", "note_off"):
                stack = open_.get((m.channel, m.note))
                if not stack:
                    hdr["unpaired"] += 1
                    continue
                s = stack.pop(0)  # first in, first out (as symusic and anticipation pair them)
                parts.setdefault(prog_of.get(m.channel, 0), []).append((m.note, s, now - s))
            elif m.type != "end_of_track":
                hdr["other"][m.type] += 1
    hdr["unpaired"] += sum(len(v) for v in open_.values())
    hdr["note_channels"] = sorted(hdr["note_channels"])
    return hdr, {p: sorted(parts[p], key=lambda n: (n[1], n[0], n[2])) for p in sorted(parts)}


def header_problems(hdr: dict, programs, bpm: int) -> list[str]:
    """Layout checks of a window MIDI header against the expected programs and tempo."""
    chan = channel_map(programs)
    want_pc = [(0, ch, p) for p, ch in chan.items()]
    bad = []
    if hdr["type"] != 1 or hdr["n_tracks"] != 1:
        bad.append(f"type {hdr['type']} / {hdr['n_tracks']} tracks")
    if hdr["tpq"] != OUT_TPQ:
        bad.append(f"tpq {hdr['tpq']}")
    if hdr["tempos"] != [(0, mido.bpm2tempo(bpm))]:
        bad.append(f"tempos {hdr['tempos']}")
    if hdr["time_sigs"] != [(0, 4, 4)]:
        bad.append(f"time_sigs {hdr['time_sigs']}")
    if hdr["program_changes"] != want_pc:
        bad.append(f"program_changes {hdr['program_changes']} != {want_pc}")
    if hdr["note_channels"] != sorted(chan.values()) or 9 in hdr["note_channels"]:
        bad.append(f"note channels {hdr['note_channels']}")
    if hdr["unpaired"] or hdr["other"]:
        bad.append(f"unpaired {hdr['unpaired']}, other {dict(hdr['other'])}")
    return bad


def symusic_parts(sc: symusic.Score) -> tuple[dict, dict[int, list[tuple[int, int, int]]]]:
    """(header, {program: notes}) as symusic reads a file (tracks with notes; one per program expected)."""
    tracks = [t for t in sc.tracks if len(t.notes)]
    hdr = {"tpq": int(sc.ticks_per_quarter), "drums": [bool(t.is_drum) for t in tracks],
           "programs": [int(t.program) for t in tracks],
           "qpm": [round(float(t.qpm), 4) for t in sc.tempos],
           "time_sigs": [(int(t.numerator), int(t.denominator)) for t in sc.time_signatures]}
    parts = {int(t.program): sorted(((int(n.pitch), int(n.time), int(n.duration)) for n in t.notes),
                                    key=lambda n: (n[1], n[0], n[2])) for t in tracks}
    return hdr, {p: parts[p] for p in sorted(parts)}


def anticipation_check(path: Path, q: dict, bpm: int) -> tuple[str | None, int]:
    """(failed check or None, n_tokens): 3 tokens per note, no truncation, <= 500, instrument == program."""
    compound = anticip_convert.midi_to_compound(str(path))
    tokens, truncations = anticip_convert.compound_to_events(compound, stats=True)
    n_notes = sum(len(v) for v in q.values())
    if truncations or len(tokens) != 3 * n_notes or len(tokens) > MAX_MIDI_TOKENS:
        return "anticip_count", len(tokens)
    got = sorted(((n - NOTE_OFFSET) // 128, (n - NOTE_OFFSET) % 128, t - TIME_OFFSET, d - DUR_OFFSET)
                 for t, d, n in zip(tokens[0::3], tokens[1::3], tokens[2::3]))
    unit = 60.0 / bpm / OUT_TPQ * TIME_RESOLUTION  # 10 ms units per tick
    want = sorted((prog, p, s * unit, d * unit) for prog, notes in q.items() for p, s, d in notes)
    for g, w in zip(got, want):
        if g[0] != w[0]:
            return "anticip_instrument", len(tokens)
        if g[1] != w[1] or abs(g[2] - w[2]) > 1 + 1e-6 or abs(g[3] - w[3]) > 1 + 1e-6:
            return "anticip_note", len(tokens)
    return None, len(tokens)


def verify_window(path: Path, q: dict, bpm: int) -> tuple[str | None, int]:
    """All per-window checks on the written .mid; (failed check or None, n_midi_tokens)."""
    hdr, parts = decode_window_midi(mido.MidiFile(str(path)))
    if header_problems(hdr, q, bpm) or parts != q:
        return "readback_mido", 0
    shdr, sparts = symusic_parts(symusic.Score(str(path)))
    if (shdr["tpq"] != OUT_TPQ or any(shdr["drums"]) or len(set(shdr["programs"])) != len(shdr["programs"])
            or len(shdr["qpm"]) != 1 or abs(shdr["qpm"][0] - bpm) > 1e-3 or shdr["time_sigs"] != [(4, 4)]
            or sparts != q):
        return "readback_symusic", 0
    return anticipation_check(path, q, bpm)


# --------------------------------------------------------------------------- source parts

def load_source(path: Path):
    """(score, tpq, parts, end_tick, n_nondrum_tracks): parts = {program: (t, d, p, track_ids)} (non-drum,
    same-program tracks merged, onsets sorted)."""
    score = symusic.Score(str(path))
    tpq = int(score.ticks_per_quarter)
    by_prog: dict[int, list] = {}
    end_tick, n_nd = 0, 0
    for ti, tr in enumerate(score.tracks):
        if len(tr.notes) == 0:
            continue
        a = tr.notes.numpy()
        t_arr, d_arr = a["time"].astype(np.int64), a["duration"].astype(np.int64)
        end_tick = max(end_tick, int((t_arr + d_arr).max()))
        if tr.is_drum:
            continue
        n_nd += 1
        by_prog.setdefault(int(tr.program), []).append((ti, t_arr, d_arr, a["pitch"].astype(np.int64)))
    parts = {}
    for prog in sorted(by_prog):
        items = by_prog[prog]
        t = np.concatenate([x[1] for x in items])
        d = np.concatenate([x[2] for x in items])
        p = np.concatenate([x[3] for x in items])
        o = np.argsort(t, kind="stable")
        parts[prog] = (t[o], d[o], p[o], [x[0] for x in items])
    return score, tpq, parts, end_tick, n_nd


def raw_window_parts(parts: dict, b: int, e: int, lead: int) -> tuple[dict, np.ndarray]:
    """({program: [(pitch, start - b, dur)]} for onsets in [b - lead, e), onsets in [b, e) - b of all parts)."""
    raw, inside = {}, []
    for prog, (t, d, p, _) in parts.items():
        lo, hi = int(np.searchsorted(t, b - lead)), int(np.searchsorted(t, e))
        if hi > lo:
            raw[prog] = [(int(p[i]), int(t[i] - b), int(d[i])) for i in range(lo, hi)]
            tt = t[lo:hi]
            inside.append(tt[tt >= b] - b)
    return raw, (np.concatenate(inside) if inside else np.zeros(0, np.int64))


def win_quant_of(onsets: np.ndarray, tpq: int) -> float:
    """Share of source onsets within +-1/32 beat of the 1/16 grid (T4's definition), NaN if none."""
    if not len(onsets):
        return float("nan")
    r = np.mod(onsets.astype(np.float64), tpq / 4.0)
    return float(np.mean(np.minimum(r, tpq / 4.0 - r) <= tpq / 32.0 + 1e-9))


# --------------------------------------------------------------------------- one file

SHRINK = {"raw_note_count", "midi_tokens", "text_tokens"}  # over budget -> try one bar less


def try_window(parts, tpq, b, n_bars, stretch_end, taken, tsegs):
    """('ok', info) or (reject_reason, None) for the window [b, b + n_bars bars)."""
    e = b + n_bars * 4 * tpq
    if e > stretch_end:
        return "not_4/4_whole_window", None
    if any(b < te and ts < e for ts, te in taken):
        return "overlaps_previous_window", None
    tp = tempo_for(tsegs, b, e)
    if tp is None:
        return "tempo_changes_in_window", None
    bpm, src_qpm = tp
    raw, inside = raw_window_parts(parts, b, e, tpq // 4)
    if sum(len(v) for v in raw.values()) > 3 * MAX_NOTES:
        return "raw_note_count", None
    try:
        q = {p: [tuple(n) for n in ns] for p, ns in quantize_parts(raw, tpq, n_bars, OUT_TPQ).items()}
    except ValueError:
        return "quantize_error", None
    if len(q) < MIN_PARTS:
        return "fewer_than_2_parts", None
    if len(q) > MAX_PARTS:
        return "over_15_parts", None
    n_notes = sum(len(v) for v in q.values())
    if n_notes < MIN_NOTES:
        return "fewer_than_4_notes", None
    if n_notes > MAX_NOTES:
        return "midi_tokens", None
    max_note_s = max(d for ns in q.values() for _, _, d in ns) / OUT_TPQ * 60.0 / bpm
    if max_note_s >= MAX_NOTE_S or n_bars * 4 * 60.0 / bpm >= MAX_WINDOW_S:
        return "longnote", None
    meta = {"bpm": bpm, "n_bars": n_bars, "tpq": OUT_TPQ}
    try:
        texts = [parts_to_text(q, meta, t) for t in range(N_TEMPLATES)]
        ok = all({p: [tuple(n) for n in ns] for p, ns in text_to_parts(x, OUT_TPQ).items()} == q for x in texts)
    except ValueError:
        ok = False
    if not ok:
        return "text", None
    n_tok = [len(x.ids) for x in CFG["tok"].encode_batch(texts, add_special_tokens=False)]
    if max(n_tok) > CFG["max_text_tokens"]:
        return "text_tokens", None
    return "ok", {"e": e, "bpm": bpm, "src_qpm": src_qpm, "q": q, "inside": inside, "n_tok": n_tok,
                  "max_note_s": max_note_s}


def process_file(task: tuple[str, str, int]) -> tuple[list[dict], dict, Counter]:
    lakh_id, rel_path, seed = task
    rej: Counter = Counter()
    frow = {"lakh_id": lakh_id, "n_windows": 0, "why_none": None, "n_bar_starts": 0,
            "n_nondrum_tracks": 0, "n_programs": 0, "rejects": "{}"}
    try:
        score, tpq, parts, end_tick, n_nd = load_source(RAW / rel_path)
    except Exception as ex:  # noqa: BLE001
        frow["why_none"] = f"load: {type(ex).__name__}"
        return [], frow, rej
    bar_starts = meter_bar_starts(score, end_tick)
    tsegs = tempo_map(score)
    frow.update(n_bar_starts=len(bar_starts), n_nondrum_tracks=n_nd, n_programs=len(parts))
    if len(parts) < MIN_PARTS:
        frow["why_none"] = "fewer than 2 non-drum programs in the file"
        return [], frow, rej
    if not bar_starts:
        frow["why_none"] = "no 4/4 bar"
        return [], frow, rej

    rng = np.random.default_rng([int(lakh_id[:16], 16), seed, 12])  # T12's own stream
    taken: list[tuple[int, int]] = []
    rows = []
    out_dir: Path = CFG["out_dir"]
    for _ in range(ATTEMPTS):
        if len(rows) >= CFG["max_windows"]:
            break
        b, bar_no, stretch_end = bar_starts[rng.integers(len(bar_starts))]
        n_drawn = int(rng.integers(1, 5))
        for n_bars in range(n_drawn, 0, -1):
            why, info = try_window(parts, tpq, b, n_bars, stretch_end, taken, tsegs)
            if why == "ok":
                break
            rej[why] += 1
            if why not in SHRINK:
                break
        if why != "ok":
            continue
        k = len(rows)
        wid = f"{lakh_id}_{k}"
        path = out_dir / f"{wid}.mid"
        q, bpm = info["q"], info["bpm"]
        try:
            build_window_midi(q, bpm).save(str(path))
            failed, n_tok = verify_window(path, q, bpm)
        except Exception as ex:  # noqa: BLE001  (e.g. an assert inside anticipation)
            failed, n_tok = f"error:{type(ex).__name__}", 0
        if failed:
            rej[failed] += 1
            path.unlink(missing_ok=True)
            continue
        e = info["e"]
        taken.append((b, e))
        progs = list(q)
        chan = channel_map(progs)
        pitches = [p for ns in q.values() for p, _, _ in ns]
        n_notes = len(pitches)
        bar_ticks = 4 * OUT_TPQ
        rows.append({
            "window_id": wid, "lakh_id": lakh_id, "k": k, "midi_path": str(path.relative_to(ROOT)),
            "start_tick": int(b), "start_bar": int(bar_no), "n_bars": n_bars, "n_bars_drawn": n_drawn,
            "bpm": bpm, "src_qpm": round(info["src_qpm"], 4),
            "n_parts": len(progs), "programs": progs, "instruments": [gm_name(p) for p in progs],
            "channels": [chan[p] for p in progs], "part_n_notes": [len(q[p]) for p in progs],
            "src_tracks": [[int(x) for x in parts[p][3]] for p in progs],
            "n_notes": n_notes, "n_raw_notes": int(len(info["inside"])), "n_midi_tokens": n_tok,
            "n_rest_bars": n_bars - len({s // bar_ticks for ns in q.values() for _, s, _ in ns}),
            "n_text_tokens_min": min(info["n_tok"]), "n_text_tokens_max": max(info["n_tok"]),
            "pitch_min": min(pitches), "pitch_max": max(pitches),
            "max_note_s": round(info["max_note_s"], 3), "win_quant": win_quant_of(info["inside"], tpq),
            "src_tpq": tpq, "out_tpq": OUT_TPQ,
        })
    frow["n_windows"] = len(rows)
    frow["rejects"] = json.dumps(dict(sorted(rej.items())))
    if not rows:
        frow["why_none"] = "no candidate passed (see reject reasons)"
    return rows, frow, rej


def _init(cfg: dict) -> None:
    CFG.update(cfg)
    CFG["tok"] = Tokenizer.from_file(cfg["tokenizer"])


# --------------------------------------------------------------------------- summary

def _q(s: pd.Series, qs=(0, 0.05, 0.25, 0.5, 0.75, 0.95, 1)) -> str:
    s = s.dropna().astype(float)
    if s.empty:
        return "(no values)"
    v = s.quantile(list(qs))
    return ("| " + " | ".join(f"q{int(q * 100)}" for q in qs) + " |\n|" + "---|" * len(qs) + "\n| "
            + " | ".join(f"{x:.4g}" for x in v) + " |")


def _vc(s: pd.Series, top: int = 15, sort_index: bool = False) -> str:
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


def write_summary(w: pd.DataFrame, f: pd.DataFrame, rej: Counter, path: Path, meta: dict) -> list[str]:
    over15_files = int(f.rejects.map(lambda s: json.loads(s).get("over_15_parts", 0) > 0).sum())
    progs = w.explode("instruments").instruments
    L = [f"# MT windows summary ({meta['out_name']})", "",
         f"- {time.strftime('%Y-%m-%d')}; the {meta['n_files']:,} files sampled for L1 (`v0_files.parquet`, seed "
         f"{meta['seed']}); up to {meta['max_windows']} windows per file; {meta['workers']} workers; "
         f"{meta['elapsed_min']:.1f} min.",
         *([f"- **Excluded before sampling**: {meta['n_excluded']:,} lakh_ids listed in "
            + ", ".join(f"`{p}`" for p in meta["exclude_files"])
            + f" ({meta['n_excluded_v0']:,} of them in `v0_files.parquet`); sampled from the other "
            f"{meta['n_pool']:,} files, as `04_make_windows.py` with the same options."] if meta.get("exclude_files") else []),
         f"- **{len(w):,} windows** from {int((f.n_windows > 0).sum()):,} files "
         f"({(f.n_windows > 0).mean():.1%} of sampled files gave at least one); "
         f"{int(w.n_parts.sum()):,} parts, {int(w.n_notes.sum()):,} notes.",
         "- Every window passed: mido + symusic read-back == quantize_parts, channel layout, anticipation "
         "tokens = 3 x notes with instrument = part program, text round trip with all 5 templates.",
         f"- **Skipped for > 15 parts**: {rej.get('over_15_parts', 0):,} candidate windows in {over15_files:,} files "
         f"({int((f.n_programs > MAX_PARTS).sum()):,} sampled files have > 15 non-drum programs in all).", ""]
    L += ["## windows per file", "", _vc(f.n_windows.astype(str), sort_index=True), ""]
    L += ["Files with no window:", "", _vc(f.loc[f.n_windows == 0, "why_none"].fillna("?")), ""]
    L += ["## n_bars (drawn 1..4, shortened when over budget)", "", _vc(w.n_bars.astype(str), sort_index=True), "",
          "n_bars drawn -> kept:", "", _vc(w.n_bars_drawn.astype(str) + " -> " + w.n_bars.astype(str), top=10), ""]
    L += ["## parts per window", "", _vc(w.n_parts.astype(str), top=14), ""]
    L += ["## notes per window", "", _q(w.n_notes), "", "notes by n_bars (median): "
          + ", ".join(f"{k} bar(s): {v:.0f}" for k, v in w.groupby("n_bars").n_notes.median().items()), ""]
    L += ["## MIDI tokens (anticipation, 3 per note; budget 500)", "", _q(w.n_midi_tokens), ""]
    L += ["## text tokens (Llama 3.2, no special tokens; max over the 5 templates; budget 1,500)", "",
          _q(w.n_text_tokens_max), "",
          f"tokens per note (min template): median {(w.n_text_tokens_min / w.n_notes).median():.1f}; "
          f"text + MIDI max: {int((w.n_text_tokens_max + w.n_midi_tokens).max())} (budget 2048).", ""]
    L += ["## n_rest_bars", "", _vc(w.n_rest_bars.astype(str) + " of " + w.n_bars.astype(str), top=10), ""]
    L += ["## instruments (parts, GM name)", "", _vc(progs, top=20), ""]
    L += ["## bpm", "", _q(w.bpm), ""]
    L += ["## win_quant (share of source onsets within +-1/32 beat of the grid)", "", _q(w.win_quant), "",
          f"windows with win_quant < 0.9: {int((w.win_quant < 0.9).sum()):,} ({(w.win_quant < 0.9).mean():.1%}).", ""]
    L += ["## candidate reject reasons (random attempts and shortened retries, all files)", "",
          "| reason | count |", "|---|---|"] + [f"| {k} | {v:,} |" for k, v in rej.most_common()]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return [
        f"windows={len(w):,} from {int((f.n_windows > 0).sum()):,}/{len(f):,} files; per-file "
        f"{f.n_windows.value_counts().sort_index().to_dict()}; parts={int(w.n_parts.sum()):,} notes={int(w.n_notes.sum()):,}",
        f"n_bars {w.n_bars.value_counts().sort_index().to_dict()}; n_parts q50={w.n_parts.median():.0f} max={w.n_parts.max()}",
        f"notes q50={w.n_notes.median():.0f} q95={w.n_notes.quantile(.95):.0f} max={w.n_notes.max()}; MIDI tokens max="
        f"{w.n_midi_tokens.max()}; text tokens (max tmpl) q50={w.n_text_tokens_max.median():.0f} max={w.n_text_tokens_max.max()}",
        f"skipped >15 parts: {rej.get('over_15_parts', 0):,} candidates in {over15_files} files; "
        f"win_quant<0.9: {(w.win_quant < 0.9).mean():.1%}",
        f"rejects: {dict(rej.most_common(8))}",
    ]


# --------------------------------------------------------------------------- main

def l1_sample(seed: int, n_files: int, exclude: set[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(v0_files, pool, T4's sample) -- the same call as 04_make_windows.py (``sample_v0``: v0_files without the
    ``exclude`` lakh_ids, then pandas' sample), in sampled order."""
    v0 = pd.read_parquet(INDEX_DIR / "v0_files.parquet", columns=["lakh_id", "path", "n_time_sigs", "time_sigs", "n_tempos"])
    v0_pool, sample = sample_v0(v0, n_files, seed, exclude)
    return v0, v0_pool, sample


def main() -> int:
    ap = argparse.ArgumentParser(description="T12: cut multi-track windows")
    ap.add_argument("--limit", type=int, default=0, help="dev run on the first N files of the L1 sample")
    ap.add_argument("--n-files", type=int, default=5000)
    ap.add_argument("--max-windows", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--tokenizer", default=None, help="Llama 3.2 tokenizer.json (default: HF cache)")
    ap.add_argument("--max-text-tokens", type=int, default=1500)
    ap.add_argument("--exclude-files", nargs="+", default=[], metavar="PATH",
                    help="lakh_ids never sampled, as 04_make_windows.py (S5a: data/index/windows_l1_files.parquet); "
                         "needs --tag")
    ap.add_argument("--tag", default="", help="suffix of every output name (data/windows/mt_<tag>/, "
                                              "windows_mt_<tag>.parquet, ...), letters and digits")
    a = ap.parse_args()
    if a.tag and not _T4.TAG_RE.match(a.tag):
        sys.exit(f"[12w] --tag must be letters and digits, not {a.tag!r}")
    if a.exclude_files and not a.tag:
        sys.exit("[12w] --exclude-files needs --tag (new output names; the v0 outputs are never overwritten)")
    a.tokenizer = a.tokenizer or find_tokenizer()
    if not a.tokenizer or not Path(a.tokenizer).exists():
        sys.exit("[12w] Llama 3.2 tokenizer.json not found; download meta-llama/Llama-3.2-1B tokenizer files "
                 "or pass --tokenizer PATH")

    t0 = time.time()
    exclude = read_lakh_ids(a.exclude_files) if a.exclude_files else set()
    v0, v0_pool, sample = l1_sample(a.seed, a.n_files, exclude)
    assert not set(sample.lakh_id) & exclude
    l1_files = INDEX_DIR / f"windows_l1_files{output_suffix(a.tag, 0)}.parquet"  # the L1 run with the same --tag
    if a.tag:
        if l1_files.exists():
            l1_ids = set(pd.read_parquet(l1_files, columns=["lakh_id"]).lakh_id)
            assert set(sample.lakh_id) == l1_ids, f"sample differs from the L1 files ({l1_files.name}): use the same " \
                                                  "--n-files / --seed / --exclude-files as 04_make_windows.py"
            print(f"[12w] sample == the L1 files of {l1_files.name} ({len(l1_ids):,})", flush=True)
        else:
            print(f"[12w] {l1_files.name} not found: sample not compared with an L1 run", flush=True)
    elif a.n_files == 5000 and a.seed == 0 and not exclude and L1_FILES.exists():
        l1_ids = set(pd.read_parquet(L1_FILES, columns=["lakh_id"]).lakh_id)
        assert set(sample.lakh_id) == l1_ids, "sample differs from the L1 files (windows_l1_files.parquet)"
    if a.limit:
        sample = sample.head(a.limit)  # a subset of the same 5,000
    sample = sample.sort_values("lakh_id")
    sfx = output_suffix(a.tag, a.limit)
    if exclude:
        print(f"[12w] excluded {len(exclude):,} lakh_ids ({len(v0) - len(v0_pool):,} of them in v0_files) -> pool "
              f"{len(v0_pool):,}; seed {a.seed}", flush=True)
    out_dir = WIN_ROOT / f"mt{sfx}"
    if out_dir.exists():
        n_old = len(list(out_dir.glob("*.mid")))
        shutil.rmtree(out_dir)  # this script's own output directory only
        print(f"[12w] removed previous {out_dir.relative_to(ROOT)} ({n_old:,} .mid)")
    out_dir.mkdir(parents=True)

    tasks = [(r.lakh_id, r.path, a.seed) for r in sample.itertuples()]
    print(f"[12w] {len(tasks):,} files (L1 sample of v0_files, {len(v0):,} rows); {a.workers} workers -> "
          f"{out_dir.relative_to(ROOT)}; text budget {a.max_text_tokens}, MIDI budget {MAX_MIDI_TOKENS}", flush=True)
    rows, frows, rej = [], [], Counter()
    every = max(len(tasks) // 5, 1)
    cfg = {"out_dir": out_dir, "max_windows": a.max_windows, "tokenizer": a.tokenizer,
           "max_text_tokens": a.max_text_tokens}
    with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
        for i, (r, fr, rj) in enumerate(pool.imap_unordered(process_file, tasks, chunksize=4), 1):
            rows += r
            frows.append(fr)
            rej.update(rj)
            if i % every == 0 or i == len(tasks):
                print(f"[12w] {i:,}/{len(tasks):,} files  windows={len(rows):,}  {time.time() - t0:.0f}s", flush=True)

    w = pd.DataFrame(rows).sort_values("window_id").reset_index(drop=True)
    f = pd.DataFrame(frows).sort_values("lakh_id").reset_index(drop=True)
    simple = sample.set_index("lakh_id")
    f["simple_file"] = f.lakh_id.map((simple.n_time_sigs == 1) & (simple.time_sigs == "4/4") & (simple.n_tempos <= 1))
    w_path = INDEX_DIR / f"windows_mt{sfx}.parquet"
    f_path = INDEX_DIR / f"windows_mt_files{sfx}.parquet"
    w.to_parquet(w_path, index=False)
    f.to_parquet(f_path, index=False)
    n_mid = len(list(out_dir.glob("*.mid")))
    assert n_mid == len(w), f".mid files on disk ({n_mid}) != rows ({len(w)})"
    meta = {"out_name": w_path.name, "n_files": len(tasks), "seed": a.seed, "max_windows": a.max_windows,
            "workers": a.workers, "elapsed_min": (time.time() - t0) / 60, "exclude_files": a.exclude_files,
            "n_excluded": len(exclude), "n_excluded_v0": len(v0) - len(v0_pool), "n_pool": len(v0_pool)}
    short = write_summary(w, f, rej, INDEX_DIR / f"windows_mt{sfx}_summary.md", meta)
    print(f"[12w] wrote {w_path.relative_to(ROOT)}, {f_path.name}, windows_mt{sfx}_summary.md; {n_mid:,} .mid")
    for s in short:
        print("[12w] " + s)
    print(f"[12w] done in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    sys.exit(main())
