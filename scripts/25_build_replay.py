#!/usr/bin/env python
"""S5c replay data (PLAN.md task card S5c): MidiCaps' own "caption -> MIDI" pairs -- the kind of example MIDI-LLM was
fine-tuned on -- to mix into the S5d joint SFT runs (S5b: SFT on L1 / MT alone breaks the caption mode).

One row per MidiCaps file (relabel/capeval.replay_row; level REPLAY, sftdata.NO_EOS_LEVELS):
  input_ids = [BOS] + tok(SYSTEM + caption + " ") + [183282]          the original prompt (sftfmt.prompt_ids)
            + the opening of the file's own MIDI: anticipation events with AMT's REST padding, shifted so that the
              first triplet is at time 0 (capeval.relativize, like AMT's sequence tokenizer; --time-origin file keeps
              file time = S5b's reference rows), whole triplets, total <= 2048, before 100 s (capeval.cut_reference)
  and no EOS (the original never stops). Labels as SFT (prompt -100, MIDI tokens count). Fields as the other data/sft
  rows (n_bars / bpm / win_quant null; programs with 128 = drums) + text (the caption), location, meta (MidiCaps
  fields), replay (cut, shift, n_rest, last_time, file_tokens) and pick (seed, pool, rank).

Sampling: MidiCaps train files (test_set False) minus the v0 sample (5,000 files: every L1 / MT window), the S5a test
files (100) and MIDI-LLM's 896 evaluation ids, sorted, shuffled with --seed and taken in that order; a file is skipped
when it is missing, anticipation cannot convert it, or its row would hold no note. --val-from train (default: S5c
found that the original model was trained on MidiCaps test_set files): the first --n-val usable files are val, the
next --n-train are train. --val-from test: val from MidiCaps test_set minus the 896 ids (same seed), train from the
start of the train order.

Output (--out-dir, default data/sft; --limit N adds _limit<N> to the names and shrinks the counts):
  replay_r20.jsonl   --n-train train rows (6,636 = 20% of L1 + MT train + replay), then --n-val val rows (200)
  replay_r10.jsonl   the first --n-small train rows of replay_r20 (2,949 = 10%), then the same val rows
  summary_replay.md  how the original built its sequences (sources) and what the rows do; sampling; lengths; the S5b
                     section-5 cost table with the real lengths; content against S5b's 200 reference rows; checks; md5
Checks (any failure: exit 1, nothing written): every row passes sftdata.check_row (whole triplets, no EOS, <= 2048);
unique ids; no overlap with the excluded files, the 896 ids and the other data/sft token files; train and val
disjoint; MidiCaps split as intended; r10 = the first rows of r20 + the same val rows; --check-mido rows decoded note
by note against the MIDI file read with mido alone (10 ms) up to the cut, with REST padding as AMT's; their prompts
rebuilt the way MIDI-LLM's generate_transformers.py builds them; their targets = capeval.reference_ids shifted.

Full-data build (2026-12-06, L1 / MT from all eligible files; --tag all): ONE file replay_<tag>_r10.jsonl = --n-train
train rows (10% of the full-data rows) + the same --n-val val rows, from the same pool, seed and order as v0's
replay_r10.jsonl (the default --exclude is unchanged), so its first --n-small train rows and its val rows must equal
--same-as (v0: data/sft/replay_r10.jsonl) byte for byte; summary_replay_<tag>.md. --train-may-share names token files in
--check-sft-dir (l1_all_rest.jsonl mt_all_rest.jsonl) whose files the replay TRAIN rows may share: the full L1 / MT data
covers most MidiCaps train files, so the v0 rule (no shared file at all) would leave too few files for 10%; the replay
VAL rows must still share no file with them (the full L1 / MT build excludes these 200 files).

Usage (midi-data env, Mac, no model; a few minutes):
  nice -n 10 python scripts/25_build_replay.py --limit 200 --out-dir <scratch dir>     # dev run
  nice -n 10 python scripts/25_build_replay.py                                         # data/sft/replay_r{20,10}.jsonl
  python scripts/25_build_replay.py --tag all --n-train N --n-small 2949 --same-as data/sft/replay_r10.jsonl \\
      --train-may-share l1_all_rest.jsonl mt_all_rest.jsonl --train-data      # full data (train/jobs/build_all.sbatch)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mido  # noqa: E402
import pandas as pd  # noqa: E402
from anticipation.vocab import AUTOREGRESS  # noqa: E402

from relabel import capeval, sftdata, sftfmt  # noqa: E402
from relabel.sftfmt import LLAMA_VOCAB_SIZE, MAX_LEN, MIDI_BOS  # noqa: E402

V = LLAMA_VOCAB_SIZE
IDX = ROOT / "data" / "index"
SFT = ROOT / "data" / "sft"
MIDICAPS = ROOT / "data" / "raw" / "midicaps" / "train.json"
MIDI_ROOT = ROOT / "data" / "raw" / "midicaps"
EVAL_IDS = ROOT / "data" / "raw" / "midillm_eval_lakh_ids.txt"
V0_FILES = (IDX / "windows_l1_files.parquet", IDX / "windows_mt_files.parquet")  # the v0 sample: all L1 / MT windows
TEST_FILES = (IDX / "windows_l1_files_test.parquet", IDX / "windows_mt_files_test.parquet")  # S5a test files
CAP = SFT / "cap_eval200.jsonl"
INDEX = IDX / "files.parquet"  # T1 per-file statistics (whole-file has_drums)
BASE_GEN = ROOT / "runs" / "degrade" / "noeos" / "gen_base_capeval200_sample.jsonl"
TRAIN_DATA = (SFT / "l1_v0_rest.jsonl", SFT / "mt_v0_rest.jsonl")
N_TRAIN, N_SMALL, N_VAL = 6_636, 2_949, 200  # 20% / 10% of 26,544 L1 + MT train rows + replay (PLAN S5c)
RATIOS = (0, 5, 10, 15, 20, 25, 30)
MIDICAPS_FILES = 168_385
PAPER_TOKENS = 1.71e9  # MIDI-LLM paper, Table 1: MidiCaps (text) + Lakh (MIDI)
LAKH_ID = re.compile(r"^[0-9a-f]{32}$")
LAKH_IN_LINE = re.compile(r'"lakh_id":\s*"([0-9a-f]{32})"')
REST_ID = capeval.REST


# --------------------------------------------------------------------------- inputs


def read_lakh_ids(path: Path) -> set[str]:
    """lakh_ids of a .parquet (``lakh_id`` column), .jsonl (``lakh_id`` key) or text file (one id per line, '#'
    comments) -- the formats of scripts/04_make_windows.py --exclude-files."""
    if path.suffix == ".parquet":
        got = pd.read_parquet(path, columns=["lakh_id"]).lakh_id.astype(str).tolist()
    elif path.suffix == ".jsonl":
        got = [m.group(1) for line in path.open(encoding="utf-8") if (m := LAKH_IN_LINE.search(line[:400]))]
    else:
        got = [s.split("#", 1)[0].strip() for s in path.read_text(encoding="utf-8").splitlines()]
        got = [s for s in got if s]
    bad = [s for s in got if not LAKH_ID.match(s)]
    if bad or not got:
        sys.exit(f"[replay] {path}: no lakh_ids or not md5s, e.g. {bad[:1]}")
    return set(got)


ID_IN_LINE = re.compile(r'"(?:lakh_id|caption_id)":\s*"([0-9a-f]{32})"')


def ids_for_check(path: Path) -> set[str] | None:
    """lakh_ids of a token / caption jsonl for the overlap check (``lakh_id``, or ``caption_id`` = the MidiCaps file of a
    benchmark caption); None when the file names no file at all."""
    with path.open(encoding="utf-8") as fh:
        got = {m.group(1) for line in fh if (m := ID_IN_LINE.search(line[:400]))}
    return got or None


def read_midicaps(path: Path) -> dict[str, dict]:
    keep = ("location", "caption", *capeval.REPLAY_META_KEYS)
    recs: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            lakh = Path(r["location"]).stem
            if lakh in recs:
                sys.exit(f"[replay] {lakh} appears twice in {path}")
            recs[lakh] = {k: r.get(k) for k in keep}
    return recs


def shuffled(ids, seed: int) -> list[str]:
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    return order


# --------------------------------------------------------------------------- per-file work (workers)


def _convert(task):
    """(lakh, path, budget, relative) -> (lakh, status, target, info): status ok / missing / no_notes /
    no_notes_100s / error:<type>."""
    lakh, path, budget, relative = task
    if not Path(path).exists():
        return lakh, "missing", None, None
    try:
        events = sftfmt.midi_ids(path, pad_rest=True)
    except Exception as ex:  # noqa: BLE001 -- counted and listed in the summary, never silently dropped
        empty = isinstance(ex, ValueError) and "empty" in str(ex)  # anticipation: min() of no notes
        return lakh, "no_notes" if empty else f"error:{type(ex).__name__}", None, None
    if not events:
        return lakh, "no_notes", None, None
    target, info = capeval.replay_target(events, budget, relative)
    if not capeval.parse(target).notes:
        return lakh, "no_notes_100s", None, None
    return lakh, "ok", target, info


class Builder:
    def __init__(self, a, recs, tok, pool):
        self.a, self.recs, self.tok, self.pool = a, recs, tok, pool
        self.relative = a.time_origin == "first"
        self.skipped: list[tuple[str, str, int, str]] = []  # (lakh, pool, rank, reason)

    def take(self, order: list[str], start: int, need: int, split: str, pool_name: str):
        """``need`` rows from ``order[start:]`` in order -> (rows, position after the last file looked at)."""
        rows: list[dict] = []
        pos = start
        while len(rows) < need and pos < len(order):
            n = min(self.a.chunk, len(order) - pos, max(16, int((need - len(rows)) * 1.03) + 8))
            batch = order[pos:pos + n]
            prompts = {x: sftfmt.prompt_ids(self.recs[x]["caption"], self.tok) for x in batch if self.recs[x]["caption"]}
            tasks = [(x, str(Path(self.a.midi_root) / self.recs[x]["location"]), MAX_LEN - len(prompts[x]),
                      self.relative) if x in prompts else (x, "", 0, self.relative) for x in batch]
            results = self.pool.map(_convert, [t for t in tasks if t[1]], chunksize=8)
            results.reverse()
            for x, task in zip(batch, tasks):
                lakh, status, target, info = results.pop() if task[1] else (x, "no_caption", None, None)
                if len(rows) >= need:
                    break
                rank = pos
                pos += 1
                if status != "ok":
                    self.skipped.append((lakh, pool_name, rank, status))
                    continue
                row = capeval.replay_row(self.recs[lakh], prompts[lakh], target, info, split,
                                         {"seed": self.a.seed, "pool": pool_name, "rank": rank})
                sftdata.check_row(row)
                rows.append(row)
        if len(rows) < need:
            sys.exit(f"[replay] only {len(rows)} usable {split} files in the {pool_name} pool (need {need})")
        return rows, pos


# --------------------------------------------------------------------------- independent checks


def mido_notes(path) -> list[tuple[int, int, int, int]]:
    """Notes of a MIDI file read with mido alone (not anticipation): (onset, duration) in 10 ms -- seconds from the
    file's start through its own tempo map, exact fractions, rounded --, pitch, instrument (the channel's GM program at
    the note-on, 128 on channel 10), in merged-track order. The note rules of AMT's midi_to_compound: a note-on with
    velocity > 0 opens a note; a note-off (or velocity 0) closes the earliest open note of that (instrument, pitch,
    channel); an unclosed note lasts 0.25 s; durations are clipped to 9.99 s."""
    mid = mido.MidiFile(str(path))
    msgs = []
    for ti, track in enumerate(mid.tracks):
        tick = 0
        for mi, msg in enumerate(track):
            tick += msg.time
            msgs.append((tick, ti, mi, msg))
    msgs.sort(key=lambda x: x[:3])  # mido merges tracks by absolute tick, ties in track order
    tempo, last_tick, sec = 500_000, 0, Fraction(0)
    program: dict[int, int] = defaultdict(int)
    open_: dict[tuple, list[int]] = defaultdict(list)
    notes: list[list] = []
    for tick, _, _, msg in msgs:
        sec += Fraction((tick - last_tick) * tempo, mid.ticks_per_beat * 1_000_000)  # tempo before this message
        last_tick = tick
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "program_change":
            program[msg.channel] = msg.program
        elif msg.type in ("note_on", "note_off"):
            inst = 128 if msg.channel == 9 else program[msg.channel]
            key = (inst, msg.note, msg.channel)
            if msg.type == "note_on" and msg.velocity > 0:
                open_[key].append(len(notes))
                notes.append([sec, None, msg.note, inst])
            elif open_[key]:
                k = open_[key].pop(0)
                notes[k][1] = sec - notes[k][0]
    return [(round(on * 100), 25 if d is None else min(round(d * 100), 999), p, i) for on, d, p, i in notes]


def check_against_mido(row: dict, midi_root: Path, relative: bool) -> tuple[str | None, int]:
    """(problem or None, notes compared): the row's target, decoded, against ``mido_notes`` of its file -- note by note
    from the start (onset and duration within 10 ms) up to the cut, the cut reason, the time shift, and AMT's REST
    padding (``ops.pad`` from file time 0: a REST exactly 1 s after the previous triplet; no gap over 1 s without one),
    which together fix every token of the target."""
    target = row["input_ids"][row["n_prompt"]:]
    trip = [(target[k] - V, target[k + 1] - V, target[k + 2] - V) for k in range(0, len(target), 3)]
    shift = row["replay"]["shift"]
    if relative and trip[0][0] != 0:
        return f"first triplet at {trip[0][0]} (10 ms), not 0", 0
    prev = 0  # file time of the previous triplet (pad starts from 0)
    for j, (t, d, x) in enumerate(trip):
        ta = t + shift
        if x == REST_ID and (d != capeval.DUR_OFFSET or ta - prev != 100):
            return f"triplet {j}: REST at {ta} not 1 s after the previous triplet ({prev})", 0
        if x != REST_ID and not 0 <= ta - prev <= 100:
            return f"triplet {j}: gap {ta - prev} (10 ms) without REST", 0
        prev = ta
    got = [(t + shift, d - capeval.DUR_OFFSET, (x - capeval.NOTE_OFFSET) % 128, (x - capeval.NOTE_OFFSET) // 128)
           for t, d, x in trip if x != REST_ID]
    ref = mido_notes(midi_root / row["location"])
    if not ref:
        return "mido finds no note", 0
    first_t = min(100, ref[0][0])  # pad: a REST at 1 s when the first onset is later; relativize shifts to it
    if abs(shift - (first_t if relative else 0)) > 1:
        return f"shift {shift} vs first event at {first_t} (10 ms)", 0
    if len(got) > len(ref):
        return f"{len(got)} notes in the row, {len(ref)} in the file", 0
    for k, (g, r) in enumerate(zip(got, ref)):
        if g[2:] != r[2:] or abs(g[0] - r[0]) > 1 or abs(g[1] - r[1]) > 1:
            return f"note {k}: row {g} vs file {r} (onset, dur in 10 ms, pitch, instrument)", k
    cut = row["replay"]["cut"]
    nxt = ref[len(got)] if len(got) < len(ref) else None
    if cut == "end" and nxt is not None:
        return f"cut 'end' but the file has {len(ref) - len(got)} more notes", len(got)
    if cut == "100s" and (nxt is None or nxt[0] - shift < capeval.MAX_TIME - 1):
        return f"cut '100s' but the next note starts at {nxt and (nxt[0] - shift) / 100} s", len(got)
    if cut == "budget" and len(target) != (MAX_LEN - row["n_prompt"]) // 3 * 3:
        return f"cut 'budget' with {len(target)} target ids", len(got)
    if nxt is not None and nxt[0] < got[-1][0] - 1:
        return "the next note of the file is earlier than the row's last", len(got)
    return None, len(got)


def orig_prompt_ids(tok, caption: str) -> list[int]:
    """MIDI-LLM's generate_transformers.py prompt, rebuilt without relabel.sftfmt: system prompt + caption + " "
    ("add space to the end of each prompt to match training"), the tokenizer's default call (adds BOS), then
    AMT_GPT2_BOS_ID = Llama vocab size + anticipation's AUTOREGRESS."""
    system = "You are a world-class composer. Please compose some music according to the following description: "
    return list(tok.encode(system + caption + " ").ids) + [tok.get_vocab_size(with_added_tokens=True) + AUTOREGRESS]


# --------------------------------------------------------------------------- statistics and report


def q(xs, p: float):
    s = sorted(xs)
    return s[min(len(s) - 1, int(p * len(s)))] if s else float("nan")


def pct(x: float) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def num(x, d: int = 1) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:,.{d}f}"


def first_stats(targets) -> dict:
    """Share of sequences whose first triplet is at time 0, whose first triplet is a REST at time 0, and whose first
    note starts at 1 s or later."""
    n = at0 = rest0 = late = 0
    for ids in targets:
        if len(ids) < 3:
            continue
        n += 1
        t, x = ids[0] - V, ids[2] - V
        at0 += t == 0
        rest0 += t == 0 and x == REST_ID
        notes = capeval.parse(ids).notes
        late += bool(notes) and notes[0][0] >= 100
    return {"n": n, "at0": at0 / n if n else float("nan"), "rest0": rest0 / n if n else float("nan"),
            "late": late / n if n else float("nan")}


def content_row(label: str, rows: list[dict], descs: list[dict]) -> str:
    lens = [r["_len"] for r in rows]
    labs = [r["_len"] - r["n_prompt"] for r in rows]
    meta = [r["meta"] for r in rows]
    ts44 = [m.get("time_signature") == "4/4" for m in meta if m.get("time_signature")]
    tempo = [m["tempo"] for m in meta if m.get("tempo")]
    mdrums = [128 in (m.get("instrument_numbers_sorted") or []) for m in meta if m.get("instrument_numbers_sorted")]
    cuts = Counter(r.get("_cut", "–") for r in rows)
    f = (lambda k: capeval.nanmean(d[k] for d in descs))
    return (f"| {label} | {len(rows):,} | {statistics.mean(r['n_prompt'] for r in rows):,.0f} "
            f"| {statistics.mean(labs):,.0f} / {statistics.median(labs):,.0f} "
            f"| {statistics.mean(lens):,.0f} / {statistics.median(lens):,.0f} | {num(f('n_notes'))} "
            f"| {num(f('duration_s'))} | {num(f('span_s'))} "
            f"| {num(statistics.median([d['notes_per_s'] for d in descs if not math.isnan(d['notes_per_s'])]), 2)} "
            f"| {num(f('n_instruments'), 2)} | {pct(f('has_drums'))} | {pct(f('rest_share'))} | {num(f('pitch_range'))} "
            f"| {pct(sum(ts44) / len(ts44) if ts44 else float('nan'))} | {statistics.median(tempo) if tempo else '–'} "
            f"| {pct(sum(mdrums) / len(mdrums) if mdrums else float('nan'))} "
            f"| {' / '.join(pct(cuts[c] / len(rows)) for c in ('budget', '100s', 'end')) if '–' not in cuts else '–'} |")


def cost_table(sft: tuple[int, int, int], train_rows: list[dict], tps: float, batch: int) -> list[str]:
    """S5b section 5 with the real replay lengths: prefix sums of the train rows (the r10 / r20 rows exactly), the
    mean row beyond the file (marked ≈)."""
    n_sft, t_sft, l_sft = sft
    tok = [r["_len"] for r in train_rows]
    lab = [r["_len"] - r["n_prompt"] for r in train_rows]
    micro = sftdata.micro_batch_for(MAX_LEN)
    out = [f"| 回放占总行数 | 回放行数 | 总行数 | 回放 token / epoch | 回放占 token | 回放占标签 token | 每 epoch token "
           f"| 每 epoch 步数（回放约占） | 每 epoch 用时（{tps:,.0f} token/s） |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in RATIOS:
        n_rep = round(r / (100 - r) * n_sft)
        exact = n_rep <= len(tok)
        t_rep = sum(tok[:n_rep]) if exact else n_rep * statistics.mean(tok)
        l_rep = sum(lab[:n_rep]) if exact else n_rep * statistics.mean(lab)
        total = t_sft + t_rep
        steps = sftdata.steps_per_epoch(n_sft + n_rep, micro, batch // micro)
        mark = "" if exact else "≈ "
        out.append(f"| {r}% | {n_rep:,} | {n_sft + n_rep:,} | {mark}{t_rep / 1e6:,.2f}M | {100 * t_rep / total:.1f}% "
                   f"| {100 * l_rep / (l_sft + l_rep):.1f}% | {total / 1e6:,.1f}M | {steps:,}（{n_rep / batch:,.0f}） "
                   f"| {total / tps / 60:,.0f} 分 |")
    return out


def provenance(st: dict) -> list[str]:
    """Section 1: what the sources say about MIDI-LLM's training sequences and what the replay rows do."""
    rel = st["relative"]
    return [
        "## 1. 原版训练序列怎么构造的（查证）和回放行的做法", "",
        "原版没有公开训练代码（README：社区有兴趣再考虑公开数据处理和训练流程）。查了论文 v1 / v2（arXiv 2511.03942，v2 题目改为"
        "「Improving Text-to-MIDI Music Generation via Adapting Large Language Models」）、GitHub slSeanWU/MIDI-LLM（README、"
        "`generate_transformers.py`、`generate_vllm.py`、`midi_llm/utils.py`）、HF 模型卡、Text2midi 论文（arXiv 2412.16526）、"
        "MidiCaps 数据卡，和 anticipation 包自带的 AMT 切序列代码（`anticipation/tokenize.py`）。", "",
        "| 问题 | 原版（出处） | 回放行 |", "|---|---|---|",
        "| 取文件哪一段 | **没写**。论文表 1：MidiCaps 文本 + Lakh MIDI 共 1.71B token，每条「文本 ≤ 256、MIDI 2048（≈ 30 秒）」；"
        f"§3.2.2「1.7B pre-augmentation」。本次 {st['n_files']:,} 个文件整首转成 token（含 REST）平均 {st['file_tok_mean']:,.0f} 个，"
        f"× MidiCaps {MIDICAPS_FILES:,} 个文件 ≈ {st['file_tok_total'] / 1e9:.2f}B，和 1.71B 同一量级（原版还留出了一部分文件，"
        f"AMT 的切法也会丢掉跨 100 秒以上的段）；每个文件只取开头最多 {MIDICAPS_FILES * 2048 / 1e9:.2f}B。整首平均每 2,048 个 token "
        f"≈ {st['s_per_2048']:.0f} 秒，正是论文的「≈ 30 秒」；文件开头的回放行平均覆盖 {st['row_span']:.0f} 秒（开头比中段稀）。"
        f"原版生成以 0 秒的 REST 开头 {pct(st['base']['rest0'])}，文件开头平移后是 {pct(st['rows_first']['rest0'])}"
        "（开头常有 1 秒以上的空白）。→ 原版**大概率用了整首、切成多段**"
        f"（每个文件约 {st['file_tok_mean'] / 2048:.1f} 段），见到的多数是中段（推断）。 | **按卡上默认取开头**：开头是原版训练分布的"
        "一部分；描述模式的生成都从头写，S5b 退化检查和以后 RL 用的也是开头。代价是开头比原版见惯的稀、空白多。"
        "**用户定（2026-11-20）：保持只取开头**，不改成每个文件随机取一段。 |",
        "| 时间从几点起 | **没写**。AMT 切序列时把每条序列平移到从 0 起（`ops.translate(seq, -ops.min_time(seq))`，注释 "
        "\"relativize time to the context\"；AMT 自己预训练时文件头跟在 SEPARATOR 后不平移，而 MIDI-LLM 一条序列只配一个文件的描述）。"
        f"原版自己的生成（S5b 原版不许结束符 200 条）：第一个三元组在 0 秒 {pct(st['base']['at0'])}，"
        f"其中以 0 秒的 REST 开头 {pct(st['base']['rest0'])}——从文件开头补 REST 时第一个 REST 只会在 1 秒，0 秒的 REST 只能来自平移；"
        f"按文件时间截开头（S5b 参照行 200 条）只有 {pct(st['ref_first']['at0'])} 从 0 秒开始 → 原版训练序列都从 0 起。 | "
        + ("**改**：平移到第一个三元组在 0 秒（`capeval.relativize`，即 AMT 的做法；平移量 = min(第一个音, 1 秒)，"
           f"本次 {pct(st['shifted'])} 的行有平移）。`--time-origin file` 还原成 S5b 参照行（`reference_ids`，文件时间）。 |"
           if rel else "按文件时间（`--time-origin file`，同 S5b 参照行）。 |"),
        "| 末尾有没有结束符 | **没写**；生成代码没有结束的概念：vLLM 版只许 MIDI token（`ALLOWED_TOKEN_IDS`），HF 版不设停止条件，"
        "默认都写满 2,046 个新 token；S1 基线许结束符，原版 2,580 条生成（L1 / MT 的小节描述）0 条出结束符。 | 不带（同默认）。 |",
        "| 有没有 REST | **没写**；AMT 训练流程每 1 秒空白补一个 REST（`ops.pad`）；S1：原版生成里超过 1 秒的空白 97–99% 有 REST。 | "
        "`ops.pad` 补 REST（同默认）。 |",
        "| 提示 | 生成代码：SYSTEM + 描述 + \" \"（注释：to match training）+ 183282（`AMT_GPT2_BOS_ID` = AUTOREGRESS）；"
        "训练时 loss 算不算文本没写。 | `sftfmt.prompt_ids`，提示 -100（同 SFT）。 |",
        "| 长度 | 表 1：文本 ≤ 256 + MIDI 2,048（另算）；生成默认 2,046 个新 token，即「提示 + 682 个三元组」，超过 2,048。 | "
        f"总长 ≤ 2,048（同默认）：MIDI 部分平均 {st['lab_mean']:,.0f} 个，比原版少约 {2046 - st['lab_mean']:,.0f} 个；"
        "S5b 退化检查和生成也都按总长 2,048。 |",
        "| 用没用 MidiCaps test_set | 论文 §4.3.1：它的 MidiCaps 留出集和 Text2midi 的不同，评测取两者交集 896 条；Text2midi 用"
        "「provided training set (90%)」训练、在 MidiCaps test set 上评（Text2midi 论文；MidiCaps 数据卡：`test_set` 是 90/10 "
        "划分）→ test_set 里其余 15,942 个文件不在原版的留出集里，即**原版训练过**。 | "
        + ("**改**：回放 val 从 MidiCaps train 抽（卡上的规则），和回放 train 同一个打乱顺序、不重叠。原版没训过的文件只知道这 896 个"
           "（S5b 用了其中 200 个）。 |" if st["val_from"] == "train" else "val 从 test_set 抽（`--val-from test`）。 |"),
        "| 数据增强 | 论文：MidiCaps 部分 1.7B → 5.1B token，多出的三分之二是 AMT 补全（infilling）样本，配 Qwen2.5-Omni 写的描述。 | "
        "不做：只要「描述 → MIDI」。 |", "",
    ]


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S5c replay rows: MidiCaps caption -> the file's opening MIDI tokens")
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--n-small", type=int, default=N_SMALL, help="train rows of replay_r10 (a prefix of replay_r20)")
    ap.add_argument("--n-val", type=int, default=N_VAL)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-from", choices=("train", "test"), default="train")
    ap.add_argument("--time-origin", choices=("first", "file"), default="first",
                    help="first: shift so the first triplet is at 0 (AMT); file: file time (S5b reference rows)")
    ap.add_argument("--limit", type=int, default=0, help="dev run: N train rows (r10 / val scaled), names *_limit<N>")
    ap.add_argument("--out-dir", default=str(SFT))
    ap.add_argument("--midicaps", default=str(MIDICAPS))
    ap.add_argument("--midi-root", default=str(MIDI_ROOT))
    ap.add_argument("--exclude", nargs="*", default=[str(p) for p in (*V0_FILES, *TEST_FILES)],
                    help="files of lakh_ids never used (default: the v0 sample and the S5a test files)")
    ap.add_argument("--eval-ids", default=str(EVAL_IDS), help="MIDI-LLM's 896 evaluation ids (never used)")
    ap.add_argument("--check-sft-dir", default=str(SFT), help="other token files here must not share a lakh_id")
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=1000, help="files converted per batch")
    ap.add_argument("--check-mido", type=int, default=20)
    ap.add_argument("--cap", default=str(CAP), help="S5b caption rows: the reference rows of the comparison")
    ap.add_argument("--base-gen", default=str(BASE_GEN), help="S5b original-model generations (first triplets)")
    ap.add_argument("--index", default=str(INDEX), help="per-file table with has_drums (whole files) for the comparison")
    ap.add_argument("--train-data", nargs="*", default=[str(p) for p in TRAIN_DATA])
    ap.add_argument("--tokens-per-s", type=float, default=5000.0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--tag", default="", help="full-data build: write only replay_<tag>_r10.jsonl (--n-train train rows "
                                              "+ val) and summary_replay_<tag>.md")
    ap.add_argument("--same-as", default=None, help="with --tag: a replay file (v0: data/sft/replay_r10.jsonl) that must "
                                                    "equal the first --n-small train rows + the val rows, byte for byte")
    ap.add_argument("--train-may-share", nargs="*", default=[], metavar="NAME",
                    help="token files in --check-sft-dir whose files the replay train rows may share (val rows: none)")
    a = ap.parse_args(argv)
    if a.tag and not re.fullmatch(r"[A-Za-z0-9]+", a.tag):
        sys.exit(f"[replay] --tag must be letters and digits, not {a.tag!r}")
    if (a.same_as or a.train_may_share) and not a.tag:
        sys.exit("[replay] --same-as / --train-may-share go with --tag (the v0 files keep the v0 rules)")
    if a.limit:
        a.n_train, a.n_small = a.limit, max(1, round(a.limit * N_SMALL / N_TRAIN))
        a.n_val, a.check_mido = max(2, min(a.n_val, a.limit // 10)), min(a.check_mido, a.limit)
    if not 0 < a.n_small <= a.n_train or a.n_val < 1:
        sys.exit("[replay] need 0 < --n-small <= --n-train and --n-val >= 1")
    t_start = time.time()
    sfx = f"_limit{a.limit}" if a.limit else ""
    out_dir = Path(a.out_dir)
    if a.tag:  # one file; "r20" = the big file of this run (the name says what it is: 10% of the full-data rows)
        names = {"r20": f"replay_{a.tag}_r10{sfx}.jsonl", "summary": f"summary_replay_{a.tag}{sfx}.md"}
    else:
        names = {"r20": f"replay_r20{sfx}.jsonl", "r10": f"replay_r10{sfx}.jsonl", "summary": f"summary_replay{sfx}.md"}

    recs = read_midicaps(Path(a.midicaps))
    excl = {Path(p).name: read_lakh_ids(Path(p)) for p in a.exclude}
    eval_ids = read_lakh_ids(Path(a.eval_ids))
    banned = set().union(*excl.values(), eval_ids)
    train_pool = [x for x, r in recs.items() if not r.get("test_set") and x not in banned]
    test_pool = [x for x, r in recs.items() if r.get("test_set") and x not in banned]
    order = shuffled(train_pool, a.seed)
    tok = sftfmt.load_tokenizer(a.tokenizer)
    print(f"[replay] MidiCaps {len(recs):,} files (test_set {sum(bool(r.get('test_set')) for r in recs.values()):,}); "
          f"excluded {len(banned):,} ({', '.join(f'{k} {len(v):,}' for k, v in excl.items())}, eval ids {len(eval_ids)})")
    print(f"[replay] pools: train {len(train_pool):,}, test {len(test_pool):,}; seed {a.seed}; val from {a.val_from}; "
          f"time origin {a.time_origin}")

    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers) as pool:
        b = Builder(a, recs, tok, pool)
        if a.val_from == "train":
            val, pos = b.take(order, 0, a.n_val, "val", "train")
            train, end = b.take(order, pos, a.n_train, "train", "train")
        else:
            val, _ = b.take(shuffled(test_pool, a.seed), 0, a.n_val, "val", "test")
            train, end = b.take(order, 0, a.n_train, "train", "train")
        print(f"[replay] {len(train):,} train + {len(val)} val rows from the first {end:,} files of the train order; "
              f"skipped {len(b.skipped)} ({dict(Counter(s[3] for s in b.skipped))}) [{time.time() - t_start:.0f} s]")
        # reference rows of S5b (file time, the caption files' own budgets) for the comparison
        ref_targets, ref_rows = [], []
        if Path(a.cap).exists():
            caprows = [json.loads(x) for x in Path(a.cap).open(encoding="utf-8")]
            tasks = [(r["lakh_id"], str(Path(a.midi_root) / r["location"]), MAX_LEN - r["n_prompt"], False)
                     for r in caprows]
            for r, (_, status, target, info) in zip(caprows, pool.map(_convert, tasks, chunksize=8)):
                if status == "ok":
                    ref_targets.append(target)
                    ref_rows.append({**r, "_len": r["n_prompt"] + len(target), "_cut": info["cut"]})
        else:
            print(f"[replay] {a.cap} not found: no S5b reference rows in the comparison")

    # ---------------------------------------------------------------- checks
    fails: list[str] = []
    rows = train + val
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        fails.append("duplicate ids")
    tr_ids, va_ids = {r["lakh_id"] for r in train}, {r["lakh_id"] for r in val}
    overlaps = {"train ∩ val": len(tr_ids & va_ids), "MIDI-LLM 896 eval ids": len((tr_ids | va_ids) & eval_ids)}
    for k, v in excl.items():
        overlaps[k] = len((tr_ids | va_ids) & v)
    sft_dir = Path(a.check_sft_dir)
    others = sorted(p for p in sft_dir.glob("*.jsonl") if not p.name.startswith("replay_")) if sft_dir.exists() else []
    shared_train: dict[str, int] = {}  # --train-may-share: files shared with the replay train rows (allowed)
    unchecked: list[str] = []  # jsonl files that name no MidiCaps file
    for p in others:
        key = f"data/sft/{p.name}" if sft_dir.resolve() == SFT.resolve() else p.name
        got = ids_for_check(p)
        if got is None:
            unchecked.append(key)
        elif p.name in a.train_may_share:
            overlaps[f"{key} ∩ val"] = len(va_ids & got)
            shared_train[key] = len(tr_ids & got)
        else:
            overlaps[key] = len((tr_ids | va_ids) & got)
    missing = sorted(set(a.train_may_share) - {p.name for p in others})
    if missing:
        fails.append(f"--train-may-share files not in {sft_dir}: {missing}")
    fails += [f"overlap {k}: {n}" for k, n in overlaps.items() if n]
    want_val_test = a.val_from == "test"
    split_ok = (all(not recs[r["lakh_id"]].get("test_set") for r in train)
                and all(bool(recs[r["lakh_id"]].get("test_set")) == want_val_test for r in val))
    if not split_ok:
        fails.append("MidiCaps split of the rows is not as intended")
    train_lines = [json.dumps(r, separators=(",", ":")) + "\n" for r in train]  # = sftdata.write_jsonl's format
    val_lines = [json.dumps(r, separators=(",", ":")) + "\n" for r in val]
    if a.same_as and Path(a.same_as).read_bytes() != "".join(train_lines[:a.n_small] + val_lines).encode("utf-8"):
        fails.append(f"the first {a.n_small:,} train rows + the val rows are not byte-identical to {a.same_as}")
    if any(sftdata.EOS in r["input_ids"] for r in rows):
        fails.append("EOS in a row")
    rng = random.Random(a.seed)
    k_val = min(len(val), max(1, a.check_mido // 5)) if a.check_mido else 0
    picked = (rng.sample(train, min(len(train), a.check_mido - k_val)) + rng.sample(val, k_val)) if a.check_mido else []
    n_notes_checked = prompt_ok = ref_ok = 0
    for r in picked:
        bad, n_cmp = check_against_mido(r, Path(a.midi_root), a.time_origin == "first")
        n_notes_checked += n_cmp
        if bad:
            fails.append(f"mido {r['id']}: {bad}")
        prompt_ok += orig_prompt_ids(tok, r["text"]) == r["input_ids"][:r["n_prompt"]]
        ref = capeval.reference_ids(Path(a.midi_root) / r["location"], MAX_LEN - r["n_prompt"])
        tgt, sh = r["input_ids"][r["n_prompt"]:], r["replay"]["shift"]
        m = min(len(ref), len(tgt))
        ref_ok += m > 0 and all((x - (sh if k % 3 == 0 else 0)) == y for k, (x, y) in enumerate(zip(ref[:m], tgt[:m])))
    if prompt_ok != len(picked):
        fails.append(f"original-style prompt differs on {len(picked) - prompt_ok} of {len(picked)} rows")
    if ref_ok != len(picked):
        fails.append(f"target vs capeval.reference_ids (shifted) differs on {len(picked) - ref_ok} of {len(picked)} rows")
    for r in rows:
        if r["input_ids"][r["n_prompt"] - 1] != MIDI_BOS or len(r["input_ids"]) > MAX_LEN:
            fails.append(f"{r['id']}: prompt end or length")
    if fails:
        print(f"[replay] {len(fails)} FAILED checks, nothing written:")
        for f in fails[:15]:
            print("   ", f)
        return 1

    # ---------------------------------------------------------------- write + statistics
    out_dir.mkdir(parents=True, exist_ok=True)
    md5 = {}
    for key, part in (("r20", train_lines), ("r10", train_lines[:a.n_small])):
        if key not in names:  # --tag: one file
            continue
        p = out_dir / names[key]
        tmp = p.with_name(p.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            fh.writelines(part + val_lines)
        tmp.replace(p)
        md5[key] = hashlib.md5(p.read_bytes()).hexdigest()
    if "r10" in names:
        disk = {k: (out_dir / names[k]).read_bytes().splitlines(keepends=True) for k in ("r20", "r10")}
        if disk["r10"] != disk["r20"][:a.n_small] + disk["r20"][a.n_train:] or len(disk["r20"]) != a.n_train + len(val):
            print("[replay] FAILED: replay_r10 on disk is not the first train rows of replay_r20 + the same val rows")
            return 1
        del disk
    else:
        with (out_dir / names["r20"]).open("rb") as fh:
            n_lines = sum(1 for _ in fh)
        if n_lines != a.n_train + len(val):
            print(f"[replay] FAILED: {names['r20']} has {n_lines:,} lines, not {a.n_train + len(val):,}")
            return 1
    for r in rows:
        r["_len"], r["_cut"] = len(r["input_ids"]), r["replay"]["cut"]
    targets = {r["id"]: r["input_ids"][r["n_prompt"]:] for r in rows}
    descs = {r["id"]: capeval.describe(targets[r["id"]], r["meta"]) for r in rows}
    ref_descs = [capeval.describe(t, r["meta"]) for t, r in zip(ref_targets, ref_rows)]
    base_first = None
    if Path(a.base_gen).exists():
        base_first = first_stats(json.loads(x)["gen_ids"] for x in Path(a.base_gen).open(encoding="utf-8"))
    file_tok = [r["replay"]["file_tokens"] for r in rows]
    timed = [(r["replay"]["file_tokens"], r["meta"]["duration"]) for r in rows if (r["meta"].get("duration") or 0) > 0]
    st = {"relative": a.time_origin == "first", "val_from": a.val_from, "n_files": len(rows),
          "file_tok_mean": statistics.mean(file_tok), "file_tok_total": statistics.mean(file_tok) * MIDICAPS_FILES,
          "s_per_2048": 2048 * sum(d for _, d in timed) / sum(t for t, _ in timed) if timed else float("nan"),
          "row_span": capeval.nanmean(descs[r["id"]]["span_s"] for r in rows),
          "base": base_first or {"at0": float("nan"), "rest0": float("nan")},
          "ref_first": first_stats(ref_targets) if ref_targets else {"at0": float("nan")},
          "rows_first": first_stats(targets[r["id"]] for r in rows),
          "shifted": sum(r["replay"]["shift"] > 0 for r in rows) / len(rows),
          "lab_mean": statistics.mean(len(t) for t in targets.values())}
    sft_sizes = []
    for p in map(Path, a.train_data):
        if p.exists():
            tr = sftdata.load_rows(p, split="train")
            sft_sizes.append((p.name, len(tr), sum(len(r["input_ids"]) for r in tr),
                              sum(len(r["input_ids"]) - r["n_prompt"] for r in tr)))
    sft = tuple(sum(s[i] for s in sft_sizes) for i in (1, 2, 3)) if sft_sizes else None

    lab = "train" if a.tag else "r20 train"  # label of the big file's train rows
    if a.tag:
        L = [f"# 全量版回放数据（`{a.tag}`）：MidiCaps 原始「描述 → MIDI」", "",
             f"`scripts/25_build_replay.py --tag {a.tag}{' --limit ' + str(a.limit) if a.limit else ''}`（种子 {a.seed}，"
             f"val 从 {a.val_from} 抽，时间起点 {a.time_origin}）。给全量版合训用：`{names['r20']}`，{len(train):,} 行 train"
             f"（占全量合训总行数 10%）+ {len(val)} 行 val。池子、种子、顺序都和 v0 的 `replay_r10.jsonl` 相同，只是往后多取"
             + (f"；前 {a.n_small:,} 行 train 加上 val 和 `{a.same_as}` 逐字节相同（已核对）。" if a.same_as else "。"), ""]
    else:
        L = [f"# S5c 回放数据：MidiCaps 原始「描述 → MIDI」", "",
             f"`scripts/25_build_replay.py{' --limit ' + str(a.limit) if a.limit else ''}`（种子 {a.seed}，val 从 {a.val_from} 抽，"
             f"时间起点 {a.time_origin}）。给 S5d 合训用：`{names['r20']}`（回放占合训总行数 20%）和 `{names['r10']}`（10%），"
             "两个 run 只差掺多少。", ""]
    L += provenance(st)
    sk = Counter(s[3] for s in b.skipped)
    L += ["## 2. 抽样", "",
          f"- MidiCaps `train.json` {len(recs):,} 个文件。排除：" + "、".join(f"`{k}` {len(v):,} 个" for k, v in excl.items())
          + f"、MIDI-LLM 评测 ID {len(eval_ids)} 个（合计 {len(banned):,} 个）。",
          f"- 池子：MidiCaps train（`test_set` False）去掉排除的 → {len(train_pool):,} 个；排序后用 `random.Random({a.seed})` 打乱，按顺序取。"
          + (f"前 {a.n_val} 个能用的做 val，接下来 {a.n_train:,} 个做 train。" if a.val_from == "train" else
             f"val 从 test_set 去掉 896 个评测 ID 的 {len(test_pool):,} 个里同种子打乱取前 {a.n_val} 个；train 从 train 顺序开头取。"),
          "- 不按 v0 规则、不按乐器筛。" + (
              f"跳过 {len(b.skipped)} 个（" + "、".join(f"{k} {v}" for k, v in sk.items()) + "）："
              + ", ".join(f"`{s[0]}`（{s[1]} 第 {s[2]} 个，{s[3]}）" for s in b.skipped[:12])
              + ("……" if len(b.skipped) > 12 else "") + "。" if b.skipped else
              f"没有要跳过的：打乱顺序的前 {end:,} 个文件都能转换、开头都有音。"),
          (f"- `{names['r10']}` 的 train = `{names['r20']}` 的前 {a.n_small:,} 行（文件里也是前 {a.n_small:,} 行，逐字节相同），"
           "val 两个文件相同；" if "r10" in names else
           "- 回放 train 行可以和 " + ("、".join(f"`{k}`" for k in shared_train) or "（无）")
           + " 的 train 行用同一个文件（全量的单轨 / 多轨几乎用上了 MidiCaps train 里全部合格文件，一个都不共用就凑不够 10%）；"
           "回放 val 行和它们一个文件也不共用。")
          + "每行带 `pick`（种子、池子、在打乱顺序里的位置）。", ""]
    lens = [r["_len"] for r in train]
    labs = [r["_len"] - r["n_prompt"] for r in train]
    plen = [r["n_prompt"] for r in rows]
    L += ["## 3. 行数和长度", "",
          "| 文件 | train | val | md5 |", "|---|---:|---:|---|",
          f"| `{names['r20']}` | {len(train):,} | {len(val)} | `{md5['r20']}` |",
          *([f"| `{names['r10']}` | {a.n_small:,} | {len(val)} | `{md5['r10']}` |"] if "r10" in names else []), "",
          f"- 提示（含 BOS 和 183282）：{min(plen)}–{max(plen)} 个 id，中位 {statistics.median(plen):g}。",
          f"- {lab} 总长：最短 {min(lens):,}、10% {q(lens, .1):,}、中位 {q(lens, .5):,}、90% {q(lens, .9):,}、最长 {max(lens):,}；"
          f"平均 {statistics.mean(lens):,.0f}。标签（MIDI token）平均 {statistics.mean(labs):,.0f}、中位 {q(labs, .5):,}。",
          f"- 截断原因（{lab}）：到 2,048 {pct(sum(r['_cut'] == 'budget' for r in train) / len(train))}、"
          f"到 100 秒 {pct(sum(r['_cut'] == '100s' for r in train) / len(train))}、整首放得下 "
          f"{pct(sum(r['_cut'] == 'end' for r in train) / len(train))}。",
          f"- 整首（含 REST）token 数：平均 {statistics.mean(file_tok):,.0f}、中位 {statistics.median(file_tok):,.0f}（见第 1 节）。", ""]
    if sft:
        L += ["## 4. 合训时掺回放的代价（按实际长度重算 S5b 报告第 5 节）", "",
              "L1 / MT 取自 " + "、".join(f"`{s[0]}` train（{s[1]:,} 行，{s[2] / 1e6:.2f}M token，标签 {s[3] / 1e6:.2f}M）"
                                        for s in sft_sizes)
              + f"。回放按 `{names['r20']}` train 的前 n 行算（10% / 20% 就是 r10 / r20 的 train 行；行数超过文件的按平均行长估，标 ≈）："
              f"平均每行 {statistics.mean(lens):,.0f} token、标签 {statistics.mean(labs):,.0f}（S5b 估的是 2,000 / 1,902）。"
              f"有效 batch {a.batch}（合训最长 2,048 → micro {sftdata.micro_batch_for(MAX_LEN)}），步数按 `sftdata.steps_per_epoch`；"
              f"用时按 {a.tokens_per_s:,.0f} token/s（S3/S4 实测 4,500–5,300）。", "",
              *cost_table(sft, train, a.tokens_per_s, a.batch), ""]
    L += ["## 5. 内容：和 S5b 的 200 条参照行比", "",
          "`capeval.describe` 算每行的目标（同 S5b 报告的定义）；S5b 参照行 = 896 个评测 ID 里 200 条的文件开头（MidiCaps test_set，"
          "文件时间，不平移）。元数据（拍号、速度、乐器表里有没有鼓）取自 MidiCaps，是估计值。时长和覆盖时间按行内时间算。", "",
          "| 行 | 行数 | 提示 token | 标签 token 平均 / 中位 | 总长 平均 / 中位 | 音数 | 时长 s | 覆盖 s | 每秒音数（中位） | 乐器数 "
          "| 有鼓 | REST 占比 | 音高范围 | 元数据 4/4 | 元数据速度（中位） | 元数据有鼓 | 截断：2,048 / 100 s / 整首 |",
          "|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
          content_row(lab, train, [descs[r["id"]] for r in train]),
          content_row(f"前 {a.n_small:,} 行 train（= v0 的 r10）" if a.tag else "r10 train", train[:a.n_small],
                      [descs[r["id"]] for r in train[:a.n_small]]),
          content_row("val", val, [descs[r["id"]] for r in val])]
    if ref_rows:
        L.append(content_row("S5b 参照行", ref_rows, ref_descs))
    if Path(a.index).exists():
        whole = pd.read_parquet(a.index, columns=["lakh_id", "has_drums"]).set_index("lakh_id").has_drums
        share = (lambda xs: float(whole.reindex(sorted(xs)).astype(float).mean()) if xs else float("nan"))
        s_pool, s_rows = share(train_pool), share({r["lakh_id"] for r in rows})
        s_ref = share({r["lakh_id"] for r in ref_rows})
        L += ["", f"整首有没有鼓（`{Path(a.index).name}` 的 `has_drums`，不只看开头）：MidiCaps train 池 {pct(s_pool)}，"
              f"回放行的文件 {pct(s_rows)}，S5b 的 {len(ref_rows)} 个文件 {pct(s_ref)}"
              + ("——回放行和整个池子一致，S5b 的评测文件鼓偏多，所以上表回放行的「有鼓」比 S5b 参照行低。"
                 if abs(s_rows - s_pool) < 0.03 and s_ref - s_pool > 0.03 else "。")]
    rf = st["rows_first"]
    L += ["", "开头（第 1 节「时间从几点起」「取文件哪一段」的依据）：", "",
          "| 序列 | 条数 | 第一个三元组在 0 秒 | 以 0 秒的 REST 开头 | 第一个音在 1 秒以后 |", "|---|---:|---:|---:|---:|"]
    if base_first:
        L.append(f"| 原版生成（S5b，不许结束符） | {base_first['n']} | {pct(base_first['at0'])} | {pct(base_first['rest0'])} "
                 f"| {pct(base_first['late'])} |")
    if ref_targets:
        ref_f = st["ref_first"]
        L.append(f"| S5b 参照行（文件时间） | {ref_f['n']} | {pct(ref_f['at0'])} | {pct(ref_f['rest0'])} | {pct(ref_f['late'])} |")
    L += [f"| 回放行（{'平移后' if st['relative'] else '文件时间'}，train + val） | {rf['n']:,} | {pct(rf['at0'])} | {pct(rf['rest0'])} "
          f"| {pct(rf['late'])} |", ""]
    L += ["## 6. 核对", "",
          f"- 每行过 `sftdata.check_row`（REPLAY：BOS … 183282 + 整数个事件三元组、时间不倒退、没有结束符、总长 ≤ 2,048），id 不重复。",
          "- 重叠（lakh_id，全部应为 0）：" + "；".join(f"{k} {n}" for k, n in overlaps.items()) + "。",
          f"- MidiCaps 划分：train 行全是 `test_set` False；val 行全是 {'True' if want_val_test else 'False'}。",
          (f"- `{names['r10']}` = `{names['r20']}` 的前 {a.n_small:,} 行 + 同样的 {len(val)} 行 val。" if "r10" in names else
           (f"- 前 {a.n_small:,} 行 train + {len(val)} 行 val 和 `{a.same_as}` 逐字节相同。" if a.same_as else
            "- 没给 `--same-as`，没和 v0 的回放文件逐字节比。")),
          *([f"- 回放 train 行和这些文件共用的文件数（允许，只在 train 里）："
             + "；".join(f"{k} {n:,}" for k, n in shared_train.items()) + "。"] if shared_train else []),
          *([f"- 没查重叠（文件里没有 MidiCaps 文件 id）：" + "、".join(unchecked) + "。"] if unchecked else []),
          f"- 抽 {len(picked)} 行（train {len(picked) - k_val}、val {k_val}，种子 {a.seed}）：目标解回音符，和只用 mido 读的源文件（自己的速度表、"
          f"精确分数换算秒）从头逐音比，起点和时值都在 10 ms 内，共 {n_notes_checked:,} 个音全对；截断处和截断原因相符；REST 正好在前一个"
          "三元组后 1 秒、没有 REST 的间隔都 ≤ 1 秒（= AMT 的补法）；平移量 = min(第一个音, 1 秒)。",
          f"- 同 {len(picked)} 行：照原版 `generate_transformers.py` 另拼提示（不经 `sftfmt`），{prompt_ok}/{len(picked)} 逐 token 一致；"
          f"目标和 `capeval.reference_ids`（S5b 参照行的做法）在公共部分只差平移量，{ref_ok}/{len(picked)} 一致。", ""]
    if a.tag:
        L += ["## 7. 用法", "",
              f"- 读：`sftdata.load_rows(\"data/sft/{names['r20']}\", split=\"train\")`（val 用 `split=\"val\"`）；level `REPLAY`，"
              "标签同 SFT（提示 -100），**没有结束符**。",
              f"- 全量版合训：`l1_{a.tag}_rest.jsonl`、`mt_{a.tag}_rest.jsonl` 加这个文件；回放 val 和 v0 的 `replay_r10.jsonl` 相同，"
              "val loss 可以直接和 sft_v0 比。", ""]
    else:
        L += ["## 7. 用法（S5d）", "",
              "- 读：`sftdata.load_rows(\"data/sft/replay_r20.jsonl\", split=\"train\")`（val 用 `split=\"val\"`）；level `REPLAY`，"
              "标签同 SFT（提示 -100），**没有结束符**。`train/sft_lora.py` 现在一个文件只收一种 level，合训要 S5d 改。",
              "- 两个 run：10% 用 `replay_r10.jsonl`，20% 用 `replay_r20.jsonl`；回放 val 两个 run 相同，只算 loss（第 0 步就是原版的值）。",
              "- 回放行都接近 2,048，合训的 micro batch 按 2,048 定（4），按长度分批时回放行基本自成一批。", ""]
    (out_dir / names["summary"]).write_text("\n".join(L), encoding="utf-8")

    print(f"[replay] {lab} length q50 {q(lens, .5):,} mean {statistics.mean(lens):,.0f} (label mean "
          f"{statistics.mean(labs):,.0f}); cut budget/100s/end {sum(r['_cut'] == 'budget' for r in train)}/"
          f"{sum(r['_cut'] == '100s' for r in train)}/{sum(r['_cut'] == 'end' for r in train)}")
    print(f"[replay] whole-file tokens mean {statistics.mean(file_tok):,.0f} x {MIDICAPS_FILES:,} = "
          f"{st['file_tok_total'] / 1e9:.2f}B (paper: 1.71B); 2,048 tokens of a whole file = {st['s_per_2048']:.1f} s "
          f"(paper: ~30 s); rows shifted {pct(st['shifted'])}; rows starting with REST at 0 {pct(rf['rest0'])}")
    print(f"[replay] checks: overlaps all 0 ({len(overlaps)} sets); mido {len(picked)} rows / {n_notes_checked:,} notes ok; "
          f"original prompt {prompt_ok}/{len(picked)}; reference_ids {ref_ok}/{len(picked)}; "
          + ("r10 prefix ok" if "r10" in names else
             f"same as {a.same_as} ok" if a.same_as else "not compared with a v0 file")
          + (f"; train rows share files with {shared_train} (allowed)" if shared_train else "")
          + (f"; not checked (no file ids): {unchecked}" if unchecked else ""))
    for key in md5:
        print(f"[replay] {out_dir / names[key]}  md5 {md5[key]}")
    print(f"[replay] summary -> {out_dir / names['summary']}  [{time.time() - t_start:.0f} s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
