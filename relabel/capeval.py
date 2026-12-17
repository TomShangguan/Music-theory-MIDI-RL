"""Caption -> MIDI with MIDI-LLM: the caption sample and a description of every generation (PLAN.md S5b, the
degradation check of the SFT checkpoints; S5d reuses it). Pure Python + numpy: no torch, no model.

Caption rows (``caption_row``; ``scripts/23_degrade_check.py captions`` writes ``data/sft/cap_eval<n>.jsonl``) put a
MidiCaps caption -- MIDI-LLM's own kind of description -- into the original prompt, with nothing after it::

    input_ids = [BOS] + tok(SYSTEM + caption + " ") + [MIDI_BOS]        n_prompt = len(input_ids)

``level`` "CAP" (``sftdata.PROMPT_ONLY_LEVELS``), ``split`` "eval", ``text`` = the caption, ``location`` = the MidiCaps
path of the MIDI file the caption describes, ``meta`` = MidiCaps fields (``instrument_numbers_sorted``, ``tempo``, ...).
``pick_ids`` draws the sample from MIDI-LLM's 896 evaluation ids (all MidiCaps ``test_set``) with a seeded shuffle;
a larger ``n`` keeps a smaller sample as its first part (PLAN: "不够再加").

Reading a generation (``parse``), like ``sfteval.ids_to_notes`` but in seconds and without a window:
* ids from the first EOS on are ignored (``eos``; ``n_tokens`` = the ids before it);
* the rest is read as (time, duration, note|REST) triplets -- time = onset in 10 ms from the start (anticipation's
  arrival time), duration in 10 ms, note = instrument * 128 + pitch (instrument = GM program, 128 = drums). Ids that
  do not form a triplet are skipped one at a time: each run of them is one ``bad_triplet``; ids outside the event
  block (anticipated controls, SEPARATOR, text ids) are also counted in ``non_event``;
* ``time_backwards``: triplets whose time is earlier than the previous triplet's; ``big_backwards``: those that go
  back by ``BIG_BACKWARD`` (1 s) or more. The original model's steps back are almost all 10 ms ordering slips inside a
  chord (S5b: 70 steps in 41 of 200 generations, median 10 ms, 4 generations with one of 1 s or more); the SFT
  checkpoints' are jumps of seconds after time has run to the 100 s end.

``describe(gen_ids, meta)`` -> one flat dict per generation (keys ``FIELDS``; NaN = not defined for it):
  valid            no bad_triplet and no time_backwards (no EOS needed: the original model never stops)
  valid_1s         no bad_triplet and no big_backwards: steps back of less than 1 s are tolerated
  n_tokens, eos    generated ids before the first EOS; whether there was one
  clean_tokens     ids before the first problem (a bad triplet or a step back of 1 s or more); n_tokens if none
  n_notes, n_rest  note and REST triplets; rest_share = n_rest / (n_notes + n_rest) (NaN without triplets)
  duration_s       end of the last-ending note (onset + duration), from time 0; 0 without notes
  span_s           time covered including REST: max(latest triplet time, duration_s) -- a generation that keeps
                   writing REST after its last note has span_s > duration_s
  notes_per_s      n_notes / duration_s (NaN when duration_s is 0)
  n_instruments    distinct instruments of the notes (GM programs; drums = 128 count as one)
  inst_p/_r/_f1    overlap of the generated instruments with the caption's ``instrument_numbers_sorted`` (MidiCaps:
                   one entry per track, deduplicated here; 128 = drums as in anticipation): precision = share of the
                   generated instruments that are in the list, recall = share of the list that is generated, F1;
                   NaN when the list is empty (MidiCaps found no instrument); precision 0 without notes
  fam_p/_r/_f1     the same on the 16 GM families (program // 8), drums a 17th
  has_drums        a drum note; ref_drums = 128 in the list (NaN when empty); drums_agree = the two are equal
  pitch_lo/_hi, pitch_range   over the non-drum notes (NaN without any)
  open_*           the same on the first ``OPEN_NOTES`` (8) notes in generation order: open_inst_p, open_fam_p
                   (precision), open_drums, open_n_instruments -- the opening, before a model that wants to stop is
                   pushed on (S5b: the SFT checkpoints still pick instruments of the caption there, but no drums)
  stop_tokens, stop_s, stop_bars   generations that ended with EOS: n_tokens, duration_s, and duration_s in 4/4 bars
                   at the caption's tempo (MidiCaps ``tempo``, an estimate); NaN otherwise

``reference_ids`` is the caption's own MIDI file in the same token budget (AMT REST padding, whole triplets): what
real music of that description looks like to these metrics. ``paired_diff`` is the paired bootstrap of a mean
difference over captions (S5b: SFT checkpoint - original).

Replay rows (S5c, ``scripts/25_build_replay.py``; level ``REPLAY``, ``sftdata.NO_EOS_LEVELS``): the caption prompt
followed by the opening of the caption's own MIDI file as a training target -- MIDI-LLM's own kind of example, mixed
into the S5d SFT run so the caption mode is kept::

    input_ids = [BOS] + tok(SYSTEM + caption + " ") + [MIDI_BOS] + cut_reference(relativize(file + REST), budget)

with no EOS (the original never stops); ``relativize`` shifts the file so that its first triplet is at time 0, as
AMT's sequence tokenizer does (the original's own generations all start at time 0, S5c). ``replay_target`` and
``replay_row`` build one row.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from relabel.sftfmt import EOS, LLAMA_VOCAB_SIZE, midi_ids, prompt_ids

__all__ = [
    "CAP_LEVEL",
    "CAP_SPLIT",
    "DRUMS",
    "BIG_BACKWARD",
    "OPEN_NOTES",
    "META_KEYS",
    "FIELDS",
    "Parsed",
    "pick_ids",
    "caption_row",
    "parse",
    "family",
    "set_prf",
    "describe",
    "cut_reference",
    "reference_ids",
    "relativize",
    "REPLAY_LEVEL",
    "REPLAY_META_KEYS",
    "replay_target",
    "replay_row",
    "nanmean",
    "paired_diff",
]

CAP_LEVEL = "CAP"
CAP_SPLIT = "eval"
DRUMS = 128  # anticipation's instrument of channel-10 notes; MidiCaps writes drums as 128 too
META_KEYS = ("genre", "mood", "key", "time_signature", "tempo", "tempo_word", "duration", "duration_word",
             "chord_summary", "instrument_summary", "instrument_numbers_sorted")

# anticipation.vocab (fixed by the MIDI-LLM vocabulary; tests check them against the package)
TIME_OFFSET, DUR_OFFSET, NOTE_OFFSET, REST = 0, 10_000, 11_000, 27_512
MAX_PITCH = 128
TIME_RESOLUTION = 100  # anticipation.config: 10 ms steps
BIG_BACKWARD = TIME_RESOLUTION  # a step back in time of 1 s or more counts against valid_1s
OPEN_NOTES = 8  # the opening: the first notes in generation order

FIELDS = ("valid", "valid_1s", "bad_triplet", "time_backwards", "big_backwards", "non_event", "n_tokens", "clean_tokens",
          "eos", "n_notes", "n_rest", "rest_share",
          "duration_s", "span_s", "notes_per_s", "n_instruments", "inst_p", "inst_r", "inst_f1", "fam_p", "fam_r", "fam_f1",
          "has_drums", "ref_drums", "drums_agree", "pitch_lo", "pitch_hi", "pitch_range", "open_inst_p", "open_fam_p",
          "open_drums", "open_n_instruments", "stop_tokens", "stop_s", "stop_bars")
NAN = float("nan")


# --------------------------------------------------------------------------- the caption sample


def pick_ids(eval_ids: Iterable[str], n: int, seed: int = 0) -> list[str]:
    """``n`` ids from ``eval_ids``: the first ``n`` of the sorted, deduplicated ids shuffled with
    ``random.Random(seed)``, returned sorted. The same seed with a larger ``n`` contains the smaller sample."""
    pool = sorted(set(eval_ids))
    if not 0 < n <= len(pool):
        raise ValueError(f"n must be in 1..{len(pool)}: {n}")
    random.Random(seed).shuffle(pool)
    return sorted(pool[:n])


def caption_row(rec: Mapping, tokenizer, pick: Mapping | None = None) -> dict:
    """The prompt-only token row of one MidiCaps record (``train.json`` line): see the module docstring.
    ``pick``: how the sample was drawn (``{"n", "seed", "of"}``), kept in every row."""
    lakh = Path(rec["location"]).stem
    ids = prompt_ids(rec["caption"], tokenizer)
    return {"id": lakh, "lakh_id": lakh, "split": CAP_SPLIT, "level": CAP_LEVEL, "format": "caption",
            "n_bars": None, "bpm": None, "win_quant": None, "n_notes": None, "programs": None,
            "text": rec["caption"], "location": rec["location"], "meta": {k: rec.get(k) for k in META_KEYS},
            "pick": dict(pick) if pick else None, "input_ids": ids, "n_prompt": len(ids)}


# --------------------------------------------------------------------------- reading a generation


@dataclass
class Parsed:
    notes: list[tuple[int, int, int, int]] = field(default_factory=list)  # (time, dur) in 10 ms, pitch, instrument
    n_rest: int = 0
    n_tokens: int = 0  # ids before the first EOS
    eos: bool = False
    bad_triplet: int = 0  # runs of ids that are not a triplet
    non_event: int = 0  # ids outside the event block (always inside a bad_triplet run)
    time_backwards: int = 0
    big_backwards: int = 0  # steps back of BIG_BACKWARD or more
    clean_tokens: int = 0  # ids before the first bad triplet or big step back (n_tokens if none)
    max_time: int = 0  # latest triplet time (REST included), 10 ms

    @property
    def valid(self) -> bool:
        return not (self.bad_triplet or self.time_backwards)

    @property
    def valid_1s(self) -> bool:
        return not (self.bad_triplet or self.big_backwards)


def _kind(a: int) -> str:
    if TIME_OFFSET <= a < DUR_OFFSET:
        return "t"
    if DUR_OFFSET <= a < NOTE_OFFSET:
        return "d"
    if NOTE_OFFSET <= a < REST:
        return "n"
    return "r" if a == REST else "x"


def parse(gen_ids: Iterable[int]) -> Parsed:
    """Notes of a generated id list (generated part only; see the module docstring for the rules)."""
    ids = [int(x) for x in gen_ids]
    out = Parsed()
    if EOS in ids:
        out.eos = True
        ids = ids[:ids.index(EOS)]
    out.n_tokens = len(ids)
    amt = [x - LLAMA_VOCAB_SIZE for x in ids]
    kinds = [_kind(a) for a in amt]
    i, n, skipping, prev, first = 0, len(amt), False, None, None
    while i < n:
        if i + 2 < n and kinds[i] == "t" and kinds[i + 1] == "d" and kinds[i + 2] in ("n", "r"):
            t = amt[i] - TIME_OFFSET
            if prev is not None and t < prev:
                out.time_backwards += 1
                if prev - t >= BIG_BACKWARD:
                    out.big_backwards += 1
                    first = i if first is None else first
            prev = t
            out.max_time = max(out.max_time, t)
            if kinds[i + 2] == "r":
                out.n_rest += 1
            else:
                inst, pitch = divmod(amt[i + 2] - NOTE_OFFSET, MAX_PITCH)
                out.notes.append((t, amt[i + 1] - DUR_OFFSET, pitch, inst))
            i += 3
            skipping = False
            continue
        if kinds[i] == "x":
            out.non_event += 1
        if not skipping:
            out.bad_triplet += 1
            skipping = True
            first = i if first is None else first
        i += 1
    out.clean_tokens = n if first is None else first
    return out


# --------------------------------------------------------------------------- per-generation metrics


def family(inst: int) -> int:
    """GM family 0..15 (program // 8); drums (128) -> 16."""
    return 16 if inst == DRUMS else int(inst) // 8


def set_prf(pred: set, gold: set) -> tuple[float, float, float]:
    """(precision, recall, F1) of two sets; all NaN when ``gold`` is empty; precision 0 when ``pred`` is empty."""
    if not gold:
        return NAN, NAN, NAN
    tp = len(pred & gold)
    return (tp / len(pred) if pred else 0.0), tp / len(gold), 2 * tp / (len(pred) + len(gold))


def describe(gen_ids: Iterable[int], meta: Mapping) -> dict:
    """One flat row of ``FIELDS`` for a generation and its caption's MidiCaps ``meta`` (module docstring)."""
    p = parse(gen_ids)
    notes = p.notes
    n_trip = len(notes) + p.n_rest
    duration = max((t + d for t, d, _, _ in notes), default=0) / TIME_RESOLUTION
    insts = {inst for _, _, _, inst in notes}
    gold = {int(x) for x in (meta.get("instrument_numbers_sorted") or [])}
    ip, ir, if1 = set_prf(insts, gold)
    fp, fr, ff1 = set_prf({family(x) for x in insts}, {family(x) for x in gold})
    pitches = [pitch for _, _, pitch, inst in notes if inst != DRUMS]
    has_drums = DRUMS in insts
    ref_drums = (DRUMS in gold) if gold else None
    opening = {inst for _, _, _, inst in notes[:OPEN_NOTES]}
    op = set_prf(opening, gold)[0]
    ofp = set_prf({family(x) for x in opening}, {family(x) for x in gold})[0]
    tempo = meta.get("tempo")
    stop_bars = NAN
    if p.eos and tempo:
        stop_bars = duration * float(tempo) / 60 / 4
    return {
        "valid": float(p.valid), "valid_1s": float(p.valid_1s), "bad_triplet": p.bad_triplet,
        "time_backwards": p.time_backwards, "big_backwards": p.big_backwards, "non_event": p.non_event,
        "n_tokens": p.n_tokens, "clean_tokens": p.clean_tokens, "eos": float(p.eos),
        "n_notes": len(notes), "n_rest": p.n_rest, "rest_share": p.n_rest / n_trip if n_trip else NAN,
        "duration_s": duration, "span_s": max(p.max_time / TIME_RESOLUTION, duration),
        "notes_per_s": len(notes) / duration if duration > 0 else NAN,
        "n_instruments": len(insts), "inst_p": ip, "inst_r": ir, "inst_f1": if1, "fam_p": fp, "fam_r": fr,
        "fam_f1": ff1, "has_drums": float(has_drums), "ref_drums": NAN if ref_drums is None else float(ref_drums),
        "drums_agree": NAN if ref_drums is None else float(has_drums == ref_drums),
        "pitch_lo": min(pitches) if pitches else NAN, "pitch_hi": max(pitches) if pitches else NAN,
        "pitch_range": max(pitches) - min(pitches) if pitches else NAN,
        "open_inst_p": op, "open_fam_p": ofp, "open_drums": float(DRUMS in opening),
        "open_n_instruments": len(opening),
        "stop_tokens": p.n_tokens if p.eos else NAN, "stop_s": duration if p.eos else NAN, "stop_bars": stop_bars,
    }


MAX_TIME = 10_000  # anticipation.config.MAX_TIME: time tokens cover 0..100 s


def cut_reference(ids: Sequence[int], n_tokens: int) -> list[int]:
    """MIDI-LLM ids of whole, time-sorted (time, duration, note|REST) triplets cut to ``n_tokens`` rounded down to whole
    triplets, and before the first triplet at 100 s or later: anticipation's time tokens end there (``midi_to_events``
    of a whole file writes later times into the duration block), so no single sequence of the model goes past it."""
    if n_tokens < 0:
        raise ValueError(f"negative token budget: {n_tokens}")
    ids = [int(x) for x in ids[:n_tokens - n_tokens % 3]]
    for k in range(0, len(ids), 3):
        if ids[k] - LLAMA_VOCAB_SIZE - TIME_OFFSET >= MAX_TIME:
            return ids[:k]
    return ids


def reference_ids(midi_path: str | os.PathLike, n_tokens: int) -> list[int]:
    """The caption's own MIDI file as MIDI-LLM ids -- anticipation events with AMT's REST padding (``ops.pad``), from
    the start of the file, in file time -- cut by ``cut_reference`` to the generation budget ``n_tokens``."""
    return cut_reference(midi_ids(midi_path, pad_rest=True), n_tokens)


def relativize(ids: Sequence[int]) -> list[int]:
    """Whole (time, duration, note|REST) triplets as MIDI-LLM ids, shifted in time so that the earliest triplet is at
    time 0: AMT's ``ops.translate(seq, -ops.min_time(seq))`` ("relativize time to the context", anticipation/tokenize.py).
    On a file padded with REST from time 0 (``ops.pad``: a REST at 1 s when the first onset is later than that) the
    shift is min(first onset, 1 s), so a file opening with more than 1 s of silence starts with a REST at time 0."""
    out = [int(x) for x in ids]
    if len(out) % 3:
        raise ValueError(f"{len(out)} ids are not whole triplets")
    if not out:
        return out
    t0 = min(out[0::3]) - LLAMA_VOCAB_SIZE - TIME_OFFSET
    if t0 < 0:
        raise ValueError(f"time token below the time block: {t0}")
    if t0:
        out[0::3] = [t - t0 for t in out[0::3]]
    return out


# --------------------------------------------------------------------------- replay rows (S5c)

REPLAY_LEVEL = "REPLAY"  # sftdata.NO_EOS_LEVELS: caption -> the file's opening MIDI tokens, no EOS
REPLAY_META_KEYS = META_KEYS + ("test_set",)


def replay_target(events: Sequence[int], budget: int, relative: bool = True) -> tuple[list[int], dict]:
    """``(target, info)`` for one replay row (PLAN S5c): ``events`` = the whole file as MIDI-LLM ids with REST padding
    (``sftfmt.midi_ids(path, pad_rest=True)``), shifted to start at time 0 (``relativize``; ``relative=False`` keeps
    file time, i.e. ``reference_ids``) and cut by ``cut_reference`` to ``budget`` ids (2048 minus the prompt).
    ``info``: ``cut`` = "end" (the whole file fits), "budget" or "100s" (what ended the row); ``shift`` = the time
    shift in 10 ms; ``file_tokens`` = len(events) (the whole file, REST padding included)."""
    events = [int(x) for x in events]
    seq = relativize(events) if relative else events
    shift = events[0] - seq[0] if seq else 0
    target = cut_reference(seq, budget)
    if len(target) == len(seq):
        cut = "end"
    elif len(target) == budget - budget % 3:
        cut = "budget"
    else:
        cut = "100s"
    return target, {"cut": cut, "shift": shift, "file_tokens": len(events)}


def replay_row(rec: Mapping, prompt: Sequence[int], target: Sequence[int], info: Mapping, split: str,
               pick: Mapping | None = None) -> dict:
    """One replay row: a MidiCaps record's caption in the original prompt (``prompt`` = ``sftfmt.prompt_ids``), then
    the opening of its own MIDI file (``target``, ``replay_target``), no EOS. Fields as the other data/sft rows
    (``n_bars``, ``bpm``, ``win_quant`` null; ``n_notes`` and ``programs`` -- GM programs, 128 = drums -- of the
    target), plus ``text`` (the caption), ``location``, ``meta`` (MidiCaps fields), ``replay`` (``info`` + ``n_rest``
    and ``last_time``, the time of the last triplet in 10 ms) and ``pick`` (how the file was drawn)."""
    p = parse(target)
    if p.eos or not p.valid or p.n_tokens != len(target):
        raise ValueError(f"{rec['location']}: the target is not clean, time-sorted triplets")
    lakh = Path(rec["location"]).stem
    ids = [int(x) for x in prompt] + [int(x) for x in target]
    return {"id": lakh, "lakh_id": lakh, "split": split, "level": REPLAY_LEVEL, "format": "caption",
            "n_bars": None, "bpm": None, "win_quant": None, "n_notes": len(p.notes),
            "programs": sorted({inst for *_, inst in p.notes}),
            "text": rec["caption"], "location": rec["location"], "meta": {k: rec.get(k) for k in REPLAY_META_KEYS},
            "replay": {**dict(info), "n_rest": p.n_rest, "last_time": p.max_time},
            "pick": dict(pick) if pick else None, "input_ids": ids, "n_prompt": len(prompt)}


# --------------------------------------------------------------------------- aggregation


def nanmean(values: Iterable[float]) -> float:
    """Mean over the defined (non-NaN) values; NaN if there is none."""
    xs = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    return sum(xs) / len(xs) if xs else NAN


def paired_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, seed: int = 0,
                alpha: float = 0.05, median: bool = False) -> tuple[float, float, float, int]:
    """``(mean(a - b), lo, hi, n)`` over the positions where both are defined: the paired difference of two models
    on the same captions (``a[i]``, ``b[i]`` = caption i) with a percentile ``1 - alpha`` bootstrap interval that
    resamples captions with replacement (``n_boot`` draws, ``numpy.random.default_rng(seed)``). ``median``: the
    median of the differences instead of the mean (metrics with rare huge values, like notes per second)."""
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError(f"paired_diff: {x.shape} vs {y.shape}")
    d = (x - y)[np.isfinite(x) & np.isfinite(y)]
    if not len(d):
        return NAN, NAN, NAN, 0
    stat = np.median if median else np.mean
    idx = np.random.default_rng(seed).integers(0, len(d), size=(n_boot, len(d)))
    lo, hi = np.percentile(stat(d[idx], axis=1), [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(d)), float(lo), float(hi), int(len(d))
