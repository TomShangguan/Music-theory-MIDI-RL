"""Decode and score MIDI-LLM outputs against the SFT targets (PLAN.md section 1 "SFT 规范" -> 评测; task S0).

The gold targets (``input_ids[n_prompt:]`` of ``data/sft/*.jsonl``) go through exactly the same decoder as
the generations, so feeding the target back scores 100%.

Decoding -- ``ids_to_notes(ids, bpm, n_bars)``
----------------------------------------------
``ids`` are MIDI-LLM ids of the generated part only (anticipation id + 128,256; no prompt). Everything from
the first EOS on is ignored (counted in ``n_after_eos``). The rest is read as (time, duration, note) triplets --
time and duration in 10 ms, note = instrument * 128 + pitch (instrument = GM program, 128 = drums); REST
triplets are dropped. Tokens that do not form a well-formed triplet are skipped one at a time until the next
triplet starts (best effort; each run of skipped tokens is one ``bad_triplet``). Times are converted to beats
with the prompt's BPM and snapped like ``textfmt.quantize``: onset and offset to the nearest 1/16 note (ties
up), at least one 1/16 long, offsets cut at the window end. Unlike ``quantize`` nothing is dropped or merged:
an onset outside the window stays (it can only count as an extra note) and duplicates stay.

Valid = no entry in ``Decoded.errors``:
  ``bad_triplet``      runs of tokens that are not a (time, duration, note|REST) triplet (missing/extra tokens);
  ``non_event_token``  tokens outside anticipation's event block (text ids, special ids other than EOS,
                       anticipated-control and special AMT ids) -- always also part of a ``bad_triplet`` run;
  ``time_backwards``   triplets whose time is earlier than the previous triplet's;
  ``no_eos``           no EOS (only with ``require_eos=True``, the default);
  ``onset_outside``    notes whose snapped onset is outside the window (``keep_outside=True``, the default;
                       ``keep_outside=False`` drops them silently instead -- for the original model, which never
                       stops: PLAN S1 baseline).

Scoring -- ``match(pred, gold, level)``
---------------------------------------
Notes are paired as multisets on (onset, pitch, instrument), and once more on (onset, pitch, instrument,
duration). Instrument: L1 compares the 16 GM families (the L1 text names only the family), MT the GM
program. Per window: counts for P/R/F1, ``exact`` (identical multisets incl. durations), and error types for
the notes left unpaired, assigned greedily in this order: ``wrong_inst`` (same onset + pitch), wrong pitch
(same onset + instrument; ``pitch_octave`` if a multiple of 12 apart, else ``pitch_other``), ``onset_shift``
(same pitch + instrument, onset off by k 1/16s, 0 < |k| <= ``MAX_SHIFT``; histogram of k = pred - gold),
then ``missing`` (gold) / ``extra`` (pred). ``dur_wrong`` = paired on onset/pitch/instrument but not duration.

Aggregation
-----------
``score`` -> one row per generation; ``summarize`` (micro P/R/F1, macro F1, rates; rows of the same ``id``
are samples of one window), ``bootstrap_ci`` (percentile CI, resampling windows), ``bootstrap_diff`` (paired
difference of two evaluations of the same windows, S2+), ``error_summary``,
``bucket`` (BPM / bars / notes / win_quant / parts labels, ``BUCKET_ORDER``).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable, Iterable, Mapping, NamedTuple, Sequence

import numpy as np
from anticipation.config import MAX_DUR, MAX_TIME, TIME_RESOLUTION
from anticipation.vocab import DUR_OFFSET, MAX_PITCH, NOTE_OFFSET, REST, TIME_OFFSET

from relabel.sftfmt import EOS, LLAMA_VOCAB_SIZE
from relabel.textfmt import STEPS_PER_BAR, STEPS_PER_BEAT

__all__ = [
    "ENote",
    "Decoded",
    "DRUM_PROGRAM",
    "MAX_SHIFT",
    "LEVELS",
    "ids_to_notes",
    "notes_to_ids",
    "inst_key",
    "match",
    "score",
    "summarize",
    "bootstrap_ci",
    "bootstrap_diff",
    "error_summary",
    "bucket",
    "BUCKET_ORDER",
]

DRUM_PROGRAM = 128  # anticipation's instrument code for channel 10
MAX_SHIFT = 4  # onset-shift errors are looked for within one beat
LEVELS = ("L1", "MT")
_SECONDS_PER_MINUTE = 60


class ENote(NamedTuple):
    """A decoded note on the 1/16 grid, window-relative."""

    start: int  # onset in 1/16 steps from bar 1 beat 1
    dur: int  # length in 1/16 steps (>= 1)
    pitch: int  # 0..127
    program: int  # GM program 0..127, DRUM_PROGRAM for drums


@dataclass
class Decoded:
    notes: list[ENote]  # sorted by (start, pitch, program, dur)
    errors: dict[str, int] = field(default_factory=dict)  # structural problems; empty = valid
    eos: bool = False  # an EOS was found
    n_rest: int = 0  # REST triplets (dropped)
    n_skipped: int = 0  # tokens skipped outside well-formed triplets
    n_after_eos: int = 0  # tokens after the first EOS (ignored)
    n_dropped: int = 0  # notes outside the window dropped (keep_outside=False)

    @property
    def valid(self) -> bool:
        return not self.errors


# --------------------------------------------------------------------------- decoding


def _bpm_ratio(bpm) -> tuple[int, int]:
    """(num, den) with steps = time_10ms * num / den."""
    f = Fraction(str(bpm))  # exact for ints, numpy ints and short decimals such as 117.6
    if f <= 0:
        raise ValueError(f"bpm must be positive: {bpm!r}")
    return f.numerator * STEPS_PER_BEAT, f.denominator * TIME_RESOLUTION * _SECONDS_PER_MINUTE


def _snap(t: int, num: int, den: int) -> int:
    """Nearest 1/16 step to ``t`` (10 ms units), ties rounded up: floor(t * num / den + 1/2)."""
    return (2 * t * num + den) // (2 * den)


def _kind(a: int) -> str:
    if TIME_OFFSET <= a < DUR_OFFSET:
        return "t"
    if DUR_OFFSET <= a < NOTE_OFFSET:
        return "d"
    if NOTE_OFFSET <= a < REST:
        return "n"
    if a == REST:
        return "r"
    return "x"


def ids_to_notes(ids: Iterable[int], bpm, n_bars: int, *, require_eos: bool = True,
                 keep_outside: bool = True) -> Decoded:
    """Decode generated MIDI-LLM ids into window notes; malformed input is parsed as far as possible.

    See the module docstring for the rules and the error kinds.
    """
    if n_bars < 1:
        raise ValueError(f"n_bars must be >= 1: {n_bars}")
    num, den = _bpm_ratio(bpm)
    ids = [int(x) for x in ids]
    eos = EOS in ids
    n_after = 0
    if eos:
        k = ids.index(EOS)
        n_after = len(ids) - k - 1
        ids = ids[:k]
    amt = [x - LLAMA_VOCAB_SIZE for x in ids]
    kinds = [_kind(a) for a in amt]

    errors: Counter = Counter()
    triplets: list[tuple[int, int, int]] = []
    i, n, skipping, n_skipped = 0, len(amt), False, 0
    while i < n:
        if i + 2 < n and kinds[i] == "t" and kinds[i + 1] == "d" and kinds[i + 2] in ("n", "r"):
            triplets.append((amt[i], amt[i + 1], amt[i + 2]))
            i += 3
            skipping = False
            continue
        if kinds[i] == "x":
            errors["non_event_token"] += 1
        if not skipping:
            errors["bad_triplet"] += 1
            skipping = True
        n_skipped += 1
        i += 1

    window = n_bars * STEPS_PER_BAR
    notes: list[ENote] = []
    prev_t, n_rest, outside, dropped = None, 0, 0, 0
    for t, d, x in triplets:
        t -= TIME_OFFSET
        if prev_t is not None and t < prev_t:
            errors["time_backwards"] += 1
        prev_t = t
        if x == REST:
            n_rest += 1
            continue
        d -= DUR_OFFSET
        program, pitch = divmod(x - NOTE_OFFSET, MAX_PITCH)
        s = _snap(t, num, den)
        e = max(_snap(t + d, num, den), s + 1)
        if 0 <= s < window:
            e = min(e, window)
        elif keep_outside:
            outside += 1
        else:
            dropped += 1
            continue
        notes.append(ENote(s, e - s, pitch, program))
    if outside:
        errors["onset_outside"] = outside
    if require_eos and not eos:
        errors["no_eos"] = 1
    notes.sort(key=lambda m: (m.start, m.pitch, m.program, m.dur))
    return Decoded(notes, dict(sorted(errors.items())), eos, n_rest, n_skipped, n_after, dropped)


def notes_to_ids(notes: Iterable, bpm, eos: bool = True) -> list[int]:
    """Inverse of ``ids_to_notes`` for well-formed notes (tests and synthetic checks).

    ``notes`` are ENote-like ``(start, dur, pitch, program)`` in 1/16 steps; times are rounded to 10 ms the
    way anticipation rounds them; triplets in time order (ties by program, pitch), then EOS.
    """
    num, den = _bpm_ratio(bpm)

    def to_10ms(steps: int) -> int:  # nearest 10 ms to steps * den / num, ties up
        return (2 * steps * den + num) // (2 * num)

    out: list[tuple[int, int, int]] = []
    for s, d, p, prog in notes:
        t, end = to_10ms(int(s)), to_10ms(int(s) + int(d))
        if not (0 <= t < MAX_TIME and 0 <= end - t < MAX_DUR and 0 <= int(p) < MAX_PITCH
                and 0 <= int(prog) <= DRUM_PROGRAM):
            raise ValueError(f"note not encodable (time < {MAX_TIME}, duration < {MAX_DUR} x 10 ms): {(s, d, p, prog)}")
        out.append((t, end - t, NOTE_OFFSET + int(prog) * MAX_PITCH + int(p)))
    out.sort(key=lambda x: (x[0], x[2]))
    ids = [LLAMA_VOCAB_SIZE + v for t, d, x in out for v in (TIME_OFFSET + t, DUR_OFFSET + d, x)]
    return ids + [EOS] if eos else ids


# --------------------------------------------------------------------------- matching


def inst_key(program: int, level: str) -> int:
    """What 'same instrument' means: L1 -> GM family (0..15, drums 16); MT -> GM program."""
    if level == "L1":
        return 16 if program == DRUM_PROGRAM else program // 8
    if level == "MT":
        return program
    raise ValueError(f"level must be one of {LEVELS}: {level!r}")


def _greedy_pairs(gold: list, pred: list, ok: Callable, cost: Callable):
    """Pair each gold key (in order) with the unused pred key of least cost among those with ok(g, p)."""
    used = [False] * len(pred)
    pairs, left_gold = [], []
    for g in gold:
        best = None
        for j, p in enumerate(pred):
            if not used[j] and ok(g, p):
                c = cost(g, p)
                if best is None or c < best[0]:
                    best = (c, j)
        if best is None:
            left_gold.append(g)
        else:
            used[best[1]] = True
            pairs.append((g, pred[best[1]]))
    return pairs, left_gold, [p for j, p in enumerate(pred) if not used[j]]


def match(pred, gold, level: str, max_shift: int = MAX_SHIFT) -> dict:
    """Note-level comparison of one window; ``pred``/``gold`` are ``Decoded`` or lists of ENote."""
    pred = pred.notes if isinstance(pred, Decoded) else pred
    gold = gold.notes if isinstance(gold, Decoded) else gold
    P = [(int(m.start), int(m.pitch), inst_key(int(m.program), level), int(m.dur)) for m in pred]
    G = [(int(m.start), int(m.pitch), inst_key(int(m.program), level), int(m.dur)) for m in gold]
    cp, cg = Counter(x[:3] for x in P), Counter(x[:3] for x in G)
    tp = sum((cp & cg).values())
    tp_dur = sum((Counter(P) & Counter(G)).values())
    n_pred, n_gold = len(P), len(G)

    rest_g, rest_p = sorted((cg - cp).elements()), sorted((cp - cg).elements())
    pairs, rest_g, rest_p = _greedy_pairs(rest_g, rest_p, lambda g, p: g[:2] == p[:2] and g[2] != p[2],
                                          lambda g, p: 0)
    wrong_inst = len(pairs)
    pairs, rest_g, rest_p = _greedy_pairs(rest_g, rest_p, lambda g, p: g[0] == p[0] and g[2] == p[2],
                                          lambda g, p: (abs(p[1] - g[1]), p[1] - g[1]))
    octave = sum(1 for g, p in pairs if (p[1] - g[1]) % 12 == 0)
    pitch_other = len(pairs) - octave
    pairs, rest_g, rest_p = _greedy_pairs(rest_g, rest_p,
                                          lambda g, p: g[1:] == p[1:] and 0 < abs(p[0] - g[0]) <= max_shift,
                                          lambda g, p: (abs(p[0] - g[0]), p[0] - g[0]))
    shifts = Counter(p[0] - g[0] for g, p in pairs)
    denom = n_pred + n_gold
    return {
        "n_pred": n_pred,
        "n_gold": n_gold,
        "tp": tp,
        "tp_dur": tp_dur,
        "f1": 2 * tp / denom if denom else 1.0,
        "f1_dur": 2 * tp_dur / denom if denom else 1.0,
        "exact": tp_dur == n_pred == n_gold,
        "dur_wrong": tp - tp_dur,
        "wrong_inst": wrong_inst,
        "pitch_octave": octave,
        "pitch_other": pitch_other,
        "onset_shift": dict(sorted(shifts.items())),
        "missing": len(rest_g),
        "extra": len(rest_p),
    }


def score(pred: Decoded, gold: Decoded, level: str, **extra) -> dict:
    """One evaluation row: ``match`` + validity of ``pred`` (+ ``extra`` fields such as id, sample, bpm)."""
    row = dict(extra)
    row.update(match(pred, gold, level))
    row["valid"] = pred.valid
    row["eos"] = pred.eos
    row["errors"] = dict(pred.errors)
    row["pass"] = pred.valid and row["exact"]
    return row


# --------------------------------------------------------------------------- aggregation

_SUM_FIELDS = ("valid", "eos", "exact", "pass", "tp", "tp_dur", "n_pred", "n_gold", "f1")


def _units(rows: Sequence[Mapping]) -> dict[str, np.ndarray]:
    """Per-window sums (rows sharing an ``id`` are samples of one window; rows without one are windows)."""
    groups: dict = {}
    for i, r in enumerate(rows):
        groups.setdefault(r.get("id", i), []).append(r)
    out = {f: np.array([sum(float(r[f]) for r in g) for g in groups.values()]) for f in _SUM_FIELDS}
    out["k"] = np.array([float(len(g)) for g in groups.values()])
    return out


def _div(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


def _stats(u: dict[str, np.ndarray], axis=None) -> dict[str, np.ndarray]:
    s = {f: u[f].sum(axis=axis) for f in u}
    any_pass = (u["pass"] > 0).astype(float)
    mixed = ((u["pass"] > 0) & (u["pass"] < u["k"])).astype(float)
    n_win = u["k"].shape[-1]
    return {
        "valid": _div(s["valid"], s["k"]),
        "eos": _div(s["eos"], s["k"]),
        "precision": _div(s["tp"], s["n_pred"]),
        "recall": _div(s["tp"], s["n_gold"]),
        "f1": _div(2 * s["tp"], s["n_pred"] + s["n_gold"]),
        "precision_dur": _div(s["tp_dur"], s["n_pred"]),
        "recall_dur": _div(s["tp_dur"], s["n_gold"]),
        "f1_dur": _div(2 * s["tp_dur"], s["n_pred"] + s["n_gold"]),
        "macro_f1": _div(s["f1"], s["k"]),
        "exact": _div(s["exact"], s["k"]),
        "pass": _div(s["pass"], s["k"]),
        "pass_any": any_pass.sum(axis=axis) / n_win,
        "mixed": mixed.sum(axis=axis) / n_win,
    }


METRICS = ("valid", "eos", "precision", "recall", "f1", "precision_dur", "recall_dur", "f1_dur", "macro_f1",
           "exact", "pass", "pass_any", "mixed")


def summarize(rows: Sequence[Mapping]) -> dict:
    """Point estimates (see ``METRICS``) + ``n_windows`` / ``n_rows`` / ``k`` (samples per window, max).

    Rates are per generation (sample); ``pass`` = valid and exact; ``pass_any`` = share of windows with at
    least one passing sample (pass@k); ``mixed`` = share of windows where some but not all samples pass.
    Precision with no predicted note at all is 0.
    """
    if not rows:
        return {"n_windows": 0, "n_rows": 0, "k": 0, **{m: float("nan") for m in METRICS}}
    u = _units(rows)
    out = {m: float(v) for m, v in _stats(u).items()}
    out.update(n_windows=int(len(u["k"])), n_rows=len(rows), k=int(u["k"].max()))
    return out


def bootstrap_ci(rows: Sequence[Mapping], n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> dict[str, tuple[float, float]]:
    """Percentile ``1 - alpha`` intervals for ``METRICS``, resampling windows with replacement."""
    if not rows:
        return {m: (float("nan"), float("nan")) for m in METRICS}
    u = _units(rows)
    n = len(u["k"])
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    st = _stats({f: v[idx] for f, v in u.items()}, axis=1)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {m: tuple(float(x) for x in np.percentile(st[m], q)) for m in METRICS}


def _units_by_id(rows: Sequence[Mapping], ids: Sequence) -> dict[str, np.ndarray]:
    """``_units`` with the windows in the order of ``ids``."""
    groups: dict = {}
    for r in rows:
        groups.setdefault(r["id"], []).append(r)
    out = {f: np.array([sum(float(r[f]) for r in groups[i]) for i in ids]) for f in _SUM_FIELDS}
    out["k"] = np.array([float(len(groups[i])) for i in ids])
    return out


def bootstrap_diff(rows_a: Sequence[Mapping], rows_b: Sequence[Mapping], n_boot: int = 1000, seed: int = 0,
                   alpha: float = 0.05) -> dict[str, tuple[float, float, float]]:
    """Paired comparison of two evaluations of the same windows (e.g. two runs on one val set):
    ``(a - b, lo, hi)`` for ``METRICS`` -- the point difference of ``summarize`` and a percentile ``1 - alpha``
    interval; every bootstrap draw resamples windows with replacement and uses the same windows for a and b.
    Rows are grouped into windows by ``id``; both sides must cover the same ids."""
    ids_a, ids_b = {r["id"] for r in rows_a}, {r["id"] for r in rows_b}
    if ids_a != ids_b:
        raise ValueError(f"bootstrap_diff: the two sides cover different windows "
                         f"({len(ids_a - ids_b)} only in a, {len(ids_b - ids_a)} only in b)")
    if not ids_a:
        return {m: (float("nan"),) * 3 for m in METRICS}
    ids = sorted(ids_a)
    ua, ub = _units_by_id(rows_a, ids), _units_by_id(rows_b, ids)
    pa, pb = _stats(ua), _stats(ub)
    idx = np.random.default_rng(seed).integers(0, len(ids), size=(n_boot, len(ids)))
    sa = _stats({f: v[idx] for f, v in ua.items()}, axis=1)
    sb = _stats({f: v[idx] for f, v in ub.items()}, axis=1)
    q = [100 * alpha / 2, 100 * (1 - alpha / 2)]
    return {m: (float(pa[m] - pb[m]), *(float(x) for x in np.percentile(sa[m] - sb[m], q))) for m in METRICS}


_NOTE_ERRORS = ("dur_wrong", "wrong_inst", "pitch_octave", "pitch_other", "missing", "extra")


def error_summary(rows: Sequence[Mapping]) -> dict:
    """``structural``: rows with each error kind; ``notes``: totals per note error type;
    ``onset_shift``: histogram of shifts (pred - gold, in 1/16)."""
    structural, notes, shifts = Counter(), Counter(), Counter()
    for r in rows:
        structural.update(r["errors"].keys())
        notes.update({k: r[k] for k in _NOTE_ERRORS})
        for k, c in r["onset_shift"].items():
            shifts[int(k)] += c
    notes["onset_shift"] = sum(shifts.values())
    return {"structural": dict(sorted(structural.items())), "notes": {k: notes[k] for k in
            ("onset_shift",) + _NOTE_ERRORS}, "onset_shift": dict(sorted(shifts.items()))}


BUCKET_ORDER = {
    "bpm": ("<90", "90-119", "120-149", ">=150"),
    "n_bars": ("1", "2", "3", "4"),
    "n_notes": ("1-8", "9-16", "17-32", "33-64", "65+"),
    "win_quant": ("<0.9", ">=0.9", "n/a"),
    "n_parts": ("1", "2", "3-4", "5-7", "8+"),
}


def bucket(key: str, value) -> str:
    """Bucket label of a window attribute (``BUCKET_ORDER`` lists the labels in display order)."""
    if value is None or (isinstance(value, float) and value != value):
        return "n/a"
    if key == "bpm":
        return "<90" if value < 90 else "90-119" if value < 120 else "120-149" if value < 150 else ">=150"
    if key == "n_bars":
        return str(int(value))
    if key == "n_notes":
        return "1-8" if value <= 8 else "9-16" if value <= 16 else "17-32" if value <= 32 else \
            "33-64" if value <= 64 else "65+"
    if key == "win_quant":
        return "<0.9" if value < 0.9 else ">=0.9"
    if key == "n_parts":
        return "1" if value <= 1 else "2" if value == 2 else "3-4" if value <= 4 else "5-7" if value <= 7 else "8+"
    raise ValueError(f"unknown bucket key: {key!r}")
