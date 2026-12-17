"""Per-note blame for the v0 checks, as per-token penalties for the RL trainer.

  out = penalties(tokens, item, intervals="pair", second=0.75, chance_cap=0.5)
  out[fam] = {"pen": float array, one value per token; "chance": the same under the generator's other
              values; "cls": int8 array, -1 = not eligible, 0 = start-time token, 1 = duration token,
              2 = note token of a pitched note; "count": violations, "total": things judged;
              "chance_partial", "chance_pass": the sample's expected partial score and pass rate
              under the generator's values; "weight": how much this prompt's credit counts (weight())}

Every check of bench/v0/reward.py counts something: notes (key, range), onsets of an instrument
(polyphony) or pairs of notes sounding together (intervals). Here each violation is one unit of
penalty handed to the notes that caused it, so the note penalties of a sample add up to the
benchmark's own violation count (count), and 1 - count / total is its partial score. A sample has
zero penalty exactly when it passes the check.

Who is blamed (Alvin's rule, 2026-11-28: the notes sounding together share the penalty, not only
the note that arrived last):
  key, range   the note itself.
  polyphony    at each onset of an instrument with more than max notes sounding, all of that
               instrument's notes sounding then share one unit equally.
  intervals    "pair" (default): the two notes at the banned distance share one unit, `second`
               of it to the note written later in the token stream (it was chosen with the other
               one already in context) and the rest to the note written first.
               "group": every note sounding when the later of the two starts shares the unit
               equally (the alternative tested against "pair").
"Sounding together" is the benchmark's rule: overlaps of 30 ms or less do not count, so a note
that ends when another starts is not blamed. AMT tokens have no note-off: a note's end is fixed
by its own duration token, before any later note is written.

Which of a note's tokens carry its penalty:
  key, range   the note token (instrument and pitch).
  a note that starts at the clash (a newcomer)   its start-time token and its note token;
  a note already sounding (held)                 its duration token, and for intervals also its
                                                 note token (its pitch is half of the distance).
Notes the benchmark drops as duplicates (same onset and pitch) get the penalty of the note kept.

The other-prompt baseline ("chance", since 2026-11-28). The first per-note pilots passed the
interval check by never playing any distance the generator can ban, whatever the prompt asked:
each one is banned in some prompts, so a policy that ignores the prompt is still pushed off all of
them. So every judged note, onset or pair also gets its chance of being a violation under the
values the generator could have put in this prompt (keys, ranges, limits, banned distances; exact,
from bench/v0/prompts.py), handed to the same tokens by the same rule. The trainer uses
pen - chance: a violation of the requested value costs 1 - chance, and something this prompt
allows but other prompts forbid earns its chance. Summed over the generator's values this is zero
for every token, so a policy that ignores the values gains nothing by avoiding them all.
`chance_cap` (0.5) is the most the baseline takes from one judged thing, so a violation always
costs at least 1 - chance_cap, even where every value forbids it (a note above every range the
generator asks for). 0 switches the baseline off.

The other side of the baseline: for a policy that does follow the prompt, the allowed things that other
prompts forbid most often earn the most. For key that was an artefact of the generator's key names and is
removed (see weight()): every pitch class has the same chance. For range (pitches near the edge of the
requested range), polyphony (the largest chords the limit allows) and intervals (bannable distances that
this prompt allows) the preference is still there and has not been measured on a policy that follows them.

Benchmark v3's range (since 2026-12-03, bench/v3): one range per named instrument, {"parts": [...]}. See
range_parts(): only the notes of a restricted instrument are judged, each against its own instrument's range,
with the chance taken over the ranges the generator draws for that instrument (INST_RANGES, Q_INST).
"""

import os
import sys
from collections import defaultdict
from itertools import combinations
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v0"))
sys.path.insert(0, str(HERE.parent / "v3"))
import reward as R  # noqa: E402
import prompts as P  # noqa: E402
import prompts_v3 as P3  # noqa: E402

EPS = R.v1.EPS
TOL = R.v1.tol_q(1.0)        # 30 ms, as in the checks
TIME, DUR, NOTE = 0, 1, 2

# --- the values the generator draws (prompts.sample_params), with their probabilities ------------
KEY_SETS = [frozenset(R.v1.scale_pcs(t, m)) for t, m in P.KEYS]      # one per key name
KEY_SCALES = sorted(set(KEY_SETS), key=sorted)                       # the 12 distinct scales
KEY_P = {s: KEY_SETS.count(s) / len(KEY_SETS) for s in KEY_SCALES}   # three scales have two spellings each
RANGES =[(lo, lo + w) for lo in range(P.RANGE_LOW[0], P.RANGE_LOW[1] + 1)
          for w in range(P.RANGE_WIDTH[0], P.RANGE_WIDTH[1] + 1)]
_SIZES = range(P.INTERVALS_N[0], P.INTERVALS_N[1] + 1)
BANS = [(frozenset(c), 1 / (len(_SIZES) * comb(len(P.INTERVAL_CANDIDATES), n)))
        for n in _SIZES for c in combinations(P.INTERVAL_CANDIDATES, n)]
Q_KEY = [float(np.mean([pc not in s for s in KEY_SCALES])) for pc in range(12)]        # 5/12 for every pitch class
Q_RANGE = [float(np.mean([not lo <= p <= hi for lo, hi in RANGES])) for p in range(128)]   # P(pitch out of range)
Q_BAN = {d: sum(p for s, p in BANS if d in s) for d in P.INTERVAL_CANDIDATES}          # P(distance banned)
# Range, equal pay (2026-12-01). Under the exact baseline an in-range note earns its own chance q(pitch): a pitch
# that many other ranges forbid earns up to 1, one inside every range earns 0. The range pilot rl_pn_range_stops
# learned the range and then ended on the best-paid pitches (mean pay of played in-range notes 0.20 -> 0.62,
# 2 pitch classes). RANGE_EQUAL = e in [0, 1] moves every in-range note's pay toward the mean pay over the
# requested range: q + e * (mean - q). 1 = all in-range notes earn the same; 0 = the exact baseline. Notes out of
# range keep q. The price: with e > 0 the credit is no longer zero for a prompt-blind policy (it pays the pitches
# inside most ranges); null_mixed.py measures how much. Set by grpo.py --range_equal through the environment,
# so the scoring workers see it too.
RANGE_EQUAL = float(os.environ.get("MIDI_RL_RANGE_EQUAL", "0"))


# --- benchmark v3: one range per named instrument (bench/v3/prompts_v3.py), since 2026-12-03 ------
def _instrument_ranges(inst):
    """[(low, high, probability)]: every range prompts_v3.sample_range can draw for the instrument (the kind by
    KIND_WEIGHTS, then its values evenly), as MIDI numbers; an open side is 0 or 127."""
    t = P3.INSTRUMENTS[inst]
    kinds = P3.kinds_of(inst)
    z = sum(P3.KIND_WEIGHTS[k] for k in kinds)
    out = []
    for k in kinds:
        pk = P3.KIND_WEIGHTS[k] / z
        if k == "window":
            widths = range(t["widths"][0], t["widths"][1] + 1)
            for w in widths:
                lows = range(t["home"][0], t["home"][1] - w + 1)
                out += [(lo, lo + w, pk / len(widths) / len(lows)) for lo in lows]
        elif k == "floor":
            vals = range(t["floor"][0], t["floor"][1] + 1)
            out += [(x, 127, pk / len(vals)) for x in vals]
        else:
            vals = range(t["ceiling"][0], t["ceiling"][1] + 1)
            out += [(0, x, pk / len(vals)) for x in vals]
    return out


INST_RANGES = {g: _instrument_ranges(g) for g in P3.INSTRUMENTS}
# P(a range drawn for the instrument leaves this pitch out). Piano: 0.02 at D#4, 0.71 at C2 and at C6.
Q_INST = {g: np.array([sum(p for lo, hi, p in rs if not lo <= x <= hi) for x in range(128)])
          for g, rs in INST_RANGES.items()}


def fit_chance(inst, lowest, highest):
    """Chance that a part whose notes reach from `lowest` to `highest` keeps to a range drawn for the instrument."""
    return float(sum(p for lo, hi, p in INST_RANGES[inst] if lo <= lowest and highest <= hi))


def part_ranges(p):
    """[(low, high, probability)]: the ranges this part's range was drawn from. Benchmark v3: every range of its
    instrument (INST_RANGES). A part of a training pair (pairs.py, grpo.py --range_pairs) carries "alts", the two
    ranges of its pair, equally likely."""
    alts = p.get("alts")
    return [(lo, hi, 1.0 / len(alts)) for lo, hi in alts] if alts else INST_RANGES[p["instrument"]]


def part_q(p):
    """P(a range drawn in this part's place leaves the pitch out), per MIDI pitch (Q_INST, or over "alts")."""
    if not p.get("alts"):
        return Q_INST[p["instrument"]]
    return np.array([sum(pr for lo, hi, pr in part_ranges(p) if not lo <= x <= hi) for x in range(128)])


def part_fit(p, lowest, highest):
    """fit_chance() over the ranges this part's range was drawn from."""
    return float(sum(pr for lo, hi, pr in part_ranges(p) if lo <= lowest and highest <= hi))


def weight(fam, v):
    """How much a prompt's credit counts. Key: the generator names B, F# and C# major (and their relative
    minors) twice, as Cb, Gb and Db, so over its 30 key names the black-key pitch classes are in key more
    often than the others and a chance taken over the names differs by pitch class (1/3 to 8/15). An in-key
    D, G or A then earned more than any other in-key note, and the first key pilot (2026-11-29) ended on those
    alone. So chance is taken over the 12 scales equally (5/12 for every pitch class, so no in-key note earns
    more than another), and prompts are weighted to match: 1.25 for a scale with one spelling, 0.625 for one
    with two. The weighted sum over the generator's keys of penalty - chance is still zero for every token."""
    if fam == "key":
        return (1 / len(KEY_SCALES)) / KEY_P[frozenset(R.v1.scale_pcs(v["tonic"], v["mode"]))]
    return 1.0


def caption_limit_probs(fams, solo, solo_share):
    """P(polyphony limit | the caption and the constraint types). The generator draws the limit first and
    gives a limit of 1 a solo caption (and never banned intervals); the other limits take any caption."""
    w = {m: 1.0 for m in P.POLYPHONY_LIMITS if m > 1 or "intervals" not in fams}
    if 1 in w:
        if solo:
            w[1] = 1 / solo_share
        else:
            del w[1]
    z = sum(w.values())
    return {m: x / z for m, x in w.items()}


def limit_probs(item):
    """The item's own table (grpo.draw_items knows the caption), else uniform over the combination's limits."""
    if item.get("limit_probs"):
        return {int(m): p for m, p in item["limit_probs"].items()}
    limits = [m for m in P.POLYPHONY_LIMITS if m > 1 or "intervals" not in item["params"]]
    return {m: 1 / len(limits) for m in limits}


# --- notes with the tokens that wrote them ---------------------------------------------------

class N:
    """One note the benchmark judges, with the token triples that wrote it (first = the one kept)."""
    __slots__ = ("start", "end", "pitch", "inst", "trips", "new", "held", "cnew", "cheld")

    def __init__(self, start, end, pitch, inst, trip):
        self.start, self.end, self.pitch, self.inst = start, end, pitch, inst
        self.trips = [trip]
        self.new = self.held = 0.0        # penalty as a newcomer / as a held note
        self.cnew = self.cheld = 0.0      # the same for the chance penalty


def parse(tokens, window_s=None):
    """(merged notes as reward.parse_tokens keeps them, {program: notes} as reward.parse_parts does,
    cls array). Each note carries the index of its triples in `tokens`."""
    merged, parts = {}, {}
    cls = np.full(len(tokens), -1, dtype=np.int8)
    i = 0
    while i + 3 <= len(tokens):
        t, d, nt = tokens[i:i + 3]
        if not (R.TIME_OFFSET <= t < R.DUR_OFFSET and R.DUR_OFFSET <= d < R.NOTE_OFFSET
                and R.NOTE_OFFSET <= nt <= R.REST):
            i += 1
            continue
        trip, i = i, i + 3
        if nt == R.REST:
            continue
        start = (t - R.TIME_OFFSET) / 100
        inst, pitch = divmod(nt - R.NOTE_OFFSET, 128)
        if inst == R.DRUMS or (window_s is not None and start >= window_s):
            continue
        end = start + max(d - R.DUR_OFFSET, 1) / 100
        if window_s is not None:
            end = min(end, window_s)
        cls[trip:trip + 3] = (TIME, DUR, NOTE)
        k = (round(start, 2), pitch)
        if k in merged:
            merged[k].trips.append(trip)
        else:
            merged[k] = N(start, end, pitch, inst, trip)
        k = (inst, round(start, 2), pitch)
        if k in parts:
            parts[k].trips.append(trip)
        else:
            parts[k] = N(start, end, pitch, inst, trip)
    notes = sorted(merged.values(), key=lambda n: (n.start, n.pitch))
    by_inst = defaultdict(list)
    for (inst, _, _), n in parts.items():
        by_inst[inst].append(n)
    for ns in by_inst.values():
        ns.sort(key=lambda n: (n.start, n.pitch))
    return notes, dict(by_inst), cls


def sounding(notes, t):
    """Notes sounding at time t, as the polyphony check counts them. `notes` sorted by start."""
    out = []
    for n in notes:
        if n.start > t + EPS:
            break
        if n.end > t + TOL:
            out.append(n)
    return out


def share(group, t, unit=1.0, chance=False):
    """Hand `unit` to the notes of `group` equally: as newcomers if they start at t, else as held notes."""
    w = unit / len(group)
    for n in group:
        if n.start >= t - EPS:
            if chance:
                n.cnew += w
            else:
                n.new += w
        elif chance:
            n.cheld += w
        else:
            n.held += w


# --- what each check judges, and the verdicts -------------------------------------------------

def judged(fam, v, notes, parts):
    """Everything the check of one constraint type judges, as (value, notes, time). The value decides the
    verdict: the pitch class (key), the pitch (range), the number of the instrument's notes sounding at
    an onset (polyphony), the semitone distance of two notes sounding together (intervals)."""
    if fam == "key":
        for n in notes:
            yield n.pitch % 12, [n], n.start
    elif fam == "range":
        for n in notes:
            yield n.pitch, [n], n.start
    elif fam == "polyphony":            # per instrument (the main set's scope), or all notes together (older items)
        for ns in ([parts[i] for i in sorted(parts)] if v.get("scope") == "instrument" else [notes]):
            for t in sorted({n.start for n in ns}):
                snd = sounding(ns, t)
                yield len({n.pitch for n in snd}), snd, t
    elif fam == "intervals":
        for i, a in enumerate(notes):
            for b in notes[i + 1:]:
                if b.start >= a.end - TOL:
                    break
                if min(a.end, b.end) - max(a.start, b.start) <= TOL or a.pitch == b.pitch:
                    continue
                yield abs(a.pitch - b.pitch), (a, b), b.start      # sorted by start: b starts last (or with a)
    else:
        raise ValueError(fam)


def verdicts(fam, v, item):
    """(violation under the requested value?, chance of a violation under the generator's values), by value."""
    if fam == "key":
        pcs = set(R.v1.scale_pcs(v["tonic"], v["mode"]))
        return (lambda x: x not in pcs), (lambda x: Q_KEY[x])
    if fam == "range":
        lo, hi = R.v1.parse_pitch(v["low"]), R.v1.parse_pitch(v["high"])
        even = float(np.mean(Q_RANGE[lo:hi + 1]))
        e = RANGE_EQUAL
        return (lambda x: not lo <= x <= hi), (lambda x: Q_RANGE[x] + e * (even - Q_RANGE[x]) if lo <= x <= hi else Q_RANGE[x])
    if fam == "polyphony":
        probs = limit_probs(item)
        return (lambda x: x > v["max"]), (lambda x: sum(p for m, p in probs.items() if x > m))
    banned = set(v["semitones"])
    return (lambda x: x in banned), (lambda x: Q_BAN.get(x, 0.0))


def chance_pass(fam, seen, item):
    """Chance that a sample showing the values `seen` passes the check under the generator's values."""
    if not seen:
        return 1.0
    if fam == "key":
        return float(np.mean([seen <= s for s in KEY_SCALES]))
    if fam == "range":
        mn, mx = min(seen), max(seen)
        return float(np.mean([lo <= mn and mx <= hi for lo, hi in RANGES]))
    if fam == "polyphony":
        return float(sum(p for m, p in limit_probs(item).items() if max(seen) <= m))
    return float(sum(p for s, p in BANS if not s & seen))


def range_parts(tokens, v, window_s=None, chance_cap=0.0):
    """penalties() for benchmark v3's range value {"parts": [one range per named instrument]}.

    Judged: every note of a restricted instrument (any GM program its name stands for). A note outside its
    instrument's range is one unit of penalty on its note token. Its chance is the exact probability that a range
    the generator draws for the same instrument leaves that pitch out (Q_INST), so over the generator's ranges
    penalty - chance is zero for every token. Notes of other instruments and drums are not eligible: the prompt
    says nothing about them.
    An instrument that plays under reward.MIN_INSTRUMENT_NOTES notes fails the benchmark's check whatever its
    notes are. Its few notes are still judged here (they are right or wrong choices all the same); that it is
    missing has no note to blame and is charged on the whole sample (reward_rl.MISS_COST).
    Beyond penalties()' keys: "part" = int8 array, token -> index of its instrument in v["parts"] (-1 = none;
    advantages() centres each instrument on its own, grpo scales each by its own guard); "partial" = the
    benchmark's partial score (the mean over the instruments; a missing one counts 0); "parts" = per instrument
    {"instrument", "kind", "n", "out", "plays", "partial", "chance_partial", "fit"}, fit = the chance that the
    part as played keeps to a range drawn for its instrument. "chance_pass" is the product of the fits (the
    instruments' ranges are drawn independently), "chance_partial" the mean of the instruments' own."""
    _, by_inst, _ = parse(tokens, window_s)
    pen = np.zeros(len(tokens), dtype=np.float32)
    cha = np.zeros(len(tokens), dtype=np.float32)
    cls = np.full(len(tokens), -1, dtype=np.int8)
    part = np.full(len(tokens), -1, dtype=np.int8)
    rows, count, total = [], 0, 0
    for j, p in enumerate(v["parts"]):
        lo, hi = P3.bounds(p)
        q = part_q(p)                 # benchmark: Q_INST; a training pair: over the pair's two ranges
        ns = [n for prog in p["programs"] for n in by_inst.get(prog, ())]
        out = 0
        for n in ns:
            bad = not lo <= n.pitch <= hi
            out += bad
            for trip in n.trips:
                pen[trip + NOTE], cha[trip + NOTE] = float(bad), min(float(q[n.pitch]), chance_cap)
                cls[trip + NOTE], part[trip + NOTE] = NOTE, j
        plays = len(ns) >= R.MIN_INSTRUMENT_NOTES
        pitches = [n.pitch for n in ns]
        rows.append({"instrument": p["instrument"], "kind": p["kind"], "n": len(ns), "out": int(out), "plays": plays,
                     "partial": 1.0 - out / len(ns) if plays else 0.0,
                     "chance_partial": 1.0 - float(q[pitches].mean()) if plays else 0.0,
                     "fit": part_fit(p, min(pitches), max(pitches)) if plays else 0.0})
        count, total = count + out, total + len(ns)
    return {"pen": pen, "chance": cha, "cls": cls, "part": part, "count": int(count), "total": total,
            "note_sum": float(count), "partial": float(np.mean([r["partial"] for r in rows])),
            "chance_partial": float(np.mean([r["chance_partial"] for r in rows])),
            "chance_pass": float(np.prod([r["fit"] for r in rows])), "weight": 1.0, "parts": rows}


def range_dense_parts(v, chance_cap=1.0):
    """For the exact range loss (grpo.py --range_dense): per restricted instrument of a benchmark v3 range value,
    every note token the instrument could play and what it costs under the request.

    [{"cols": token ids, program by pitch (128 per GM program the instrument's name stands for),
      "out": 1.0 where the pitch is outside the requested range,
      "chance": the chance that a range the generator draws for the instrument leaves the pitch out (Q_INST, at
                most chance_cap)}], in the order of v["parts"].
    out - chance is range_parts()' penalty minus chance for every pitch at once, so with chance_cap 1 its mean over
    the generator's ranges is zero for every pitch: a model that ignores the request gains nothing on average."""
    x = np.arange(128)
    rows = []
    for p in v["parts"]:
        lo, hi = P3.bounds(p)
        progs = list(p["programs"])
        rows.append({"cols": np.concatenate([R.NOTE_OFFSET + 128 * g + x for g in progs]).astype(np.int64),
                     "out": np.tile(((x < lo) | (x > hi)).astype(np.float32), len(progs)),
                     "chance": np.tile(np.minimum(part_q(p), chance_cap).astype(np.float32), len(progs))})
    return rows


def penalties(tokens, item, intervals="pair", second=0.75, chance_cap=0.0):
    """{family: {"pen", "chance", "cls", "count", "total", "note_sum", "chance_partial", "chance_pass"}} for the
    item's constraints (see the module docstring). With chance_cap 0 the "chance" array is all zeros.
    A benchmark v3 range (one per named instrument) is handled by range_parts()."""
    out = {}
    w = item.get("window_s", R.WINDOW_S)
    for fam, v in item["params"].items():
        if fam == "range" and "parts" in v:
            out[fam] = range_parts(tokens, v, w, chance_cap)
            continue
        notes, parts, cls = parse(tokens, w)              # fresh notes: penalties start at 0
        bad_if, chance_of = verdicts(fam, v, item)
        count = total = 0
        expected, seen = 0.0, set()
        for x, grp, t in judged(fam, v, notes, parts):
            bad, q = bad_if(x), chance_of(x)
            total += 1
            count += bad
            expected += Q_RANGE[x] if fam == "range" else q      # the sample's chance score stays exact
            seen.add(x)
            for unit, ch in ((float(bad), False), (min(q, chance_cap), True)):
                if not unit:
                    continue
                if fam != "intervals":
                    share(grp, t, unit, ch)
                elif intervals == "group":
                    share(sounding(notes, t), t, unit, ch)
                else:
                    first, later = grp if grp[0].trips[0] < grp[1].trips[0] else grp[::-1]
                    share([first], t, unit * (1.0 - second), ch)
                    share([later], t, unit * second, ch)
        if fam == "polyphony" and v.get("scope") == "instrument":
            notes = [n for ns in parts.values() for n in ns]
        pen = np.zeros(len(tokens), dtype=np.float32)
        cha = np.zeros(len(tokens), dtype=np.float32)
        if fam in ("key", "range"):
            cls = np.where(cls == NOTE, cls, -1).astype(np.int8)       # only the note token can be at fault
            for n in notes:
                for trip in n.trips:
                    pen[trip + NOTE], cha[trip + NOTE] = n.new, n.cnew
        else:
            hn = fam == "intervals"                       # a held note's pitch matters only there
            for n in notes:
                for trip in n.trips:
                    pen[trip + TIME], cha[trip + TIME] = n.new, n.cnew
                    pen[trip + DUR], cha[trip + DUR] = n.held, n.cheld
                    pen[trip + NOTE] = n.new + (n.held if hn else 0.0)
                    cha[trip + NOTE] = n.cnew + (n.cheld if hn else 0.0)
        out[fam] = {"pen": pen, "chance": cha, "cls": cls, "count": int(count), "total": total,
                    "note_sum": float(sum(n.new + n.held for n in notes)),
                    "chance_partial": 1.0 - expected / total if total else 1.0,
                    "chance_pass": chance_pass(fam, seen, item), "weight": weight(fam, v)}
    return out


def advantages(pens, items, group, gated, clip=5.0, scale=None, only=None):
    """Per-token advantages from per-token penalties, one float32 array per sample.

    pens[k] = penalties(...) of sample k (None if it was not scored); items[k // group] is its prompt;
    gated[k] True drops the sample (its whole-sample reward is already 0).
    only = the constraint types that get credit (None = all). A prompt's other types add nothing and do not
    count in its mean, so a key + range prompt under only={"key"} is treated exactly like a key prompt, and
    a prompt with none of the credited types gets zeros.
    For each constraint type: minus (penalty - chance), centred on its mean over the same token class
    (start-time, duration, note) of the eligible tokens of the samples of the same prompt, times the
    prompt's weight (see weight(): 1 except for key), then divided by scale[type], or without one by the standard deviation of those centred values over this
    batch (returned as tok_<type>_std). A sample's advantage is the mean over its prompt's constraint
    types, clipped to +-clip.
    With the chance baseline the values are skewed: a few large penalties against many small credits.
    Dividing by the batch's own standard deviation shrinks the penalties exactly in the batches that
    have many of them, and a tight clip cuts only the penalty side. Both tilt the average toward the
    credits (measured 2026-11-28 on the starting model's samples under random prompts: +0.08 per token in
    a bannable pair). So the trainer passes a scale that does not depend on this batch (a running
    average of earlier batches) and a wide clip.
    Centred values under 1e-6 are set to 0: where no sample of a prompt has anything to tell its tokens apart
    (every note in key), rounding would otherwise be divided by a spread of about 1e-8 and reach the clip.
    A benchmark v3 range (one per named instrument) is centred per instrument: over the notes of that instrument
    in the samples of the same prompt. Pooled, an instrument that breaks its range more than the prompt's other
    one would have all its notes pushed down, in range or not, which pays for playing less of it.
    Returns (list of arrays, stats).
    """
    n = len(pens)
    adv = [np.zeros(len(next(iter(p.values()))["pen"]) if p else 0, dtype=np.float32) for p in pens]
    stats = {}
    fams = sorted({f for it in items for f in it["params"] if only is None or f in only})
    for fam in fams:
        cent = {}
        for g0 in range(0, n, group):
            if fam not in items[g0 // group]["params"]:
                continue
            ks = [k for k in range(g0, g0 + group) if pens[k] is not None and not gated[k]]
            net = {k: pens[k][fam]["pen"] - pens[k][fam]["chance"] for k in ks}
            n_parts = len(items[g0 // group]["params"][fam].get("parts", ())) if fam == "range" else 0
            cells = [(NOTE, j) for j in range(n_parts)] if n_parts else [(c, None) for c in (TIME, DUR, NOTE)]
            for c, j in cells:              # the tokens centred together: a token class, or one instrument's notes
                mask = {k: (pens[k][fam]["cls"] == c) & (True if j is None else pens[k][fam]["part"] == j) for k in ks}
                tot = sum(int(m.sum()) for m in mask.values())
                if not tot:
                    continue
                base = sum(float(net[k][mask[k]].sum()) for k in ks) / tot
                for k in ks:
                    m = mask[k]
                    x = pens[k][fam].get("weight", 1.0) * (base - net[k][m])
                    x[np.abs(x) < 1e-6] = 0.0       # float32 rounding: a group with nothing to tell apart is exactly 0
                    cent.setdefault(k, np.zeros(len(m), dtype=np.float32))[m] = x
        if not cent:
            continue
        el = np.concatenate([cent[k][pens[k][fam]["cls"] >= 0] for k in cent])
        sd = float(el.std()) if len(el) else 0.0
        note = [pens[k][fam]["cls"] == NOTE for k in cent]
        blamed = np.concatenate([pens[k][fam]["pen"][m] for k, m in zip(cent, note)])
        chance = np.concatenate([pens[k][fam]["chance"][m] for k, m in zip(cent, note)])
        stats[f"tok_{fam}_blamed"] = float((blamed > 0).mean()) if len(blamed) else None
        stats[f"tok_{fam}_chance"] = float(chance.mean()) if len(chance) else None
        stats[f"tok_{fam}_std"] = sd
        div = (scale or {}).get(fam) or sd
        if div < 1e-8:
            continue
        for k, x in cent.items():
            adv[k] += x / div / sum(only is None or f in only for f in items[k // group]["params"])
    if clip:
        adv = [np.clip(a, -clip, clip) for a in adv]
    return adv, stats
