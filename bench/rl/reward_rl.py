"""RL reward for MIDI-LLM on the v0 constraints. The benchmark score stays in bench/v0/reward.py;
this adds shaping and guards so the policy cannot pass by playing less music.

  r, info = reward(tokens, item)

Gate (r = 0), checked first:
  - the benchmark gate: at least 16 pitched notes, at most 64 events at one onset;
  - last onset >= 99 s: AMT time tokens end at 99.99 s, after which the model stacks the
    remaining notes on one tick. Sparse output passes more often, so it must not be able
    to run into that limit for free;
  - pitched share < PITCHED_MIN of the note events: drums around 16 pitched notes would pass
    every check.
Per constraint f, s_f in [0, 1]:
  key, range            0.5 * partial + 0.5 * pass
  polyphony, intervals  0.5 * partial + 0.5 * pass * fill
r = mean of s_f over the item's constraints.

fill (texture vs the base model): all four constraints are prohibitions, and thinner texture
makes polyphony and intervals easier (one line can't break a banned interval). For each pitched
part, texture = mean notes sounding at its onsets (the polyphony check's count). Its target is
min(polyphony limit, the base floor for its GM family), where the floor is the 25th percentile
of that family's texture in base-model samples (base_stats.json). fill = note-weighted mean over
parts of min(1, texture / target). A limit of 1 makes every target 1, so fill is 1.
A thin pass still beats a violation (0.5 + 0.5 * fill vs 0.5 * partial), but less than
a pass at the base model's texture.

With `chance` (since 2026-11-28: the sample's expected partial score and pass rate under the values
the generator could have put in the prompt, from credit.penalties) the reward is what the benchmark
reads as following the prompt, the requested score minus the chance score:
  s_f = weight_f * [0.5 * (partial - chance partial) + 0.5 * guards_f * (pass - chance pass)]
  r   = 0.5 + 0.5 * mean of s_f                (gated samples still get 0)
weight_f is 1 except for key (credit.weight: the 12 scales count equally, so a key prompt whose scale the
generator names twice counts half; r can then pass 1 by a little).
A sample that passes whatever the prompt asks (the first per-note pilots: no bannable interval at
all) scores 0.5, like one that ignores the prompt. Only a sample that fits this prompt better than
the others scores more. Averaged over the generator's values s_f is 0 for any sample, whatever its
guards: the guards scale the gap between pass and chance pass, so they cannot pay for failing.
(Until 2026-11-28 22:50 they multiplied the pass alone, which docked every sample likely to pass
and so paid for playing more bannable intervals.) guards_f multiplies the factors, each
min(1, value / floor), that make a cheap way of fitting the prompt worth less (GUARDS):
  fill      polyphony, intervals   texture, as above
  length    intervals, and polyphony with a limit above 1: median note length vs the base model's
            25th percentile (short notes overlap less)
  variety   key, intervals: effective number of pitch classes (exp of the entropy of the pitch-class
            histogram) vs the base model's 10th percentile (a few repeated pitch classes make no
            banned interval and fit many keys)
  span      range: the spread of the sample's pitches (95th minus 5th percentile, in semitones) vs SPAN_FLOOR,
            half the narrowest range the generator asks for. A few neighbouring pitches fit many ranges.
Range has the guards variety and span since 2026-12-01 (fill was tried and left out: it pushed a prompt-blind policy toward denser music): the range pilot rl_pn_range_stops learned the range
and then ended on one line of two pitch classes within 3 semitones, with no guard in its way.
info["guard"] = {family: product of its guards}; grpo.py --guard_credit also scales the per-note credit by it.

Benchmark v3's range (since 2026-12-03): one range per named instrument, {"parts": [...]} (bench/v3). Its score is
the mean over the restricted instruments of
  an instrument that plays (at least 8 notes in the scored part):
      0.5 * (its notes in range - chance of that) + 0.5 * guard * (its range met - chance of that)
  an instrument that does not:   -MISS_COST
with the chances taken over the ranges the generator draws for that instrument (credit.range_parts), so each
playing instrument averages 0 over them whatever it plays. Scored per instrument, not as the benchmark's joint
pass: an instrument that keeps its range is paid even when the prompt's other one does not.
  guard      the part's pitch span (95th minus 5th percentile of its pitches) over the start model's 10th
             percentile for that instrument at that stop (part_stats.json), at most 1. One repeated pitch fits
             77-98% of the ranges the generator draws for an instrument, five semitones 68-91%.
  MISS_COST  1: a missing instrument scores like a part with every note out of its range that every other range
             would have allowed, the worst a playing instrument can get. Under requested minus chance alone it
             would score 0, like ignoring the prompt, and better than playing out of range: dropping the
             instrument would be the free way out of the penalties. This term is not neutral: it pays a
             prompt-blind model for playing the instruments its caption names before each stop, which is what
             the benchmark's instrument score asks.
info["range_parts"] has one row per restricted instrument; info["part_guard"] the guards in the same order.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "v0"))
import reward as R  # noqa: E402

AMT_TIME_LIMIT_S = 99.0
PITCHED_MIN = 0.25
FAMILIES = ("key", "range", "polyphony", "intervals")
GUARDS = {"key": ("variety",), "range": ("variety", "span"), "polyphony": ("fill", "length"),
          "intervals": ("fill", "length", "variety")}
SPAN_FLOOR = 10.0            # semitones: half of prompts.RANGE_WIDTH's minimum, the same for every prompt
MISS_COST = float(os.environ.get("MIDI_RL_MISS_COST", "1.0"))    # v3 range: a restricted instrument that does not play
_STATS = None
_PART_STATS = None


def base_stats():
    global _STATS
    if _STATS is None:
        _STATS = json.loads((HERE / "base_stats.json").read_text())
    return _STATS


def part_span_floor(inst, stop=None):
    """The v3 range guard's floor for one instrument's part: the start model's 10th percentile of a part's pitch
    span at that stop (part_stats.json, written by part_stats.py); None = whole samples."""
    global _PART_STATS
    if _PART_STATS is None:
        _PART_STATS = json.loads((HERE / "part_stats.json").read_text())
    key = "full" if stop is None else f"{stop:g}"
    assert key in _PART_STATS["span_floor"], f"no part span floors for a stop at {key} s: add it to part_stats.STOPS"
    return _PART_STATS["span_floor"][key][inst]


def range_part_rows(parts, v, stop=None):
    """Benchmark v3's range, per restricted instrument: the benchmark's own verdict (reward.check_range_instrument),
    whether it plays, its pitch span and its guard. An instrument that does not play has guard 1: there is no
    narrow part to dock, and the reward charges it as missing."""
    rows = []
    for p in v["parts"]:
        pitches = [n.pitch for prog in p["programs"] for n in parts.get(prog, ())]
        ok, partial, _ = R.check_range_instrument(parts, p)
        plays = len(pitches) >= R.MIN_INSTRUMENT_NOTES
        span = float(np.percentile(pitches, 95) - np.percentile(pitches, 5)) if plays else 0.0
        rows.append({"instrument": p["instrument"], "kind": p["kind"], "n": len(pitches), "plays": plays,
                     "ok": bool(ok), "partial": float(partial), "span": span,
                     "guard": min(1.0, span / part_span_floor(p["instrument"], stop)) if plays else 1.0})
    return rows


def family(prog):
    return prog // 8                                   # GM family: 0 piano, 3 guitar, 4 bass, 6 strings ...


def note_counts(tokens):
    """(pitched, drum) note tokens, read by token class like reward.parse_tokens."""
    pitched = drums = 0
    for t in tokens:
        if R.NOTE_OFFSET <= t < R.REST:
            if (t - R.NOTE_OFFSET) // 128 == R.DRUMS:
                drums += 1
            else:
                pitched += 1
    return pitched, drums


def texture(notes):
    """Mean notes sounding at the part's onsets, counted like the polyphony check (overlaps < 30 ms ignored)."""
    tq = R.v1.tol_q(1.0)
    onsets = sorted({n.start for n in notes})
    if not onsets:
        return 0.0
    return float(np.mean([len({n.pitch for n in notes if n.start <= t + R.v1.EPS and n.end > t + tq})
                          for t in onsets]))


def floors_for(stop=None):
    """The guard floors: the base model's whole samples, or the same samples cut at `stop` seconds
    (base_stats.json "by_stop"; texture and note length barely change, the pitch-class variety does)."""
    st = base_stats()
    if stop is None:
        return st
    assert f"{stop:g}" in st.get("by_stop", {}), f"no guard floors for a stop at {stop:g} s: add it to base_stats.STOPS"
    return st["by_stop"][f"{stop:g}"]


def fill(parts, limit=None, floors=None):
    """Note-weighted mean over pitched parts of min(1, texture / min(limit, base floor of the family))."""
    floors = (floors or base_stats())["texture_floor"]
    num = den = 0.0
    for prog, notes in parts.items():
        target = floors.get(str(family(prog)), 1.0)
        if limit is not None:
            target = min(target, limit)
        num += len(notes) * min(1.0, texture(notes) / max(target, 1.0))
        den += len(notes)
    return num / den if den else 0.0


def variety(parts):
    """Effective number of pitch classes: exp of the entropy of the pitch-class histogram of the pitched notes."""
    h = np.bincount([n.pitch % 12 for ns in parts.values() for n in ns], minlength=12).astype(float)
    if not h.sum():
        return 0.0
    p = h[h > 0] / h.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def reward(tokens, item, chance=None, fams=None, stop=None):
    """(reward in [0, 1], info dict for logging). chance = {family: {"pass", "partial", "weight"}} switches to
    the requested-minus-chance reward of the module docstring ("weight" is optional, 1 without it).
    stop = the stop time in seconds that `tokens` were cut at (grpo.py --stops): the guards then use the base
    model's floors at that stop.
    fams = the constraint types that count toward the reward (None = all the item's types). The others are
    still checked and logged. An item with none of them scores as if nothing were asked: 0.5 with `chance`,
    0 without (the trainer gives such a prompt no advantage either way)."""
    sc = R.score(tokens, item)
    pitched, drums = note_counts(tokens)
    share = pitched / max(pitched + drums, 1)
    info = {"gate": sc["gate"], "last_onset_s": sc["last_onset_s"], "pitched_share": share,
            "n_notes": sc["n_notes"], "all": sc["all"], "partial": sc["partial"],
            "checks": {f: c[:2] for f, c in sc["checks"].items()}}
    if chance is not None:
        info["chance"] = {f: [chance[f]["pass"], chance[f]["partial"]] for f in item["params"]}
    if not sc["gate"]:
        info["gate_why"] = "benchmark"
    elif sc["last_onset_s"] >= AMT_TIME_LIMIT_S:
        info["gate_why"] = "time_limit"
    elif share < PITCHED_MIN:
        info["gate_why"] = "drums"
    parts = {k: R.window(ns, item.get("window_s")) for k, ns in R.parse_parts(tokens).items()}
    info["n_parts"] = len(parts)
    info["texture"] = (sum(len(ns) * texture(ns) for ns in parts.values()) / max(sum(map(len, parts.values())), 1))
    info["pitch_classes"] = len({n.pitch % 12 for ns in parts.values() for n in ns})
    info["variety"] = variety(parts)
    lens = [n.end - n.start for ns in parts.values() for n in ns]
    info["note_len_s"] = float(np.median(lens)) if lens else 0.0     # shortening every note dodges overlaps
    rv = item["params"].get("range") or {}
    per = "parts" in rv                                  # benchmark v3: one range per named instrument
    if "gate_why" in info:
        info["fill"] = info["len_guard"] = info["var_guard"] = info["span_guard"] = 0.0
        info["guard"] = {fam: 0.0 for fam in item["params"]}
        if per:
            info["part_guard"] = [0.0] * len(rv["parts"])
        return 0.0, info
    limit = item["params"].get("polyphony", {}).get("max")
    st = floors_for(stop)
    f = fill(parts, limit, st)
    g = {"fill": f, "length": min(1.0, info["note_len_s"] / st["note_len_floor"]),
         "variety": min(1.0, info["variety"] / st["variety_floor"])}
    pitches = [n.pitch for ns in parts.values() for n in ns]
    info["span"] = float(np.percentile(pitches, 95) - np.percentile(pitches, 5)) if pitches else 0.0
    g["span"] = min(1.0, info["span"] / SPAN_FLOOR)
    info["fill"], info["len_guard"], info["var_guard"], info["span_guard"] = f, g["length"], g["variety"], g["span"]
    info["guard"] = {fam: float(np.prod([g[x] for x in GUARDS[fam] if not (x == "length" and limit == 1)]))
                     for fam in item["params"]}
    rows = None
    if per:                                              # each restricted instrument has its own guard
        rows = info["range_parts"] = range_part_rows(parts, rv, stop)
        info["part_guard"] = [r["guard"] for r in rows]
        played = [r["guard"] for r in rows if r["plays"]]
        info["guard"]["range"] = float(np.mean(played)) if played else 1.0
    s = {}
    for fam, (ok, part) in info["checks"].items():
        if chance is None:
            s[fam] = 0.5 * part + 0.5 * float(ok) * (f if fam in ("polyphony", "intervals") else 1.0)
        elif fam == "range" and rows is not None and chance[fam].get("parts"):
            for r, c in zip(rows, chance[fam]["parts"]):
                assert r["plays"] == c["plays"] and abs(r["partial"] - c["partial"]) < 1e-9, (r, c)
                r["chance_partial"], r["fit"] = c["chance_partial"], c["fit"]
            s[fam] = float(np.mean([0.5 * (r["partial"] - r["chance_partial"]) + 0.5 * r["guard"] * (float(r["ok"]) - r["fit"])
                                    if r["plays"] else -MISS_COST for r in rows]))
        else:
            guard = info["guard"][fam]
            s[fam] = chance[fam].get("weight", 1.0) * (
                0.5 * (part - chance[fam]["partial"]) + 0.5 * guard * (float(ok) - chance[fam]["pass"]))
    info["s"] = s
    counted = [x for fam, x in s.items() if fams is None or fam in fams]
    r = float(np.mean(counted)) if counted else 0.0
    return (r if chance is None else 0.5 + 0.5 * r), info


def caption_families(cap):
    """GM families of the pitched instruments a caption names. MidiCaps names the first distinct
    programs of instrument_numbers_sorted (most prominent first; 128 = drums)."""
    names, progs = cap.get("instrument_summary") or [], cap.get("instrument_numbers_sorted") or []
    named = list(dict.fromkeys(progs))[: len(names)]
    return {family(p) for p in named if p != R.DRUMS}


def instrument_recall(tokens, cap):
    """Share of the caption's named pitched families that play at least 8 notes (a monitor, not rewarded)."""
    want = caption_families(cap)
    if not want:
        return None
    have = {family(k) for k, ns in R.parse_parts(tokens).items() if len(ns) >= 8}
    return len(want & have) / len(want)
