"""Benchmark v0 checker / RL reward. Scores AMT token output against an item.

  python bench/v0/reward.py score --outputs OUT.jsonl [--items bench/v0/main.jsonl]
                                  [--baseline BASE_OUT.jsonl] [--json RESULTS.json]

Rules
  - Notes are read straight from the AMT tokens (not from a .mid file: AMT's MIDI
    writer drops repeated same-pitch notes that touch). Drums are ignored.
  - Generation follows MIDI-LLM's own rule: a fixed max_tokens (2046) and no time
    stop. Every note of the sample is scored (window_s None, the default). With a
    number in an item's window_s, only notes starting before it count, notes crossing
    it are clipped, and the sample must reach MIN_REACH_S. No tempo is assumed anywhere.
  - Gate: at least MIN_NOTES pitched notes scored, and no onset with more than
    MAX_ONSET_EVENTS events (MIDI-LLM's own validity check, which drops such samples;
    here they fail instead). With a window, some note must also start at or after
    MIN_REACH_S. A gated output fails every constraint with score 0, so near-silence
    cannot pass the polyphony or interval checks.
  - key: every pitched note in the scale (natural minor; relative and enharmonic
    keys are the same set). range: every note inside [low, high]. polyphony with
    "scope": "instrument" (the main set since 2026-11-17): within each instrument, at
    no onset of that instrument do more than max of its notes sound, like a synth per
    track with max voices; other instruments and drums do not count. polyphony without
    a scope (older item files): at no onset do more than max distinct pitches sound
    across all instruments together. Both ignore overlaps under 30 ms. intervals:
    no two notes overlapping by more than 30 ms are a banned exact semitone distance.
    Each check also returns a partial score in [0, 1] (share of notes / onsets /
    pairs that comply), meant for a graded RL reward.

Outputs file: jsonl with "id", "tokens" (AMT ids, i.e. without the Llama vocab
offset) and optionally "sample". Several samples per id give pass@k.
Baseline outputs: caption-only generations with id "cap_<caption_id>"; each is
scored against every item that uses that caption.
"""

import argparse
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "v1"))
import check as v1  # noqa: E402  (key / range / polyphony / interval checks, tested in v1)
sys.path.insert(0, str(HERE))
from prompts import COMBOS  # noqa: E402

WINDOW_S = None          # seconds scored; None = whole sample
MIN_NOTES = 16
MIN_REACH_S = 12.0       # only with a window
MAX_ONSET_EVENTS = 64    # MIDI-LLM's has_excessive_notes_at_any_time threshold
TIME_OFFSET, DUR_OFFSET, NOTE_OFFSET, REST = 0, 10000, 11000, 27512
DRUMS = 128
CHECKS = {"key": v1.check_key, "range": v1.check_range,
          "polyphony": v1.check_polyphony, "intervals": v1.check_intervals}


def parse_tokens(tokens):
    """(pitched notes in seconds, last onset of any note, malformed tokens skipped).

    Walks the sequence by token class instead of assuming every third token starts a
    triple, so one stray token costs that token rather than shifting every later note.
    REST events (time, dur 0, REST) are valid AMT padding for gaps: skipped, not counted
    as malformed, and they do not count as music reaching that time.
    """
    notes, seen, last, bad = [], set(), 0.0, 0
    i = 0
    while i + 3 <= len(tokens):
        t, d, nt = tokens[i:i + 3]
        if not (TIME_OFFSET <= t < DUR_OFFSET and DUR_OFFSET <= d < NOTE_OFFSET and NOTE_OFFSET <= nt <= REST):
            bad += 1
            i += 1
            continue
        i += 3
        if nt == REST:
            continue
        start = (t - TIME_OFFSET) / 100
        last = max(last, start)
        inst, pitch = divmod(nt - NOTE_OFFSET, 128)
        if inst == DRUMS or (round(start, 2), pitch) in seen:
            continue
        seen.add((round(start, 2), pitch))
        notes.append(v1.Note(start, start + max(d - DUR_OFFSET, 1) / 100, pitch))
    notes.sort(key=lambda x: (x.start, x.pitch))
    return notes, last, bad


def parse_parts(tokens):
    """Pitched notes per instrument, {program: [Note]}, for the per-instrument polyphony check.

    Same token walk as parse_tokens, but a note is dropped as a duplicate only when the same
    instrument already has that pitch at that onset: a unison on two instruments is two notes.
    """
    parts, seen, i = defaultdict(list), set(), 0
    while i + 3 <= len(tokens):
        t, d, nt = tokens[i:i + 3]
        if not (TIME_OFFSET <= t < DUR_OFFSET and DUR_OFFSET <= d < NOTE_OFFSET and NOTE_OFFSET <= nt <= REST):
            i += 1
            continue
        i += 3
        if nt == REST:
            continue
        start = (t - TIME_OFFSET) / 100
        inst, pitch = divmod(nt - NOTE_OFFSET, 128)
        if inst == DRUMS or (inst, round(start, 2), pitch) in seen:
            continue
        seen.add((inst, round(start, 2), pitch))
        parts[inst].append(v1.Note(start, start + max(d - DUR_OFFSET, 1) / 100, pitch))
    for ns in parts.values():
        ns.sort(key=lambda x: (x.start, x.pitch))
    return dict(parts)


def check_polyphony_per_instrument(parts, v, beat_s=1.0):
    """At no onset of an instrument do more than v["max"] of that instrument's notes sound.

    Same counting as v1.check_polyphony (distinct pitches sounding at an onset, overlaps under
    30 ms ignored), applied to each instrument on its own. Partial score: share of
    (instrument, onset) points that comply.
    """
    tq = v1.tol_q(beat_s)
    points = over = 0
    worst, worst_inst = 0, None
    for inst, notes in sorted(parts.items()):
        for t in sorted({n.start for n in notes}):
            c = len({n.pitch for n in notes if n.start <= t + v1.EPS and n.end > t + tq})
            points += 1
            over += c > v["max"]
            if c > worst:
                worst, worst_inst = c, inst
    if not points:
        return True, 1.0, "no pitched notes"
    return over == 0, 1 - over / points, f"max {worst} sounding on program {worst_inst} vs limit {v['max']} per instrument"


MIN_INSTRUMENT_NOTES = 8     # benchmark v3: the instrument a range sentence names must play at least this much


def check_range_instrument(parts, v):
    """Benchmark v3's range (bench/v3): every note of one named instrument inside [low, high].

    v = {"instrument": name, "programs": [GM programs the name stands for], "low": pitch or None,
    "high": pitch or None}. A missing side is open ("stays at or above X" has no high). Other instruments and
    drums do not count. The instrument must play at least MIN_INSTRUMENT_NOTES notes in the scored part, so
    leaving it out is not a pass. Partial score: share of its notes in range (0 when it does not play enough).
    """
    pitches = [n.pitch for prog in v["programs"] for n in parts.get(prog, ())]
    if len(pitches) < MIN_INSTRUMENT_NOTES:
        return False, 0.0, f"{v['instrument']} plays {len(pitches)} notes, under {MIN_INSTRUMENT_NOTES}"
    lo = v1.parse_pitch(v["low"]) if v.get("low") else 0
    hi = v1.parse_pitch(v["high"]) if v.get("high") else 127
    out = sum(not lo <= p <= hi for p in pitches)
    return out == 0, 1 - out / len(pitches), (f"{out} of {len(pitches)} {v['instrument']} notes outside "
                                                f"{v.get('low') or 'any'}..{v.get('high') or 'any'}")


def check_range_instruments(parts, v):
    """Benchmark v3's range value: v = {"parts": [one range per named instrument, as check_range_instrument
    takes]}. Met when every named instrument plays enough and keeps to its own range; instruments without a
    range are free. Partial score: the mean of the instruments' partial scores."""
    res = [check_range_instrument(parts, p) for p in v["parts"]]
    return all(r[0] for r in res), float(np.mean([r[1] for r in res])), "; ".join(r[2] for r in res)


def per_instrument(params):
    """Does an item need the notes per instrument (parse_parts)?"""
    rng = params.get("range", {})
    return params.get("polyphony", {}).get("scope") == "instrument" or "parts" in rng or "instrument" in rng


def run_check(fam, v, notes, parts):
    """One constraint on parsed notes; parts (from parse_parts) is needed for the per-instrument checks."""
    if fam == "polyphony" and v.get("scope") == "instrument":
        return check_polyphony_per_instrument(parts, v)
    if fam == "range" and "parts" in v:
        return check_range_instruments(parts, v)
    if fam == "range" and "instrument" in v:
        return check_range_instrument(parts, v)
    return CHECKS[fam](notes, v, beat_s=1.0)


def parsed(tokens, item):
    """(notes, parts or None, last onset, malformed) for an item, with its window applied."""
    notes, last, bad = parse_tokens(tokens)
    w = item.get("window_s", WINDOW_S)
    parts = {k: window(ns, w) for k, ns in parse_parts(tokens).items()} if per_instrument(item["params"]) else None
    return window(notes, w), parts, last, bad


def max_onset_events(tokens):
    """Most events (any instrument, REST included) sharing one onset tick, as MIDI-LLM's
    has_excessive_notes_at_any_time counts them, but walking by token class like parse_tokens."""
    counts, i = {}, 0
    while i + 3 <= len(tokens):
        t, d, nt = tokens[i:i + 3]
        if TIME_OFFSET <= t < DUR_OFFSET and DUR_OFFSET <= d < NOTE_OFFSET and NOTE_OFFSET <= nt <= REST:
            counts[t] = counts.get(t, 0) + 1
            i += 3
        else:
            i += 1
    return max(counts.values(), default=0)


def stop_index(tokens, stop_s):
    """Where a time stop ends a sample: (index of the first token of the first event that starts at or after
    stop_s seconds, or len(tokens) if none does; events after that index that start before stop_s, i.e. what
    the stop loses to steps back in time). Walks by token class like parse_tokens; a REST counts as an event."""
    lim, i, at, late = round(stop_s * 100), 0, None, 0
    while i + 3 <= len(tokens):
        t, d, nt = tokens[i:i + 3]
        if not (TIME_OFFSET <= t < DUR_OFFSET and DUR_OFFSET <= d < NOTE_OFFSET and NOTE_OFFSET <= nt <= REST):
            i += 1
            continue
        if at is None and t - TIME_OFFSET >= lim:
            at = i
        elif at is not None and t - TIME_OFFSET < lim and nt != REST:
            late += 1
        i += 3
    return (len(tokens) if at is None else at), late


def window(notes, w=WINDOW_S):
    if w is None:
        return notes
    return [v1.Note(x.start, min(x.end, w), x.pitch, x.end > w) for x in notes if x.start < w]


def score(tokens, item):
    """Full result for one output: gate, per-constraint (pass, partial, detail), all-pass, mean partial."""
    notes, parts, last, bad = parsed(tokens, item)
    w = item.get("window_s", WINDOW_S)
    crowd = max_onset_events(tokens)
    gate = len(notes) >= MIN_NOTES and crowd <= MAX_ONSET_EVENTS and (w is None or last >= MIN_REACH_S)
    if gate:
        checks = {f: run_check(f, v, notes, parts) for f, v in item["params"].items()}
        checks = {f: (bool(ok), float(g), d) for f, (ok, g, d) in checks.items()}
    else:
        why = f"gate: {len(notes)} pitched notes scored, last onset {last:.1f}s, {crowd} events at one onset"
        checks = {f: (False, 0.0, why) for f in item["params"]}
    return {"gate": gate, "n_notes": len(notes), "last_onset_s": last, "max_onset_events": crowd, "malformed": bad,
            "checks": checks, "all": all(c[0] for c in checks.values()),
            "partial": float(np.mean([c[1] for c in checks.values()]))}


def reward(tokens, item, graded=False):
    """Scalar reward for RL: all-pass (0/1), or the mean partial score."""
    r = score(tokens, item)
    return r["partial"] if graded else float(r["all"])


# --- benchmark report -------------------------------------------------------

def pass_at_k(n, c, k):
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def load_jsonl(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def report(items, outputs, baseline=None):
    by_id, trunc = defaultdict(list), defaultdict(list)
    for o in outputs:
        by_id[o["id"]].append(o["tokens"])
        trunc[o["id"]].append(o.get("finish_reason") == "length")   # hit max_tokens (always, with no time stop)
    base = defaultdict(list)
    for o in baseline or []:
        base[str(o.get("caption_id", o["id"].removeprefix("cap_")))].append(o["tokens"])

    rows = []
    for it in items:
        samples = by_id.get(it["id"])
        if not samples:
            continue
        res = [score(t, it) for t in samples]
        row = {"id": it["id"], "combo": it["combo"], "k": it["k"], "n": len(res),
               "c": sum(r["all"] for r in res), "gate": np.mean([r["gate"] for r in res]),
               "trunc": np.mean(trunc[it["id"]]),
               "fam": {f: np.mean([r["checks"][f][0] for r in res]) for f in it["families"]},
               "partial": np.mean([r["partial"] for r in res])}
        if baseline is not None and base.get(str(it["caption_id"])):
            row["base"] = np.mean([score(t, it)["all"] for t in base[str(it["caption_id"])]])
        rows.append(row)
    return rows


def summarize(rows):
    n_min = min(r["n"] for r in rows)
    ks = [k for k in (1, 2, 4, 8, 16) if k <= n_min]
    groups = defaultdict(list)
    for r in rows:
        groups["ALL"].append(r)
    for r in sorted(rows, key=lambda r: r["k"]):
        groups[f"k={r['k']} (all combos)"].append(r)
    order = {name: i for i, name in enumerate("+".join(c) for c in COMBOS)}
    for r in sorted(rows, key=lambda r: order.get(r["combo"], 99)):
        groups[r["combo"]].append(r)
    out = {}
    for g, rs in groups.items():
        s = {"items": len(rs), "gate": float(np.mean([r["gate"] for r in rs])),
             "truncated": float(np.mean([r["trunc"] for r in rs])),
             **{f"pass@{k}": float(np.mean([pass_at_k(r["n"], r["c"], k) for r in rs])) for k in ks},
             "partial": float(np.mean([r["partial"] for r in rs]))}
        fams = sorted({f for r in rs for f in r["fam"]})
        s["by_type"] = {f: float(np.mean([r["fam"][f] for r in rs if f in r["fam"]])) for f in fams}
        if any("base" in r for r in rs):
            s["caption_only"] = float(np.mean([r["base"] for r in rs if "base" in r]))
        out[g] = s
    return out, ks


def print_summary(summary, ks):
    cols = [f"pass@{k}" for k in ks]
    has_base = any("caption_only" in s for s in summary.values())
    head = f"{'group':36s} {'items':>6s} {'gate':>6s} {'trunc':>6s} " + " ".join(f"{c:>8s}" for c in cols)
    head += f" {'partial':>8s}" + (f" {'no-text':>8s}" if has_base else "") + "   by type (pass rate)"
    print(head)
    for g, s in summary.items():
        line = (f"{g:36s} {s['items']:6d} {s['gate']:6.2f} {s['truncated']:6.2f} "
                + " ".join(f"{s[c]:8.3f}" for c in cols) + f" {s['partial']:8.3f}")
        if has_base:
            line += f" {s.get('caption_only', float('nan')):8.3f}"
        line += "   " + ", ".join(f"{f} {v:.2f}" for f, v in s["by_type"].items())
        print(line)
    print("\npass@k: share of items where at least one of k samples meets every constraint (unbiased estimator).")
    print("trunc: share of samples that hit max_tokens (finish_reason 'length'). With no time stop that is every"
          " sample; with a 15 s stop, capped samples are scored on the time they cover if they reach 12 s, else gated.")
    if has_base:
        print("no-text: the same constraints scored on caption-only generations (no constraint text in the prompt).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["score"])
    ap.add_argument("--outputs", required=True, nargs="+", help="one or more jsonl files (e.g. shards)")
    ap.add_argument("--items", default=str(HERE / "main.jsonl"))
    ap.add_argument("--baseline")
    ap.add_argument("--json")
    a = ap.parse_args()
    outputs = [o for p in a.outputs for o in load_jsonl(p)]
    rows = report(load_jsonl(a.items), outputs, load_jsonl(a.baseline) if a.baseline else None)
    summary, ks = summarize(rows)
    print_summary(summary, ks)
    if a.json:
        Path(a.json).write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
