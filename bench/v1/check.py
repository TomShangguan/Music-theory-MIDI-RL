"""Checker for the v1 constraint benchmark. See SPEC.md for the rules.

Each check returns (passed, graded_score in [0, 1], detail string).

  python bench/v1/check.py ITEM_ID FILE.mid [--items bench/v1/items.jsonl]
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from vocab import BAR_Q, BEAT_S, matching_durations, parse_pitch, scale_pcs  # noqa: E402

OVERLAP_TOL_S = 0.030   # overlaps shorter than this are not "sounding together" (~1/64 note at 120 BPM)
EPS = 1e-6


@dataclass
class Note:
    start: float   # quarter notes from the grid origin
    end: float
    pitch: int
    truncated: bool = False


@dataclass
class Grid:
    beat_s: float = BEAT_S   # seconds per quarter note
    origin_s: float = 0.0    # time of the first barline


def load_notes(path, grid=None):
    """Pitched notes from a MIDI file, in quarter notes on the grid, exact duplicates removed."""
    import pretty_midi
    grid = grid or Grid()
    pm = pretty_midi.PrettyMIDI(str(path))
    seen, notes = set(), []
    for inst in pm.instruments:
        if inst.is_drum:
            continue
        for n in inst.notes:
            k = (round(n.start, 4), n.pitch)
            if k in seen or n.end <= n.start:
                continue
            seen.add(k)
            notes.append(Note((n.start - grid.origin_s) / grid.beat_s, (n.end - grid.origin_s) / grid.beat_s, n.pitch))
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def estimated_grid(path):
    """Beat grid fitted to the output (same estimator as bench/verify.py), for diagnostics."""
    import pretty_midi
    sys.path.insert(0, str(Path(__file__).parents[1]))
    import verify
    pm = pretty_midi.PrettyMIDI(str(path))
    groups = verify.onset_groups(verify.pitched_notes(pm))
    if len(groups) < 2:
        return Grid()
    beat, phase, _ = verify.estimate_beat([g[0].start for g in groups])
    return Grid(beat, phase)


def crop(notes, n_bars):
    """The external cut: drop notes starting at or after bar n_bars, clip the ones that cross it."""
    limit = n_bars * BAR_Q
    out = []
    for n in notes:
        if n.start < -EPS or n.start >= limit - EPS:
            continue
        if n.end > limit + EPS:
            out.append(Note(n.start, limit, n.pitch, truncated=True))
        else:
            out.append(Note(n.start, n.end, n.pitch, n.truncated))
    return out


def tol_q(beat_s):
    return OVERLAP_TOL_S / beat_s


# --- checks ---------------------------------------------------------------

def check_key(notes, v, **_):
    pcs = set(scale_pcs(v["tonic"], v["mode"]))
    bad = [n for n in notes if n.pitch % 12 not in pcs]
    return not bad, 1 - len(bad) / len(notes), f"{len(bad)}/{len(notes)} notes outside the scale"


def check_range(notes, v, **_):
    lo, hi = parse_pitch(v["low"]), parse_pitch(v["high"])
    bad = [n for n in notes if not lo <= n.pitch <= hi]
    ps = [n.pitch for n in notes]
    return not bad, 1 - len(bad) / len(notes), f"{len(bad)} out of range; used {min(ps)}-{max(ps)} vs {lo}-{hi}"


def final_sonority(notes, bar, tq):
    """Pitches sounding at the last onset in the bar (or at the barline if the bar has no onset)."""
    b0, b1 = bar * BAR_Q, (bar + 1) * BAR_Q
    onsets = [n.start for n in notes if b0 - EPS <= n.start < b1 - EPS]
    t = max(onsets) if onsets else b1 - tq
    return sorted({n.pitch for n in notes if n.start <= t + EPS and n.end > t + EPS})


def check_target(notes, v, n_bars, beat_s, **_):
    pc, period = v["pc"], v["period"]
    bars = list(range(period - 1, n_bars, period))
    hits, detail = 0, []
    for b in bars:
        s = final_sonority(notes, b, tol_q(beat_s))
        ok = any(p % 12 == pc for p in s)
        hits += ok
        detail.append(f"bar {b + 1}: {s}{'' if ok else ' x'}")
    return hits == len(bars), hits / len(bars), "; ".join(detail)


def check_rhythm(notes, v, beat_s, **_):
    tags = set(v["types"])
    judged = [n for n in notes if not n.truncated]
    if not judged:
        return True, 1.0, "no untruncated notes"
    bad = 0
    for n in judged:
        m = matching_durations(n.end - n.start, beat_s)   # ambiguous lengths get the benefit of the doubt
        if v["mode"] == "allowed":
            bad += not (m & tags)
        else:
            bad += bool(m) and m <= tags
    return bad == 0, 1 - bad / len(judged), f"{bad}/{len(judged)} notes with a {'non-allowed' if v['mode'] == 'allowed' else 'banned'} duration"


def check_polyphony(notes, v, beat_s, **_):
    tq = tol_q(beat_s)
    counts = []
    for t in sorted({n.start for n in notes}):
        counts.append(len({n.pitch for n in notes if n.start <= t + EPS and n.end > t + tq}))
    over = sum(c > v["max"] for c in counts)
    return over == 0, 1 - over / len(counts), f"max {max(counts)} sounding vs limit {v['max']}"


def check_intervals(notes, v, beat_s, **_):
    tq, banned = tol_q(beat_s), set(v["semitones"])
    pairs = bad = 0
    found = set()
    for i, a in enumerate(notes):
        for b in notes[i + 1:]:
            if b.start >= a.end - tq:
                break  # sorted by start: no later note overlaps a
            if min(a.end, b.end) - max(a.start, b.start) <= tq or a.pitch == b.pitch:
                continue
            pairs += 1
            d = abs(a.pitch - b.pitch)
            if d in banned:
                bad += 1
                found.add(d)
    if not pairs:
        return True, 1.0, "no simultaneous notes"
    return bad == 0, 1 - bad / pairs, f"{bad}/{pairs} simultaneous pairs at banned distances {sorted(found)}"


CHECKS = {"key": check_key, "range": check_range, "target": check_target, "rhythm": check_rhythm,
          "polyphony": check_polyphony, "intervals": check_intervals}


def score_notes(notes, item, beat_s=BEAT_S):
    """Score already-cropped notes against an item. Returns {family: (ok, grade, detail)} or None if gated."""
    n_bars = item["n_bars"]
    if len(notes) < n_bars:
        return None   # gate: fewer notes than bars
    return {f: CHECKS[f](notes, v, n_bars=n_bars, beat_s=beat_s) for f, v in item["params"].items()}


def score_file(path, item, grid="fixed"):
    g = estimated_grid(path) if grid == "estimated" else Grid()
    notes = crop(load_notes(path, g), item["n_bars"])
    res = score_notes(notes, item, g.beat_s)
    reached = bool(notes) and bool(max(n.end for n in notes) >= item["n_bars"] * BAR_Q - BAR_Q)
    return {"gate": res is not None, "reached_last_bar": reached,
            "checks": {f: list(r) for f, r in res.items()} if res else {},
            "all": bool(res) and all(r[0] for r in res.values()),
            "grade": float(sum(r[1] for r in res.values()) / len(res)) if res else 0.0}


def load_items(path):
    return {it["id"]: it for it in map(json.loads, open(path, encoding="utf-8")) if it}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("item_id")
    ap.add_argument("midi")
    ap.add_argument("--items", default=str(Path(__file__).parent / "items.jsonl"))
    ap.add_argument("--grid", choices=["fixed", "estimated"], default="fixed")
    a = ap.parse_args()
    print(json.dumps(score_file(a.midi, load_items(a.items)[a.item_id], a.grid), indent=1))
