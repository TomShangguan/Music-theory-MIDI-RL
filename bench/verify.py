"""MIDI-native verifiers for the MusicConstraintBench-style items.

The paper verifies monophonic ABC with explicit bars. MIDI-LLM emits
unquantized, possibly polyphonic MIDI with no time signature or bar lines,
so this adaptation:
  - estimates a beat grid per output (period and phase that best align the
    onsets to a 16th-note grid; among 2x-related candidates, the one closest
    to the prompted 120 BPM), with bars of 4 beats from the first onset;
  - checks melodic families (final, rhythm, leap, structure) on the skyline
    melody (highest note per onset); key and range use every pitched note;
  - does not score meter (no time signature exists in the output).

Two scorings:
  raw     - the output as generated
  cropped - when length or structure is requested, the output is first cut
            to the requested number of bars (16 for structure); length then
            passes trivially and is reported as such. This shows how much of
            the failure is just "the model has no way to stop".
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pretty_midi
from music21 import key as m21key, note as m21note, pitch as m21pitch, stream as m21stream

ONSET_TOL = 0.03          # seconds; onsets this close form one onset group
GRID_TOL = 0.025          # seconds; tolerance for an onset to sit on the grid
DUR_TOL = 0.15            # relative tolerance for an IOI to match a duration
REST_BEATS = 0.25         # a silent gap longer than this (in beats) is a rest
BAR_TOL = 0.25            # bars; tolerance on total length


def pitched_notes(pm):
    return sorted((n for i in pm.instruments if not i.is_drum for n in i.notes), key=lambda n: (n.start, -n.pitch))


def onset_groups(notes):
    groups = []
    for n in notes:
        if groups and n.start - groups[-1][0].start <= ONSET_TOL:
            groups[-1].append(n)
        else:
            groups.append([n])
    return groups


def skyline(groups):
    """Highest note of each onset group, clipped at the next melody onset."""
    mel = []
    for i, g in enumerate(groups):
        top = max(g, key=lambda n: n.pitch)
        end = top.end if i + 1 == len(groups) else min(top.end, groups[i + 1][0].start)
        mel.append((top.start, end, top.pitch))
    return mel


def estimate_beat(onsets):
    """Return (beat_period_s, phase_s) of the best-aligned 16th-note grid."""
    onsets = np.asarray(onsets)
    phase = onsets[0]
    rel = onsets - phase
    best = (-1.0, 0.5)
    for period in np.arange(0.25, 1.5, 0.002):
        step = period / 4
        dev = np.abs(rel / step - np.round(rel / step)) * step
        hit = np.mean(dev <= GRID_TOL)
        chance = min(1.0, 2 * GRID_TOL / step)
        score = (hit - chance) / (1 - chance + 1e-9)
        if score > best[0] + 1e-6:
            best = (score, period)
    period = best[1]
    # Resolve the 2x ambiguity toward the prompted tempo (0.5 s per beat).
    cands = [period * 2 ** k for k in range(-2, 3)]
    period = min(cands, key=lambda p: abs(math.log(p / 0.5)))
    return period, phase, best[0]


def analyse(path):
    pm = pretty_midi.PrettyMIDI(str(path))
    notes = pitched_notes(pm)
    if len(notes) < 8:
        return None
    groups = onset_groups(notes)
    beat, phase, grid_fit = estimate_beat([g[0].start for g in groups])
    return {"notes": notes, "groups": groups, "mel": skyline(groups), "beat": beat,
            "phase": phase, "grid_fit": grid_fit, "bpm": 60 / beat,
            "poly_frac": float(np.mean([len(g) > 1 for g in groups]))}


def crop(a, bars):
    """Keep only material starting within the first `bars` bars."""
    limit = a["phase"] + bars * 4 * a["beat"]
    notes = [n for n in a["notes"] if n.start < limit - 1e-6]
    if len(notes) < 8:
        return None
    groups = onset_groups(notes)
    mel = [(s, min(e, limit), p) for s, e, p in skyline(groups)]
    return {**a, "notes": notes, "groups": groups, "mel": mel, "cropped_to": bars}


def n_bars(a):
    end = max(e for _, e, _ in a["mel"])
    return (end - a["phase"]) / (4 * a["beat"])


# --- family checks: each returns (passed: bool, detail) -------------------

def check_key(a, v):
    s = m21stream.Stream()
    for n in a["notes"]:
        x = m21note.Note(n.pitch)
        x.quarterLength = max(0.25, round((n.end - n.start) / a["beat"] * 4) / 4)
        s.append(x)
    k = s.analyze("aarden")
    want = m21key.Key(v[0], v[1])
    got = (k.tonic.pitchClass, k.mode)
    ok = got == (want.tonic.pitchClass, want.mode) or got == (want.relative.tonic.pitchClass, want.relative.mode)
    return ok, f"{k.tonic.name} {k.mode}"


def check_range(a, v):
    lo, hi = m21pitch.Pitch(v[0]).midi, m21pitch.Pitch(v[1]).midi
    ps = [n.pitch for n in a["notes"]]
    return lo <= min(ps) and max(ps) <= hi, f"{min(ps)}-{max(ps)} vs {lo}-{hi}"


def check_final(a, v):
    want = m21pitch.Pitch(v).pitchClass
    last = a["mel"][-1]
    # Lenient: any note of the final onset group may carry the pitch class.
    last_group = [n for n in a["notes"] if abs(n.start - last[0]) <= ONSET_TOL]
    return any(n.pitch % 12 == want for n in last_group), m21pitch.Pitch(last[2]).name


def check_rhythm(a, v):
    mel, beat = a["mel"], a["beat"]
    bad = 0
    for i, (s, e, _) in enumerate(mel):
        ioi = ((mel[i + 1][0] if i + 1 < len(mel) else e) - s) / beat
        sounding = (e - s) / beat
        if not any(abs(ioi - d) <= DUR_TOL * d for d in v) or ioi - sounding > REST_BEATS:
            bad += 1
    return bad == 0, f"{1 - bad / len(mel):.2f} of notes admissible"


def check_leap(a, v):
    ps = [p for _, _, p in a["mel"]]
    m = max(abs(x - y) for x, y in zip(ps, ps[1:]))
    return m <= v, f"max leap {m}"


def check_length(a, v):
    if a.get("cropped_to"):
        return True, "cropped (trivial)"
    b = n_bars(a)
    return abs(b - v) <= BAR_TOL, f"{b:.1f} bars"


FORM_PAIRS = {"AABA": ([(0, 1), (0, 3)], [(0, 2)]),
              "AABB": ([(0, 1), (2, 3)], [(0, 2)]),
              "ABAB": ([(0, 2), (1, 3)], [(0, 1)])}


def check_structure(a, v):
    ok_len, _ = check_length(a, 16)
    beat, phase = a["beat"], a["phase"]
    bars = defaultdict(list)
    for s, e, p in a["mel"]:
        pos = (s - phase) / beat
        b = int(pos // 4)
        if b < 16:
            bars[b].append((round((pos - 4 * b) * 4), p, round((e - s) / beat * 4)))
    units = [[tuple(bars[4 * u + m]) for m in range(4)] for u in range(4)]
    eq, diff = FORM_PAIRS[v]
    match = np.mean([units[x][m] == units[y][m] for x, y in eq for m in range(4)])
    contrast = all(units[x] != units[y] for x, y in diff)
    return bool(ok_len and match == 1.0 and contrast), f"repeat-match {match:.2f}, contrast {contrast}, len_ok {ok_len}"


CHECKS = {"key": check_key, "range": check_range, "final": check_final, "rhythm": check_rhythm,
          "leap": check_leap, "length": check_length, "structure": check_structure}


def score(a, params, cropped):
    if a is None:
        return None
    if cropped:
        if "structure" in params:
            a = crop(a, 16)
        elif "length" in params:
            a = crop(a, params["length"])
        if a is None:
            return None
    return {f: CHECKS[f](a, v) for f, v in params.items()}


def main():
    root = Path(__file__).parent
    out_dir = root / "outputs"
    items = [json.loads(l) for l in open(root / "items.jsonl", encoding="utf-8")]
    control = sorted(out_dir.glob("control_*_s*.mid"))
    cache = {}

    def get(path):
        if path not in cache:
            try:
                cache[path] = analyse(path) if path.exists() else None
            except Exception:
                cache[path] = None
        return cache[path]

    rows = []
    for it in items:
        samples = sorted(out_dir.glob(f"{it['id']}_s*.tokens.json"))
        for sp in samples:
            mid = Path(str(sp).replace(".tokens.json", ".mid"))
            a = get(mid)
            for mode in ("raw", "cropped"):
                res = score(a, it["params"], mode == "cropped")
                rows.append({"id": it["id"], "style": it["style"], "split": it["split"], "k": it["k"],
                             "families": it["families"], "sample": sp.name, "mode": mode,
                             "gate": res is not None,
                             "checks": {f: [bool(ok), d] for f, (ok, d) in res.items()} if res else {},
                             "all": bool(res) and all(ok for ok, _ in res.values()),
                             "bpm": a["bpm"] if a else None, "grid_fit": a["grid_fit"] if a else None,
                             "poly_frac": a["poly_frac"] if a else None})
        # Chance rate: the same constraints checked on unconstrained control outputs.
        for cp in control:
            res = score(get(cp), it["params"], False)
            rows.append({"id": it["id"], "style": it["style"] + "_control", "split": it["split"], "k": it["k"],
                         "families": it["families"], "sample": cp.name, "mode": "raw",
                         "gate": res is not None,
                         "checks": {f: [bool(ok), d] for f, (ok, d) in res.items()} if res else {},
                         "all": bool(res) and all(ok for ok, _ in res.values())})
    (root / "results.json").write_text(json.dumps(rows, indent=1))
    print(f"scored {len(rows)} rows -> {root / 'results.json'}")


if __name__ == "__main__":
    main()
