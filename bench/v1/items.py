"""Sample v1 benchmark items, render prompts, and prove each item feasible.

  python bench/v1/items.py [--per-k 40] [--seed 0] [--out bench/v1/items.jsonl]

Each item gets two prompts that differ only in whether they state the bar
count ("with_bars" / "no_bars"). Generation is cut at n_bars either way.

Feasibility: for every item we build a witness (an explicit note list) and
run the real checker on it. Items whose witness fails are resampled, so a
sampler bug or an impossible combination cannot reach the benchmark.
"""

import argparse
import itertools
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from vocab import (BAR_Q, BPM, DUR_TYPES, DUR_WORDS, INTERVAL_CANDIDATES, INTERVAL_NAMES, KEYS,  # noqa: E402
                   SHARP_NAMES, FLAT_NAMES, key_uses_flats, parse_pc, parse_pitch, pitch_name, scale_pcs,
                   spelled_scale)
import check  # noqa: E402

FAMILIES = ["key", "range", "target", "rhythm", "polyphony", "intervals"]
N_BARS = [4, 8]
RANGE_LOW = (33, 48)          # A1 .. C3
RANGE_WIDTH = (20, 35)        # semitones
TARGET_PERIODS = [2, 4]
RHYTHM_ALLOWED_N = (3, 5)
RHYTHM_BANNED_N = (1, 3)
POLYPHONY_MAX = (1, 8)
INTERVALS_N = (1, 2)


# --- sampling -------------------------------------------------------------

def sample_params(fams, n_bars, rng):
    p = {}
    flats = rng.random() < 0.5
    if "key" in fams:
        tonic, mode = rng.choice(KEYS)
        p["key"] = {"tonic": tonic, "mode": mode}
        flats = key_uses_flats(tonic, mode)
    if "range" in fams:
        lo = rng.randint(*RANGE_LOW)
        hi = lo + rng.randint(*RANGE_WIDTH)
        p["range"] = {"low": pitch_name(lo, flats), "high": pitch_name(hi, flats)}
    if "target" in fams:
        if "key" in p:
            names = spelled_scale(p["key"]["tonic"], p["key"]["mode"])
            name = rng.choice(names)
        else:
            name = rng.choice(FLAT_NAMES if flats else SHARP_NAMES)
        p["target"] = {"note": name, "pc": parse_pc(name), "period": rng.choice(TARGET_PERIODS)}
    if "rhythm" in fams:
        # a value longer than the cut window can never appear untruncated, so it is left out
        tags = [t for t, q in DUR_TYPES.items() if q <= n_bars * BAR_Q]
        if rng.random() < 0.5:
            while True:  # an allowed set needs at least one value that fits inside a bar
                chosen = rng.sample(tags, rng.randint(*RHYTHM_ALLOWED_N))
                if any(DUR_TYPES[t] <= BAR_Q for t in chosen):
                    break
            p["rhythm"] = {"mode": "allowed", "types": sorted(chosen, key=DUR_TYPES.get)}
        else:
            chosen = rng.sample(tags, rng.randint(*RHYTHM_BANNED_N))
            p["rhythm"] = {"mode": "banned", "types": sorted(chosen, key=DUR_TYPES.get)}
    if "polyphony" in fams:
        p["polyphony"] = {"max": rng.randint(*POLYPHONY_MAX)}
    if "intervals" in fams:
        p["intervals"] = {"semitones": sorted(rng.sample(INTERVAL_CANDIDATES, rng.randint(*INTERVALS_N)))}
    return p


def sample_families(k, rng):
    while True:
        fams = sorted(rng.sample(FAMILIES, k), key=FAMILIES.index)
        yield fams


# --- prompt rendering -----------------------------------------------------

def join(words, conj="and"):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + f" {conj} " + words[-1]


def ordinal_period(period):
    return "every second bar" if period == 2 else "every fourth bar"


def sentence(f, v, rng):
    if f == "key":
        return rng.choice([f"in the key of {v['tonic']} {v['mode']}", f"in {v['tonic']} {v['mode']}",
                           f"written in {v['tonic']} {v['mode']}, using only notes of that scale"])
    if f == "range":
        return rng.choice([f"every note lies between {v['low']} and {v['high']}",
                           f"all notes stay within the range {v['low']} to {v['high']}",
                           f"nothing goes below {v['low']} or above {v['high']}"])
    if f == "target":
        return rng.choice([f"{ordinal_period(v['period'])} ends on {v['note']}",
                           f"the last note (or chord) of {ordinal_period(v['period'])} contains {v['note']}",
                           f"it lands on {v['note']} at the end of {ordinal_period(v['period'])}"])
    if f == "rhythm":
        words = [DUR_WORDS[t][1] for t in v["types"]]
        if v["mode"] == "allowed":
            return rng.choice([f"it uses only {join(words)}", f"every note is one of: {join(words, 'or')}",
                               f"the only note values are {join(words)}"])
        return rng.choice([f"it never uses {join(words, 'or')}", f"there are no {join(words, 'or')}",
                           f"it avoids {join(words)}"])
    if f == "polyphony":
        m = v["max"]
        if m == 1:
            return rng.choice(["it is monophonic, one note at a time", "a single line with no chords"])
        return rng.choice([f"no more than {m} notes sound at once", f"at most {m} simultaneous notes",
                           f"chords of up to {m} notes"])
    if f == "intervals":
        names = [rng.choice(INTERVAL_NAMES[s]) for s in v["semitones"]]
        return rng.choice([f"no two notes {join([str(s) for s in v['semitones']], 'or')} semitones apart sound together",
                           f"it never sounds {join(names, 'or')} as a simultaneous interval",
                           f"avoid {join(names)} between notes played at the same time"])
    raise KeyError(f)


def render(params, n_bars, with_bars, rng):
    head = f"A solo piano piece in 4/4 time at {BPM} BPM"
    if with_bars:
        head += f", {n_bars} bars long"
    parts = [sentence(f, v, rng) for f, v in params.items()]
    rng.shuffle(parts)
    return head + (", " + "; ".join(parts) if parts else "") + "."


# --- feasibility witness --------------------------------------------------

def witness(params, n_bars):
    """Explicit monophonic notes meant to satisfy every constraint, or None."""
    if "rhythm" in params:
        r = params["rhythm"]
        pool = r["types"] if r["mode"] == "allowed" else [t for t in DUR_TYPES if t not in r["types"]]
    else:
        pool = list(DUR_TYPES)
    fits = [t for t in pool if DUR_TYPES[t] <= BAR_Q]
    if not fits:
        return None
    d = DUR_TYPES[min(fits, key=lambda t: abs(math.log(DUR_TYPES[t])))]   # closest to a quarter note
    pcs = set(scale_pcs(**params["key"])) if "key" in params else set(range(12))
    lo, hi = (parse_pitch(params["range"]["low"]), parse_pitch(params["range"]["high"])) if "range" in params else (48, 72)
    pool_p = [p for p in range(lo, hi + 1) if p % 12 in pcs]
    if not pool_p:
        return None
    target = params.get("target")
    walk = itertools.cycle(pool_p[: 8] + pool_p[1: 7][::-1])
    notes = []
    for bar in range(n_bars):
        b0 = bar * BAR_Q
        k = max(1, int((BAR_Q + 1e-9) // d))
        for j in range(k):
            pitch = next(walk)
            if target and j == k - 1 and (bar + 1) % target["period"] == 0:
                cand = [p for p in pool_p if p % 12 == target["pc"]]
                if not cand:
                    return None
                pitch = cand[0]
            notes.append(check.Note(b0 + j * d, b0 + (j + 1) * d, pitch))
    return notes


def feasible(item):
    notes = witness(item["params"], item["n_bars"])
    if notes is None:
        return False
    res = check.score_notes(check.crop(notes, item["n_bars"]), item)
    return res is not None and all(ok for ok, _, _ in res.values())


def build(per_k, seed):
    rng = random.Random(seed)
    items, rejected = [], 0
    for k in range(1, len(FAMILIES) + 1):
        made = 0
        fams_iter = sample_families(k, rng)
        while made < per_k:
            fams = next(fams_iter)
            n_bars = rng.choice(N_BARS)
            params = sample_params(fams, n_bars, rng)
            if params.get("polyphony", {}).get("max") == 1 and "intervals" in params:
                continue   # banned intervals would be vacuous
            item = {"id": f"v1_{len(items):04d}", "k": k, "families": fams, "params": params, "n_bars": n_bars}
            if not feasible(item):
                rejected += 1
                continue
            prng = random.Random(f"{seed}-{item['id']}")
            item["prompts"] = {"with_bars": render(params, item["n_bars"], True, prng),
                               "no_bars": render(params, item["n_bars"], False, random.Random(f"{seed}-{item['id']}"))}
            items.append(item)
            made += 1
    return items, rejected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(Path(__file__).parent / "items.jsonl"))
    a = ap.parse_args()
    items, rejected = build(a.per_k, a.seed)
    with open(a.out, "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it) + "\n")
    print(f"wrote {len(items)} items ({rejected} rejected as infeasible) to {a.out}")


if __name__ == "__main__":
    main()
