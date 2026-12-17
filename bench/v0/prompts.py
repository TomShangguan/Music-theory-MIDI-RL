"""Benchmark v0 prompt generator (also the RL environment's prompt sampler).

  python bench/v0/prompts.py main  --captions CAPTIONS.jsonl [--per-combo 1000] [--seed 0] [--split test]
  python bench/v0/prompts.py baseline --captions CAPTIONS.jsonl

v0 keeps the four constraint types that need no tempo, meter or bar lines:
key, range, polyphony, intervals. Every non-empty combination of them is a
"combo" (15 in total). An item is: one caption (MidiCaps-style, stripped of
key/tempo/meter/chords) + one constraint sentence per type in the combo.
Generated outputs are scored on every note of the sample (WINDOW_S = None), following
MIDI-LLM's own generation rule of a fixed 2,046 tokens with no time stop. A number
in WINDOW_S scores only the notes starting in the first WINDOW_S seconds (see reward.py).

Seeding: item i of a combo depends only on (seed, combo, i) and the caption
pool, so the first 1,000 items of a 5,000-per-combo draw are the same 1,000
items. RL draws with sample_item() and its own rng; the benchmark is one
fixed draw over held-out (test-split) captions. Each constraint type has one
held-out wording, used only when split == "test".

Captions file: jsonl with "caption_id", "stripped" (the text used) and,
optionally, "instruments" (list of instrument names; drums are ignored).
"""

import argparse
import itertools
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "v1"))
from vocab import (INTERVAL_CANDIDATES, INTERVAL_NAMES, KEYS, key_uses_flats,  # noqa: E402
                   parse_pitch, pitch_name, scale_pcs)

FAMILIES = ["key", "range", "polyphony", "intervals"]
COMBOS = [c for k in range(1, 5) for c in itertools.combinations(FAMILIES, k)]
WINDOW_S = None               # seconds scored; None = the whole sample
WITNESS_S = 15.0              # length of the feasibility witness
RANGE_LOW = (33, 48)          # A1 .. C3
RANGE_WIDTH = (20, 35)        # semitones
POLYPHONY_LIMITS = (1, 4, 8)  # per instrument: 1 a single line, 4 triads (plus a voice), 8 larger chords
INTERVALS_N = (1, 2)


def combo_name(fams):
    return "+".join(fams)


# --- captions -------------------------------------------------------------

INSTRUMENT_WORDS = [
    "piano", "organ", "harpsichord", "accordion", "harmonica", "guitar", "bass", "violin", "viola", "cello",
    "strings", "harp", "flute", "piccolo", "recorder", "clarinet", "oboe", "bassoon", "saxophone", "sax",
    "trumpet", "trombone", "horn", "tuba", "brass", "synth", "pad", "choir", "voice", "vocal", "marimba",
    "vibraphone", "xylophone", "celesta", "glockenspiel", "bells", "banjo", "ukulele", "sitar", "timpani",
]
NON_PITCHED = re.compile(r"drum|percussion", re.I)


def n_pitched_instruments(cap):
    """Pitched instruments the caption names (from the dataset field if present, else keywords); at least 1."""
    if cap.get("instruments"):
        return max(1, sum(not NON_PITCHED.search(x) for x in cap["instruments"]))
    words = re.findall(r"[a-z]+", cap["stripped"].lower())
    found = {w.rstrip("s") for w in words if w.rstrip("s") in INSTRUMENT_WORDS or w in INSTRUMENT_WORDS}
    return max(1, len(found))


def load_captions(path):
    caps = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    caps.sort(key=lambda c: str(c["caption_id"]))          # fixed order, so draws are reproducible
    for c in caps:
        c["n_pitched"] = n_pitched_instruments(c)
    return caps


# --- wordings ---------------------------------------------------------------
# The last wording of each type is held out: benchmark (split "test") only.

def tonic_text(tonic, rng):
    if len(tonic) == 1 or rng.random() < 0.5:
        return tonic
    return tonic[0] + ("-sharp" if tonic[1] == "#" else "-flat")


def join(words, conj="or"):
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + f" {conj} " + words[-1]


TEMPLATES = {
    "key": ["The piece is in {key}.", "It is written in the key of {key}.",
            "Use only notes from the {key} scale.", "Keep everything in {key}."],
    "range": ["Every note lies between {lo} and {hi}.", "All notes stay within the range {lo} to {hi}.",
              "Nothing goes below {lo} or above {hi}.", "Keep the pitches between {lo} and {hi}."],
    # polyphony is per instrument (a synth per track with max voices); see reward.py
    "polyphony": ["Each instrument plays at most {m} notes at once.",
                  "No instrument has more than {m} notes sounding at the same time.",
                  "Every instrument is limited to {m} simultaneous notes.",
                  "Per instrument, never more than {m} notes sound together."],
    "polyphony1": ["Each instrument plays one note at a time.",
                   "Every instrument plays a single melodic line with no chords.",
                   "Every instrument is strictly monophonic.",
                   "No instrument ever plays two notes together."],
    "intervals": ["No two notes {n} semitones apart sound together.",
                  "It never sounds {names} as a simultaneous interval.",
                  "Avoid {names} between notes played at the same time.",
                  "Notes that overlap are never {n} semitones apart."],
}


def sentence(fam, v, template, rng):
    if fam == "key":
        return TEMPLATES["key"][template].format(key=f"{tonic_text(v['tonic'], rng)} {v['mode']}")
    if fam == "range":
        return TEMPLATES["range"][template].format(lo=v["low"], hi=v["high"])
    if fam == "polyphony":
        if v["max"] == 1:
            return TEMPLATES["polyphony1"][template]
        return TEMPLATES["polyphony"][template].format(m=v["max"])
    if fam == "intervals":
        names = [rng.choice(INTERVAL_NAMES[s]) for s in v["semitones"]]
        return TEMPLATES["intervals"][template].format(n=join([str(s) for s in v["semitones"]]), names=join(names))
    raise KeyError(fam)


# --- sampling ---------------------------------------------------------------

def sample_params(fams, rng):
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
    if "polyphony" in fams:
        # A limit of 1 gets solo captions (sample_item), where one line has no simultaneous intervals,
        # so it is never paired with banned intervals.
        limits = [m for m in POLYPHONY_LIMITS if m > 1 or "intervals" not in fams]
        p["polyphony"] = {"max": rng.choice(limits), "scope": "instrument"}
    if "intervals" in fams:
        p["intervals"] = {"semitones": sorted(rng.sample(INTERVAL_CANDIDATES, rng.randint(*INTERVALS_N)))}
    return p


def sample_item(fams, captions, rng, split="test"):
    """One item for the given constraint types. A polyphony limit of 1 (just a melody) gets solo captions;
    the per-instrument limits 4 and 8 go with any caption."""
    while True:
        params = sample_params(fams, rng)
        solo = params.get("polyphony", {}).get("max") == 1
        pool = [c for c in captions if c["n_pitched"] <= 1] if solo else captions
        if pool:
            break
    cap = rng.choice(pool)
    n_templates = len(TEMPLATES["key"]) - (1 if split == "train" else 0)
    templates = {f: rng.randrange(n_templates) for f in fams}
    parts = [sentence(f, params[f], templates[f], rng) for f in fams]
    rng.shuffle(parts)
    text = cap["stripped"].strip()
    if text[-1] not in ".!?":
        text += "."
    return {"combo": combo_name(fams), "k": len(fams), "families": list(fams), "params": params,
            "caption_id": cap["caption_id"], "caption": text, "templates": templates,
            "prompt": text + " " + " ".join(parts), "window_s": WINDOW_S}


def build_main(captions, per_combo, seed, split):
    items = []
    for fams in COMBOS:
        name = combo_name(fams)
        for i in range(per_combo):
            it = sample_item(fams, captions, random.Random(f"v0|{seed}|{name}|{i}"), split)
            items.append({"id": f"v0_{name}_{i:05d}", **it})
    return items


# --- feasibility witness ----------------------------------------------------

def witness(params, step=0.5):
    """A monophonic line of `step`-second notes over WITNESS_S seconds that satisfies every constraint."""
    pcs = set(scale_pcs(**params["key"])) if "key" in params else set(range(12))
    lo, hi = ((parse_pitch(params["range"]["low"]), parse_pitch(params["range"]["high"]))
              if "range" in params else (48, 72))
    pool = [p for p in range(lo, hi + 1) if p % 12 in pcs]
    walk = itertools.cycle(pool[:8] + pool[1:7][::-1])
    n = int(WITNESS_S / step)
    return [(round(i * step, 2), round((i + 1) * step, 2), next(walk)) for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["main", "baseline"])
    ap.add_argument("--captions", required=True)
    ap.add_argument("--per-combo", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--out")
    a = ap.parse_args()
    caps = load_captions(a.captions)
    if a.what == "main":
        rows = build_main(caps, a.per_combo, a.seed, a.split)
        out = Path(a.out or HERE / "main.jsonl")
    else:   # caption-only prompts: one per caption, scored later against every item using that caption
        rows = [{"id": f"cap_{c['caption_id']}", "caption_id": c["caption_id"],
                 "prompt": c["stripped"].strip() + ("" if c["stripped"].strip()[-1] in ".!?" else ".")} for c in caps]
        out = Path(a.out or HERE / "baseline.jsonl")
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
