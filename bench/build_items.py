"""Build a small MusicConstraintBench-style item set for MIDI-LLM.

Follows the constraint families and parameter values of MusicRLVR
(arXiv 2609.23665, Table 1 / Appendix B-C) where the paper gives them.
Values the paper does not list (the 13 keys, the 4 standard ranges, the
standard rhythm sets) are filled with plausible choices, marked below.

Meter is not included: MIDI-LLM's output vocabulary (AMT) has no time
signature, so every prompt fixes 4/4 and meter is not scored.

Each item is rendered in two prompt styles:
  caption - prose resembling the MidiCaps captions MIDI-LLM was tuned on
  paper   - the paper's "must satisfy ALL of the following constraints" list
"""

import itertools
import json
import random
from pathlib import Path

# Not listed in the paper: 8 major + 5 minor keys (our choice).
KEYS = [("C", "major"), ("G", "major"), ("D", "major"), ("A", "major"), ("E", "major"),
        ("F", "major"), ("B-", "major"), ("E-", "major"),
        ("A", "minor"), ("E", "minor"), ("D", "minor"), ("G", "minor"), ("C", "minor")]
# Paper names G3-A5 and C4-C6; the other two spans are our choice.
RANGES = [("G3", "A5"), ("C4", "C6"), ("D4", "G5"), ("A3", "E5")]
# Paper: three- and two-duration sets, no dotted values, no rests. Sets are our choice.
# Durations in quarter-note units.
RHYTHMS = [(0.5, 1.0), (1.0, 2.0), (0.5, 1.0, 2.0), (0.25, 0.5, 1.0)]
LEAPS = [7, 9, 12]
LENGTHS = [8, 12, 16]
FORMS = ["AABA", "AABB", "ABAB"]
PITCH_CLASSES = ["C", "D", "E", "F", "G", "A", "B", "B-", "E-", "F#"]
FAMILIES = ["key", "length", "range", "final", "rhythm", "leap", "structure"]
# Held-out pairs from the paper (C.4), minus the meter pair.
HELD_OUT = [{"key", "rhythm"}, {"final", "structure"}, {"length", "range"}]

DUR_NAME = {0.25: "sixteenth", 0.5: "eighth", 1.0: "quarter", 2.0: "half"}
INTERVAL_NAME = {2: "a major second", 3: "a minor third", 4: "a major third",
                 7: "a perfect fifth", 9: "a major sixth", 12: "an octave"}


def pretty(p):
    return p.replace("-", "b")


def sample_params(fams, rng):
    params = {}
    for f in fams:
        if f == "key":
            params["key"] = list(rng.choice(KEYS))
        elif f == "length":
            params["length"] = rng.choice(LENGTHS)
        elif f == "range":
            params["range"] = list(rng.choice(RANGES))
        elif f == "rhythm":
            params["rhythm"] = list(rng.choice(RHYTHMS))
        elif f == "leap":
            params["leap"] = rng.choice(LEAPS)
        elif f == "structure":
            params["structure"] = rng.choice(FORMS)
    if "final" in fams:
        if "key" in params:  # paper: scale degree 1/3/5 when a key is present
            from music21 import key as m21key
            k = m21key.Key(params["key"][0], params["key"][1])
            params["final"] = k.pitchFromDegree(rng.choice([1, 3, 5])).name
        else:
            params["final"] = rng.choice(PITCH_CLASSES)
    return params


def sentences(params, style):
    out = []
    for f, v in params.items():
        if f == "key":
            out.append(f"in the key of {pretty(v[0])} {v[1]}" if style == "caption" else f"the tune must be in {pretty(v[0])} {v[1]}")
        elif f == "length":
            out.append(f"exactly {v} bars long" if style == "caption" else f"the tune must be exactly {v} bars long (no pickup bar)")
        elif f == "range":
            out.append(f"every note lies between {v[0]} and {v[1]}" if style == "caption" else f"every note must lie between {v[0]} and {v[1]} inclusive")
        elif f == "final":
            out.append(f"the melody ends on the note {pretty(v)}" if style == "caption" else f"the last note of the tune must be {pretty(v)} (any octave)")
        elif f == "rhythm":
            names = " and ".join(DUR_NAME[d] + " notes" for d in v)
            out.append(f"it uses only {names}, with no rests" if style == "caption" else f"use only {names} (no dotted notes, no other durations, no rests)")
        elif f == "leap":
            out.append(f"the melodic motion is smooth, with no leap larger than {INTERVAL_NAME[v]}" if style == "caption"
                       else f"melodic motion must be smooth: no melodic leap larger than {INTERVAL_NAME[v]}")
        elif f == "structure":
            out.append(f"it is 16 bars long with an {v} form in 4-bar sections" if style == "caption"
                       else f"the tune must be exactly 16 bars with an {v} form in 4-bar units (equal letters repeat exactly, different letters differ)")
    return out


def render(params, style):
    s = sentences(params, style)
    if style == "caption":
        head = "A solo piano melody, a single melodic line with no chords or accompaniment, in 4/4 time at 120 BPM"
        return head + (", " + "; ".join(s) if s else "") + "."
    lines = "\n".join(f"-- {x}" for x in s + ["the meter must be 4/4 at 120 BPM"])
    return ("Compose one monophonic tune: a single melodic line, no chords. "
            "The tune must satisfy ALL of the following constraints: " + lines.replace("\n", " "))


def main():
    rng = random.Random(0)
    items = []
    # Single split: 8 items per family.
    for f in FAMILIES:
        for j in range(8):
            items.append({"split": "single", "k": 1, "families": [f], "params": sample_params([f], rng)})
    # Multi-constraint items, avoiding conflicts the paper also avoids
    # (length is implied by structure, so they never co-occur).
    combos = {k: [c for c in itertools.combinations(FAMILIES, k)
                  if not {"length", "structure"} <= set(c)] for k in (2, 3, 4)}
    for k, n in ((2, 20), (3, 16), (4, 12)):
        for c in rng.sample(combos[k], n):
            items.append({"split": f"k{k}", "k": k, "families": list(c), "params": sample_params(list(c), rng)})
    out = []
    for i, it in enumerate(items):
        it["held_out_pair"] = any(p <= set(it["families"]) for p in HELD_OUT)
        for style in ("caption", "paper"):
            if style == "paper" and it["split"] != "single":
                continue  # paper-style only on the Single split, to bound CPU time
            out.append({**it, "id": f"{style}_{i:03d}", "style": style, "prompt": render(it["params"], style)})
    path = Path(__file__).parent / "items.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for it in out:
            fh.write(json.dumps(it) + "\n")
    print(f"wrote {len(out)} items to {path}")


if __name__ == "__main__":
    main()
