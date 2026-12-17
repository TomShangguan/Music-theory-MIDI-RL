"""Benchmark v3 prompt generator: v0's generator with the range sentence changed to one instrument.

  python bench/v3/prompts_v3.py main --captions CAPTIONS.jsonl [--per-combo 1000] [--seed 0] [--split test]

v3 (approved by Alvin 2026-12-02) keeps v0's key, polyphony and interval constraints, v2's scoring by stop time,
and replaces the whole-sample range ("every note lies between A1 and G4") by a range per named instrument:

  window   "The piano stays between C3 and G5."     every note of that instrument inside [low, high]
  floor    "The piano never goes below C4."         every note of that instrument at or above low
  ceiling  "The bass stays at or below E2."         every note of that instrument at or below high

A prompt restricts one or more of the instruments its caption names, each with its own sentence and its own
range; the number is drawn evenly from 1 to however many of the four instruments the caption names (no cap,
Alvin 2026-12-02: "What is damaging for having more?"). The range constraint is met when every restricted
instrument plays and keeps to its range.

Other instruments are free; drums never get a range. Only four instruments get one (INSTRUMENTS): piano, acoustic
guitar, electric guitar, bass. They are named in 79% of the captions and, when named, played by the SFT start
model in 71-83% of samples; the other candidates (violin, cello, trumpet, trombone, saxophones, clarinet, flute)
are named in 2-6% each and played in about half, so a range on them would mostly test whether they show up.

Where the numbers come from (bench/v0/inst_range_probe.py on 40,000 full-length real clips, first 30 s, parts
with at least 8 notes; results in bench/v0/results/inst_range_table_sft_v4_e1_q0.5.txt):
  home     the instrument's playable range, clipped to the 2nd..98th percentile of its notes in real clips.
           Every window lies inside home, so a request never leaves what the instrument can play.
  widths   W .. W + 7 semitones, W = the median full span of a real part of that instrument (never under 12):
           a normal part fits a window without being squeezed; 57-72% of real parts fit at least one.
  floor    between the 70th and 95th percentile of the lowest note of real parts
  ceiling  between the 5th and 30th percentile of the highest note of real parts (at least an octave above
           home's bottom; the bass has no ceiling, only two values qualified)
  so that 5-30% of real parts already meet each one-sided limit.

An item's range value: {"parts": [one per restricted instrument]}, each part {"instrument": name, "programs":
[GM programs], "kind": window | floor | ceiling, "low": pitch name or None, "high": pitch name or None}. The
check is reward.check_range_instruments (bench/v0). A range item draws its caption from those that name at
least one of the four instruments, and its instruments from the ones that caption names (a polyphony limit of 1
keeps v0's solo captions, which name one). MidiCaps' names are categories: "Piano" is programs 0, 1, 4 and 5,
"Electric Guitar" 26 and 28, "Electric Bass" 33 and 34; `programs` lists everything a name can stand for.

Items of the 7 combinations without a range are v0's own rows (same ids, same prompts), so outputs of v0 / v2
runs are reused for them. The 8 combinations with a range are new: ids v3_<combination>_<number>.
"""

import argparse
import ast
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
V0 = HERE.parent / "v0"
sys.path.insert(0, str(V0))
import prompts as P0  # noqa: E402
from vocab import key_uses_flats, parse_pitch, pitch_name  # noqa: E402  (v1 vocab, put on the path by v0 prompts)

FAMILIES, COMBOS, combo_name = P0.FAMILIES, P0.COMBOS, P0.combo_name
RANGE_COMBOS = [c for c in COMBOS if "range" in c]

# MIDI numbers, 60 = C4. "names" are MidiCaps' instrument_summary names the group covers.
INSTRUMENTS = {
    "piano": {"programs": (0, 1, 2, 3, 4, 5), "names": ("Piano", "Electric Piano", "Honky-tonk Piano"),
              "playable": (21, 108), "home": (36, 85), "widths": (32, 39), "floor": (51, 64), "ceiling": (63, 71)},
    "acoustic guitar": {"programs": (24, 25), "names": ("Acoustic Guitar",),
                        "playable": (40, 84), "home": (42, 76), "widths": (22, 29), "floor": (52, 62), "ceiling": (60, 67)},
    "electric guitar": {"programs": (26, 27, 28, 29, 30),
                        "names": ("Electric Guitar", "Clean Electric Guitar", "Overdriven Guitar", "Distortion Guitar"),
                        "playable": (40, 88), "home": (40, 76), "widths": (19, 26), "floor": (54, 64), "ceiling": (53, 65)},
    "bass": {"programs": (32, 33, 34, 35, 36, 37), "names": ("Electric Bass", "Acoustic Bass", "Fretless Bass", "Slap Bass"),
             "playable": (28, 67), "home": (28, 61), "widths": (12, 19), "floor": (33, 40), "ceiling": None},
}
NAME_GROUP = {n: g for g, t in INSTRUMENTS.items() for n in t["names"]}
KIND_WEIGHTS = {"window": 2, "floor": 1, "ceiling": 1}    # half windows, the rest one-sided

# The last wording of each kind is held out: benchmark (split "test") only, as in v0.
RANGE_TEMPLATES = {
    "window": ["The {inst} stays between {lo} and {hi}.", "All {inst} notes lie within {lo} to {hi}.",
               "The {inst} never goes below {lo} or above {hi}.", "Keep the {inst} part between {lo} and {hi}."],
    "floor": ["The {inst} stays at or above {lo}.", "The {inst} never goes below {lo}.",
              "No {inst} note is lower than {lo}.", "Keep the {inst} part at {lo} or higher."],
    "ceiling": ["The {inst} stays at or below {hi}.", "The {inst} never goes above {hi}.",
                "No {inst} note is higher than {hi}.", "Keep the {inst} part at {hi} or lower."],
}


def caption_groups(cap):
    """The instruments of INSTRUMENTS a caption names, sorted."""
    names = cap.get("instrument_summary") or cap.get("instruments") or []
    if isinstance(names, str):
        names = ast.literal_eval(names)
    return sorted({NAME_GROUP[n] for n in names if n in NAME_GROUP})


def load_captions(path):
    caps = P0.load_captions(path)
    for c in caps:
        c["range_groups"] = caption_groups(c)
    return caps


def kinds_of(inst):
    return [k for k in KIND_WEIGHTS if k == "window" or INSTRUMENTS[inst][k]]


def sample_range(inst, rng, flats=False):
    t = INSTRUMENTS[inst]
    kinds = kinds_of(inst)
    kind = rng.choices(kinds, weights=[KIND_WEIGHTS[k] for k in kinds])[0]
    lo = hi = None
    if kind == "window":
        w = rng.randint(*t["widths"])
        lo = rng.randint(t["home"][0], t["home"][1] - w)
        hi = lo + w
    elif kind == "floor":
        lo = rng.randint(*t["floor"])
    else:
        hi = rng.randint(*t["ceiling"])
    return {"instrument": inst, "programs": list(t["programs"]), "kind": kind,
            "low": None if lo is None else pitch_name(lo, flats), "high": None if hi is None else pitch_name(hi, flats)}


def sample_ranges(groups, rng, flats=False):
    """A v3 range value for a caption that names `groups`: 1 to len(groups) of them, each number equally
    likely, each with its own range."""
    chosen = rng.sample(sorted(groups), rng.randint(1, len(groups)))
    return {"parts": [sample_range(g, rng, flats) for g in chosen]}


def bounds(v):
    """(low, high) of one instrument's range as MIDI numbers; an open side is 0 or 127."""
    return (parse_pitch(v["low"]) if v.get("low") else 0), (parse_pitch(v["high"]) if v.get("high") else 127)


def range_sentences(v, template):
    """One sentence per restricted instrument, all in the item's wording number `template`."""
    return [RANGE_TEMPLATES[p["kind"]][template].format(inst=p["instrument"], lo=p["low"], hi=p["high"]) for p in v["parts"]]


def sentences(fam, v, template, rng):
    return range_sentences(v, template) if fam == "range" else [P0.sentence(fam, v, template, rng)]


def sample_item(fams, captions, rng, split="test"):
    """One item. Without a range this is v0's sample_item. With one: v0's values for the other types, a caption
    that names at least one of the four instruments (a solo caption for a polyphony limit of 1, as in v0), and
    a range for one or more of the instruments that caption names."""
    if "range" not in fams:
        return P0.sample_item(fams, captions, rng, split)
    rest = tuple(f for f in fams if f != "range")
    while True:
        p = P0.sample_params(rest, rng)
        solo = p.get("polyphony", {}).get("max") == 1
        pool = [c for c in captions if c["range_groups"] and (c["n_pitched"] <= 1 or not solo)]
        if pool:
            break
    cap = rng.choice(pool)
    flats = key_uses_flats(**p["key"]) if "key" in p else rng.random() < 0.5
    p["range"] = sample_ranges(cap["range_groups"], rng, flats)
    params = {f: p[f] for f in fams}
    n_templates = len(RANGE_TEMPLATES["window"]) - (1 if split == "train" else 0)
    templates = {f: rng.randrange(n_templates) for f in fams}
    parts = [s for f in fams for s in sentences(f, params[f], templates[f], rng)]
    rng.shuffle(parts)
    text = cap["stripped"].strip()
    if text[-1] not in ".!?":
        text += "."
    return {"combo": combo_name(fams), "k": len(fams), "families": list(fams), "params": params,
            "caption_id": cap["caption_id"], "caption": text, "templates": templates,
            "prompt": text + " " + " ".join(parts), "window_s": P0.WINDOW_S}


def build_main(captions, per_combo, seed, split, v0_items=None):
    """All 15 combinations: v0's rows for the 7 without a range (from v0_items when given, so ids and prompts
    are the ones existing outputs were generated for), new rows for the 8 with one."""
    old = {}
    for it in v0_items or []:
        old.setdefault(it["combo"], []).append(it)
    items = []
    for fams in COMBOS:
        name = combo_name(fams)
        if "range" not in fams and v0_items is not None:
            assert len(old[name]) >= per_combo, (name, len(old[name]))
            items += old[name][:per_combo]
            continue
        for i in range(per_combo):
            tag = "v3" if "range" in fams else "v0"
            it = sample_item(fams, captions, random.Random(f"{tag}|{seed}|{name}|{i}"), split)
            items.append({"id": f"{tag}_{name}_{i:05d}", **it})
    return items


def witness(params, step=0.25):
    """[(notes, program)]: an example that meets every constraint of the item. Each restricted instrument plays
    v0's witness line inside its own range (an open side is closed an octave away); the instruments take turns
    note by note, so no two notes sound together."""
    v = params.get("range")
    if not v or "parts" not in v:
        return [(P0.witness(params, step), 0)]
    lines = []
    for p in v["parts"]:
        lo, hi = bounds(p)
        lo, hi = (hi - 12 if not p.get("low") else lo), (lo + 12 if not p.get("high") else hi)
        lines.append(P0.witness({**params, "range": {"low": pitch_name(lo), "high": pitch_name(hi)}}, step))
    n = len(lines)
    return [([x for i, x in enumerate(line) if i % n == k], p["programs"][0]) for k, (line, p) in enumerate(zip(lines, v["parts"]))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["main"])
    ap.add_argument("--captions", required=True)
    ap.add_argument("--v0-items", default=str(V0 / "main.jsonl"))
    ap.add_argument("--per-combo", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--out", default=str(HERE / "main.jsonl"))
    a = ap.parse_args()
    caps = load_captions(a.captions)
    v0_items = [json.loads(line) for line in open(a.v0_items, encoding="utf-8") if line.strip()]
    rows = build_main(caps, a.per_combo, a.seed, a.split, v0_items)
    new = [r for r in rows if "range" in r["families"]]
    out = Path(a.out)
    for path, rs in ((out, rows), (out.with_name(out.stem + "_range.jsonl"), new)):
        with open(path, "w", encoding="utf-8") as fh:
            for r in rs:
                fh.write(json.dumps(r) + "\n")
        print(f"wrote {len(rs)} rows to {path}")
    print(f"captions naming one of the four instruments: {sum(bool(c['range_groups']) for c in caps)} of {len(caps)}; "
          f"solo ones: {sum(bool(c['range_groups']) and c['n_pitched'] <= 1 for c in caps)}")
    count = lambda xs: ", ".join(f"{k} {n}" for k, n in sorted(Counter(xs).items(), key=lambda kv: str(kv[0])))
    print("range items by number of restricted instruments: " + count(len(r["params"]["range"]["parts"]) for r in new))
    print("restricted instruments: " + count(p["instrument"] for r in new for p in r["params"]["range"]["parts"]))
    print("kinds: " + count(p["kind"] for r in new for p in r["params"]["range"]["parts"]))


if __name__ == "__main__":
    main()
