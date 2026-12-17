"""Paired disjoint ranges for RL training (grpo.py --range_pairs), 2026-12-05. Training only: the benchmark's
prompts and checks (bench/v3) are unchanged.

Why. Benchmark v3's ranges for one instrument overlap heavily: only 2% of the ranges drawn for the piano leave
D#4 out (credit.Q_INST). A model can keep to most requests without reading them by moving every instrument to
the register most ranges contain, and that is what the range runs did (rl_v3_target_w1: notes in range 72 ->
83%, chance 71 -> 82%, the same mean pitch under every request; read_probe.py: range follow under 0.4 points).

What. A range prompt comes as two prompts that differ in the range sentences alone: same caption, same other
constraints, same wording and sentence order. Each restricted instrument gets a split pitch s and the two
prompts take opposite sides of it:

  low side    "stays at or below <s-1>"   or   "stays between <bottom of home> and <s-1>"
  high side   "stays at or above <s>"     or   "stays between <s> and <top of home>"

(with two or more restricted instruments, which prompt gets which side is drawn per instrument). Every pitch
inside the instrument's home range is allowed by exactly one of the two prompts (split pairs; see window pairs
below), so a register that helps one
hurts the other by the same amount: only reading the sentence pays. Each part carries "alts", the two ranges of
its pair, and credit.py takes the chance baseline over those instead of the benchmark's ranges, so the chance
that a pitch is out of range is 0.5 for every pitch in home (no pitch is paid more than another) and penalty
minus chance sums to zero over the pair, inside one batch.

SPLITS: where s is drawn (MIDI numbers, both ends included). Chosen by hand to cover the thresholds the
benchmark's own one-sided requests use (prompts_v3.INSTRUMENTS floor values and ceiling values + 1), leaving at
least an octave of home on each side (so not the bass floors under E2).

Window pairs (2026-12-06). A split pair only ever asks for a half of home that reaches its top or bottom. The
first paired run (rl_v3_pairs_target_w1) then read the benchmark's floors and ceilings but hardly its windows
(read_probe.py: +10.5 / +8.9 / +1.7 points), which are narrower and can sit anywhere. So half of the pairs
(WINDOW_SHARE, the benchmark's own share of windows) are two windows of the benchmark's wording that share no
pitch and lie anywhere in home: each at least MIN_WIDTH semitones from low to high (the benchmark's smallest
window), the room left over spread at random below, between and above them. Both bounds of both windows now
matter. A pitch in neither window is out of range under both prompts (chance 1, so penalty minus chance is 0
there); a pitch in one of them has chance 0.5 as before, and penalty minus chance still sums to zero over the
pair for every pitch.

A model trained on these still has to be scored on the benchmark's ranges, which overlap.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v0"))
sys.path.insert(0, str(HERE.parent / "v3"))
import prompts_v3 as P3  # noqa: E402

SPLITS = {"piano": (52, 72), "acoustic guitar": (54, 65), "electric guitar": (54, 65), "bass": (40, 46)}
WINDOW_SHARE = 0.5      # of the pairs of one instrument: two disjoint windows; the rest: the two sides of a split
MIN_WIDTH = 12          # semitones from a window's low to its high pitch, as the benchmark's smallest window


def split_pair(inst, rng, flats=False):
    """(low side, high side): two range parts for the instrument that share no pitch. The bass has no ceiling
    wording in the benchmark (prompts_v3.kinds_of), so its low side is always a window."""
    t = P3.INSTRUMENTS[inst]
    s = rng.randint(*SPLITS[inst])
    h0, h1 = t["home"]
    low_kind = rng.choice(["ceiling", "window"]) if t["ceiling"] else "window"
    high_kind = rng.choice(["floor", "window"])
    base = {"instrument": inst, "programs": list(t["programs"]), "shape": "split"}
    low = {**base, "kind": low_kind, "low": P3.pitch_name(h0, flats) if low_kind == "window" else None,
           "high": P3.pitch_name(s - 1, flats)}
    high = {**base, "kind": high_kind, "low": P3.pitch_name(s, flats),
            "high": P3.pitch_name(h1, flats) if high_kind == "window" else None}
    alts = [list(P3.bounds(low)), list(P3.bounds(high))]
    low["alts"], high["alts"] = alts, alts
    return low, high


def window_pair(inst, rng, flats=False):
    """(lower window, upper window): two windows inside the instrument's home range that share no pitch, each
    MIN_WIDTH or more from low to high and no wider than the benchmark's widest, placed anywhere."""
    t = P3.INSTRUMENTS[inst]
    h0, h1 = t["home"]
    size = h1 - h0 + 1                                       # pitches in home; a window of width w holds w + 1
    top = min(t["widths"][1], size - 2 - MIN_WIDTH)
    w = [rng.randint(MIN_WIDTH, top)]
    w.append(rng.randint(MIN_WIDTH, min(top, size - 2 - w[0])))
    rng.shuffle(w)
    cuts = sorted(rng.randint(0, size - 2 - sum(w)) for _ in range(2))     # room below, and below + between
    lo1 = h0 + cuts[0]
    lo2 = lo1 + w[0] + 1 + cuts[1] - cuts[0]
    base = {"instrument": inst, "programs": list(t["programs"]), "kind": "window", "shape": "window"}
    a = {**base, "low": P3.pitch_name(lo1, flats), "high": P3.pitch_name(lo1 + w[0], flats)}
    b = {**base, "low": P3.pitch_name(lo2, flats), "high": P3.pitch_name(lo2 + w[1], flats)}
    alts = [list(P3.bounds(a)), list(P3.bounds(b))]
    a["alts"], b["alts"] = alts, alts
    return a, b


def pair_items(fams, captions, rng, split="train"):
    """Two items for a combination that has a range. The first draw is benchmark v3's own (caption, other
    values, wordings, sentence order, which instruments are restricted); then its range sentences are replaced
    in place, once with one side of each instrument's pair and once with the other."""
    assert "range" in fams, fams
    a0 = P3.sample_item(fams, captions, rng, split)
    v0, tpl = a0["params"]["range"], a0["templates"]["range"]
    names = "".join((p["low"] or "") + (p["high"] or "") for p in v0["parts"])
    if "key" in a0["params"]:
        flats = P3.key_uses_flats(**a0["params"]["key"])
    elif "b" in names or "#" in names:               # the spelling the first draw used
        flats = "b" in names
    else:
        flats = rng.random() < 0.5
    pairs = [(window_pair if rng.random() < WINDOW_SHARE else split_pair)(p["instrument"], rng, flats)
             for p in v0["parts"]]
    flip = [rng.random() < 0.5 for _ in pairs]
    out = []
    for side in (0, 1):
        v = {"parts": [pr[side ^ int(f)] for pr, f in zip(pairs, flip)]}
        prompt = a0["prompt"]
        for old, new in zip(P3.range_sentences(v0, tpl), P3.range_sentences(v, tpl)):
            assert prompt.count(old) == 1, (old, prompt)
            prompt = prompt.replace(old, new)
        out.append({**a0, "params": {**a0["params"], "range": v}, "prompt": prompt, "pair_side": side})
    return out
