"""Shared vocabulary for the v1 constraint benchmark: keys, note names,
duration types, interval names, and the time grid constants.

Durations are in quarter notes ("q"). The bar is 4/4, so one bar = 4 q.
"""

import math

# --- time grid ------------------------------------------------------------
BPM = 120
BEAT_S = 60 / BPM            # seconds per quarter note
BAR_Q = 4                    # 4/4
BAR_S = BAR_Q * BEAT_S

# --- pitch names ----------------------------------------------------------
LETTER_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
LETTERS = "CDEFGAB"
ACC_ALTER = {"": 0, "#": 1, "b": -1, "##": 2, "bb": -2}
SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]


def parse_pc(name):
    """'F#' -> 6, 'Cb' -> 11."""
    return (LETTER_PC[name[0]] + ACC_ALTER[name[1:]]) % 12


def pitch_name(midi, flats=False):
    """MIDI number -> 'C#4' / 'Db4' (MIDI 60 = C4). Never uses Cb/Fb/B#/E#."""
    names = FLAT_NAMES if flats else SHARP_NAMES
    return f"{names[midi % 12]}{midi // 12 - 1}"


def parse_pitch(name):
    """'A1' -> 33, 'Bb3' -> 58, 'Cb4' -> 59."""
    i = 1
    while i < len(name) and name[i] in "#b":
        i += 1
    letter, acc, octave = name[0], name[1:i], int(name[i:])
    return 12 * (octave + 1) + LETTER_PC[letter] + ACC_ALTER[acc]


# --- keys -----------------------------------------------------------------
# 15 major keys (by key signature) and their 15 relative minors.
MAJOR_TONICS = ["C", "G", "D", "A", "E", "B", "F#", "C#", "F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb"]
MINOR_TONICS = ["A", "E", "B", "F#", "C#", "G#", "D#", "A#", "D", "G", "C", "F", "Bb", "Eb", "Ab"]
KEYS = [(t, "major") for t in MAJOR_TONICS] + [(t, "minor") for t in MINOR_TONICS]
SCALE_STEPS = {"major": [0, 2, 4, 5, 7, 9, 11],
               "minor": [0, 2, 3, 5, 7, 8, 10]}   # natural minor


def scale_pcs(tonic, mode):
    t = parse_pc(tonic)
    return [(t + s) % 12 for s in SCALE_STEPS[mode]]


def spelled_scale(tonic, mode):
    """Scale degree names spelled for the key, e.g. Cb major -> Cb Db Eb Fb Gb Ab Bb."""
    start = LETTERS.index(tonic[0])
    out = []
    for deg, pc in enumerate(scale_pcs(tonic, mode)):
        letter = LETTERS[(start + deg) % 7]
        alter = (pc - LETTER_PC[letter] + 6) % 12 - 6
        out.append(letter + {0: "", 1: "#", -1: "b", 2: "##", -2: "bb"}[alter])
    return out


def key_uses_flats(tonic, mode):
    return any("b" in n for n in spelled_scale(tonic, mode))


# --- durations ------------------------------------------------------------
# 8 base values x {plain, dotted, triplet} = 24 types. Fraction of a whole note.
BASE = [(1 / 32, "thirty-second"), (1 / 16, "sixteenth"), (1 / 8, "eighth"), (1 / 4, "quarter"),
        (1 / 2, "half"), (1, "whole"), (2, "double whole"), (4, "quadruple whole")]
BASE_TAG = {1 / 32: "1/32", 1 / 16: "1/16", 1 / 8: "1/8", 1 / 4: "1/4", 1 / 2: "1/2", 1: "1", 2: "2", 4: "4"}
VARIANTS = {"": 1.0, ".": 1.5, "t": 2 / 3}   # plain, dotted, triplet

DUR_TYPES = {}   # tag -> length in quarter notes, e.g. "1/4." -> 1.5
DUR_WORDS = {}   # tag -> (singular, plural) words for prompts
for frac, word in BASE:
    for suffix, mult in VARIANTS.items():
        tag = BASE_TAG[frac] + suffix
        DUR_TYPES[tag] = 4 * frac * mult
        if suffix == "":
            DUR_WORDS[tag] = (f"{word} note", f"{word} notes")
        elif suffix == ".":
            DUR_WORDS[tag] = (f"dotted {word} note", f"dotted {word} notes")
        else:
            DUR_WORDS[tag] = (f"{word}-note triplet", f"{word}-note triplets")
assert len(DUR_TYPES) == 24

DUR_REL_TOL = 0.06    # relative tolerance; adjacent types differ by >= 12.5%
DUR_ABS_TOL_S = 0.010  # one AMT time step (10 ms)


def matching_durations(q, seconds_per_q=BEAT_S):
    """All duration types within tolerance of q (quarter notes). Short values can match
    two types after 10 ms rounding (e.g. 1/16 triplet = 83 ms vs dotted 1/32 = 94 ms)."""
    return {t for t, ref in DUR_TYPES.items()
            if abs(q - ref) <= DUR_REL_TOL * ref or abs(q - ref) * seconds_per_q <= DUR_ABS_TOL_S}


# --- intervals (pure semitone distances) -----------------------------------
INTERVAL_NAMES = {
    1: ["a minor second", "a semitone"],
    2: ["a major second", "a whole tone"],
    6: ["a tritone", "an augmented fourth"],
    8: ["an augmented fifth", "a minor sixth"],
    10: ["a minor seventh"],
    11: ["a major seventh"],
    13: ["a minor ninth"],
}
INTERVAL_CANDIDATES = sorted(INTERVAL_NAMES)
