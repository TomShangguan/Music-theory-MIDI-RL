"""Variable-length fine-tuning rows for benchmark v0: real clips, each labelled with constraints it already meets.

  python bench/sft/build_sft.py build --captions bench/oscar/captions/midicaps_train10k_stripped_qwen38_27b.jsonl \
         --midi-root ~/scratch/midicaps/midi --meta ~/scratch/midicaps/train.json --out DIR/sft_v1.jsonl \
         [--lengths 192 384 768 1536 2046] [--seed 0] [--workers 16] [--limit N]
  python bench/sft/build_sft.py build --tokens OUTPUTS.jsonl --captions CAPS.jsonl --out dry.jsonl   # dry run on token lists
  python bench/sft/build_sft.py check DIR/sft_v1.jsonl [--workers 16] [--report DIR/sft_v1_report.txt]

A row is a benchmark item plus its target: the same fields as bench/v0/prompts.py items (prompt, params, families,
templates, ...) and "tokens", the AMT ids of the clip (no Llama offset, as in benchmark outputs). So
reward.score(row["tokens"], row) is the benchmark's own verdict on the row, and the prompt is built by the same
code as the RL environment's prompts (training wordings only; each type's last wording stays benchmark-only).

Clips
  The opening of each file, as bench/sft/label_yield.py cuts it (REST-padded events from time 0, before 100 s),
  cut again at each length in --lengths (tokens; 3 per note event). A file with fewer events than a length gives
  no row at that length; a clip that fails the benchmark's gate (16 pitched notes, 64 events per onset) gives none.
  Rows are cut, not ended: there is no stop token, and nothing in the prompt states the length.

Labels (what is true for the clip at that length, by the benchmark's checks)
  key         every pitched note is in one diatonic scale. The key name is MidiCaps' own key when that key has
              exactly these notes ("midicaps"); otherwise one of the fitting scales' names at random ("fit").
              Enharmonic spellings (C#/Db major ...) are drawn evenly, so the spellings MidiCaps never uses appear.
  range       --range-mode extent (sft_v1 and sft_v2; the default, so the old commands rebuild the old sets): the
              clip's lowest and highest note, each moved outward by 0..--range-slack semitones. Only for a clip
              whose notes all lie on the piano (A0-C8) and span at most --range-max-width semitones (60, five
              octaves). Not limited to the benchmark's value grid (low A1-C3, width 20-35).
              --range-mode benchmark (sft_v3): only for a clip that fits a range as the benchmark asks for them:
              every note on the piano and at most 35 semitones between the lowest and the highest. The stated
              range is 20..35 semitones wide and holds every note: one of the benchmark's own ranges (low
              A1-C3), drawn evenly from those that hold the clip, or, when none does, one with its low note
              elsewhere on the piano. A wider clip gets no range sentence. Nothing in a clip is changed.
              stats.range_in_grid marks the rows whose range is one of the benchmark's own.
  polyphony   per instrument, the smallest of 1 / 4 / 8 that holds.
  intervals   1 or 2 of the candidate distances that never sound, only when at least --min-pairs note pairs sound
              together (a clip with no simultaneous notes passes any ban and teaches nothing).
  Each row carries a random non-empty subset of its true labels (every subset equally likely, like the
  benchmark's combos), or with probability --caption-only none at all (the caption alone).

Combinations (--combo-plan PLAN.json, sft_v4)
  Without a plan most rows state one or two types and polyphony far more often than the others, because that is
  what is true most often. With a plan (bench/sft/combo_plan.py, made from combo_counts.py's counts of a set built
  without one) the set has the benchmark's proportions instead: the same number of rows for each of the 15
  combinations, a polyphony limit of 1 in a third of the rows that state polyphony without intervals, and never a
  limit of 1 together with intervals. A row states one of the combinations that are true for it, drawn with the
  plan's probabilities for the row's class (true types, limit 1 or not, types it must state), or is a
  caption-only row, or is left out: the set is smaller, and every clip in it is still unchanged. Top-line rows
  must state polyphony; of the range-cut rows only those at a length of their own must state their range.
  --caption-only is not used: the plan holds the caption-only share.

Top line (the one edit, "edit": "top_line")
  For a caption that names one pitched instrument and a file whose opening has one pitched instrument, a second
  set of rows holds only that instrument's top line: at each onset the highest note, unless a higher note is still
  sounding; a note ends where the next kept note starts. Drums stay, RESTs are rebuilt. These rows always carry
  "one note at a time" (polyphony 1) and never an interval ban.

Range cut (--range-mode benchmark only, "cut": "range")
  A file whose opening outgrows every range still fits one for a while. The longest opening that fits (every note
  on the piano, at most 35 semitones apart), rounded down to whole --range-step tokens (96; 2,046 when all of it
  fits), gives one more row when it is at least --range-cut-min tokens (96) long. That row always carries its
  range sentence; its other true labels join by coin flip. When that length is one of --lengths, the row at that
  length is the one that always carries the range. The clip is still an unchanged opening of the file, only cut
  at another place. stats.range_fit is that length for every row of the file (before rounding: see fit_length).

Benchmark v3 (sft_v5): --range-mode instrument --instrument-filter
  --instrument-filter   a clip is used only when every instrument its caption lists (MidiCaps' instrument_summary,
              up to five names, drums included) plays at least 8 notes in it, by bench/v3/instruments.py. The
              caption describes the whole file and a clip is its opening: without the filter two thirds of the
              rows name instruments the clip does not have. Rows carry "instruments", the caption's list.
  --range-mode instrument   the range is benchmark v3's: one sentence per restricted instrument. An instrument
              can carry one when it is one of the four (piano, acoustic guitar, electric guitar, bass), the
              caption names it, it plays at least 8 notes, and one of the benchmark's own ranges for it holds its
              part as it is (a window, a floor or a ceiling of bench/v3/prompts_v3.py). A row restricts 1 to all
              of the instruments that can, each number equally likely, which ones at random; the kind is drawn
              with the benchmark's weights among the kinds that hold, the value evenly among those that hold.
              "range" is true for a clip when at least one instrument can carry one. No range-cut rows.
              stats.range_can is the number of instruments that can, stats.listed the number of listed names.

Split: all rows of a file share one split; --val-share of the files (by hash of the caption id) are "val".
Every row is scored with reward.score when it is written; a row that fails its own labels stops the build.
"""

import argparse
import hashlib
import json
import random
import re
import sys
import warnings
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import label_yield as LY  # noqa: E402  (puts bench/v0 and bench/v1 on the path)
import combo_plan as CP  # noqa: E402
import prompts as P  # noqa: E402
import reward as R  # noqa: E402
from vocab import INTERVAL_CANDIDATES, key_uses_flats, parse_pc, pitch_name  # noqa: E402
sys.path.insert(0, str(HERE.parent / "v3"))
import instruments as I  # noqa: E402  (benchmark v3: the instruments a caption lists, and what plays)
import prompts_v3 as P3  # noqa: E402  (benchmark v3: the range per instrument)

LENGTHS = (192, 384, 768, 1536, 2046)            # tokens
N_WORDINGS = len(P.TEMPLATES["key"]) - 1         # training wordings; the last one is benchmark-only
REST_STEP = 100                                  # AMT pads every second (100 ticks) without an onset with a REST
RANGE_PITCH = (21, 108)                          # A0..C8, the piano: no range label for a clip with notes outside it


# --- tokens -------------------------------------------------------------------

def triples(tokens):
    return [tuple(tokens[k:k + 3]) for k in range(0, len(tokens) - 2, 3)]


def rest_pad(events):
    """anticipation.ops.pad on [(time, dur, note)]: a (time, 0, REST) event for every second without an onset."""
    out, prev = [], R.TIME_OFFSET
    for t, d, n in events:
        while t > prev + REST_STEP:
            prev += REST_STEP
            out.append((prev, R.DUR_OFFSET, R.REST))
        out.append((t, d, n))
        prev = t
    return out


def rebuild(events, lead_rest):
    """Clip tokens from note events in time order: RESTs as AMT pads them. A clip of a file that starts with over a
    second of silence begins with a REST at time 0 (label_yield.clip_tokens shifts the padded file to its first event)."""
    ev = rest_pad(events)
    if lead_rest:
        ev.insert(0, (R.TIME_OFFSET, R.DUR_OFFSET, R.REST))
    return [x for e in ev for x in e]


def strip_rests(tokens):
    """(note events without RESTs, whether the clip starts with a REST)."""
    ev = triples(tokens)
    return [e for e in ev if e[2] != R.REST], bool(ev) and ev[0][2] == R.REST


def is_drum(event):
    return (event[2] - R.NOTE_OFFSET) // 128 == R.DRUMS


def top_line(tokens):
    """The clip with its pitched notes thinned to one line: at each onset the highest note, dropped when a higher
    note is still sounding; a kept note is cut where the next kept note starts. Drums are kept as they are, and
    the events keep the order they had."""
    events, lead = strip_rests(tokens)
    pitch = lambda i: (events[i][2] - R.NOTE_OFFSET) % 128
    dur, last = {}, None                         # index of a kept note -> its duration in ticks; the last kept note
    for i in sorted((i for i, e in enumerate(events) if not is_drum(e)), key=lambda i: (events[i][0], -pitch(i))):
        t = events[i][0]
        if last is not None:
            pt = events[last][0]
            if t == pt:
                continue                         # a lower note at the same onset
            if pt + max(dur[last], 1) > t:       # the last kept note still sounds
                if pitch(last) > pitch(i):
                    continue                     # ... and is higher: this note is under the line
                dur[last] = t - pt               # ... and is not: it ends here
        dur[i], last = events[i][1] - R.DUR_OFFSET, i
    return rebuild([e if is_drum(e) else (e[0], R.DUR_OFFSET + dur[i], e[2])
                    for i, e in enumerate(events) if is_drum(e) or i in dur], lead)


# --- labels -------------------------------------------------------------------

KEY_TEXT = re.compile(r"\s*([A-G][#b]?)\s*(major|minor)\s*", re.I)


def parse_key(text):
    """'Ab major' -> (pitch class, 'major'); None when it is not a key name."""
    m = KEY_TEXT.fullmatch(text or "")
    return (parse_pc(m.group(1)[0].upper() + m.group(1)[1:]), m.group(2).lower()) if m else None


def key_name(fits, meta_key, rng):
    """(tonic, mode, source) for a clip whose notes all lie in each scale of `fits`."""
    if meta_key:
        pc, mode = meta_key
        names = sorted((t, m) for sc in fits for t, m in LY.KEY_SETS[sc] if m == mode and parse_pc(t) == pc)
        if names:
            return (*rng.choice(names), "midicaps")
    return (*rng.choice(LY.KEY_SETS[rng.choice(fits)]), "fit")


def range_value(pmin, pmax, rng):
    """A range as the benchmark asks for them (20..35 semitones wide) that holds a clip whose notes span pmin..pmax:
    one of the benchmark's own ranges (low A1..C3) when any holds the clip, drawn evenly from those; otherwise one
    with its low note elsewhere on the piano. None for a clip that leaves the piano or is wider than 35 semitones."""
    if not (RANGE_PITCH[0] <= pmin and pmax <= RANGE_PITCH[1]) or pmax - pmin > P.RANGE_WIDTH[1]:
        return None
    holds = [(lo, lo + w) for w in range(P.RANGE_WIDTH[0], P.RANGE_WIDTH[1] + 1)
             for lo in range(max(RANGE_PITCH[0], pmax - w), min(pmin, RANGE_PITCH[1] - w) + 1)]
    return rng.choice([r for r in holds if in_grid(*r)] or holds)


def fit_length(tokens):
    """Tokens of the longest opening of a clip that fits a range: every pitched note on the piano and at most 35
    semitones between the lowest and the highest."""
    lo, hi = 128, -1
    for k in range(0, len(tokens) - 2, 3):
        x = tokens[k + 2]
        if x == R.REST or (x - R.NOTE_OFFSET) // 128 == R.DRUMS:
            continue
        p = (x - R.NOTE_OFFSET) % 128
        lo, hi = min(lo, p), max(hi, p)
        if lo < RANGE_PITCH[0] or hi > RANGE_PITCH[1] or hi - lo > P.RANGE_WIDTH[1]:
            return k
    return len(tokens) // 3 * 3


_TABLE = None


def listed_play(tokens, row):
    """Does every instrument the row's caption lists play at least 8 notes in these tokens? True for a row
    built without --instrument-filter (it has no "instruments")."""
    global _TABLE
    if "instruments" not in row:
        return True
    if _TABLE is None:
        _TABLE = I.load_table()
    return set(row["instruments"]) <= I.playing(I.counts(tokens), _TABLE)


def instrument_range_options(inst, pmin, pmax):
    """{kind: [(low, high)]}: benchmark v3's ranges for this instrument that hold a part whose notes span
    pmin..pmax, as it is. An open side is None. Kinds with no such range are left out."""
    t = P3.INSTRUMENTS[inst]
    wins = [(a, a + w) for w in range(t["widths"][0], t["widths"][1] + 1)
            for a in range(max(t["home"][0], pmax - w), min(pmin, t["home"][1] - w) + 1)]
    floors = [(f, None) for f in range(t["floor"][0], min(t["floor"][1], pmin) + 1)]
    ceils = [(None, c) for c in range(max(t["ceiling"][0], pmax), t["ceiling"][1] + 1)] if t["ceiling"] else []
    return {k: v for k, v in (("window", wins), ("floor", floors), ("ceiling", ceils)) if v}


def instrument_ranges(cap, parts, rng):
    """([(instrument, kind, low, high)], number of instruments that can carry a range) for a clip's parts
    (reward.parse_parts): 1 to all of the instruments that can, each number equally likely. Pitches are MIDI
    numbers; `render` names them once the row's key is known."""
    can = []
    for g in P3.caption_groups(cap):
        ps = [n.pitch for prog in P3.INSTRUMENTS[g]["programs"] for n in parts.get(prog, ())]
        if len(ps) >= R.MIN_INSTRUMENT_NOTES:
            opts = instrument_range_options(g, min(ps), max(ps))
            if opts:
                can.append((g, opts))
    out = []
    for g, opts in (rng.sample(can, rng.randint(1, len(can))) if can else []):
        kinds = list(opts)
        kind = rng.choices(kinds, weights=[P3.KIND_WEIGHTS[k] for k in kinds])[0]
        out.append((g, kind, *rng.choice(opts[kind])))
    return out, len(can)


def true_labels(m, meta_key, rng, slack, min_pairs, max_width, range_mode="extent"):
    """What holds for a measured clip (label_yield.measure): ({family: value}, notes for the report).
    The range value is still in MIDI numbers; `render` names it once the row's key is known.
    With range_mode "instrument" the range is added by the caller (instrument_ranges needs the caption)."""
    out, info = {}, {}
    used = {i for i, c in enumerate(m["pcs"]) if c}
    fits = [sc for sc in LY.SCALES if used <= sc]
    if fits:
        tonic, mode, info["key_source"] = key_name(fits, meta_key, rng)
        out["key"] = {"tonic": tonic, "mode": mode}
    if range_mode == "benchmark":
        r = range_value(m["pmin"], m["pmax"], rng)
        if r:
            out["range"] = r
    elif range_mode == "instrument":
        pass
    else:
        lo = max(RANGE_PITCH[0], m["pmin"] - rng.randint(0, slack))
        hi = min(RANGE_PITCH[1], m["pmax"] + rng.randint(0, slack))
        if RANGE_PITCH[0] <= m["pmin"] and m["pmax"] <= RANGE_PITCH[1] and m["pmax"] - m["pmin"] <= max_width:
            while hi - lo > max_width:           # the slack never makes the range wider than max_width
                lo, hi = (lo, hi - 1) if hi > m["pmax"] else (lo + 1, hi)
            out["range"] = (lo, hi)
    limit = next((x for x in P.POLYPHONY_LIMITS if m["poly_worst"] <= x), None)
    if limit:
        out["polyphony"] = {"max": limit, "scope": "instrument"}
    absent = [d for d, c in zip(INTERVAL_CANDIDATES, m["iv"]) if c == 0]
    if absent and m["iv_pairs"] >= min_pairs:
        out["intervals"] = {"semitones": sorted(rng.sample(absent, min(len(absent), rng.randint(*P.INTERVALS_N))))}
    return out, info


def choose(avail, rng, caption_only, forced=()):
    """The row's constraint types: a random non-empty subset of the true ones (every subset equally likely), or none.
    `forced` types are always in, and the others join by coin flip (top-line rows)."""
    if forced:
        return [f for f in P.FAMILIES if f in forced or (f in avail and rng.random() < 0.5)]
    if not avail or rng.random() < caption_only:
        return []
    mask = rng.randrange(1, 2 ** len(avail))
    return [f for i, f in enumerate(avail) if mask >> i & 1]


def render(cap, fams, values, rng):
    """Benchmark item fields for a caption and chosen constraint values, worded like prompts.sample_item (train split)."""
    params = {}
    flats = rng.random() < 0.5
    if "key" in fams:
        params["key"] = values["key"]
        flats = key_uses_flats(**values["key"])
    if "range" in fams and isinstance(values["range"], list):        # benchmark v3: one range per instrument
        name = lambda x: None if x is None else pitch_name(x, flats)
        params["range"] = {"parts": [{"instrument": g, "programs": list(P3.INSTRUMENTS[g]["programs"]), "kind": kind,
                                      "low": name(lo), "high": name(hi)} for g, kind, lo, hi in values["range"]]}
    elif "range" in fams:
        lo, hi = values["range"]
        params["range"] = {"low": pitch_name(lo, flats), "high": pitch_name(hi, flats)}
    for f in ("polyphony", "intervals"):
        if f in fams:
            params[f] = values[f]
    templates = {f: rng.randrange(N_WORDINGS) for f in fams}
    parts = []
    for f in fams:
        if f == "range" and "parts" in params[f]:
            parts += P3.range_sentences(params[f], templates[f])
        else:
            parts.append(P.sentence(f, params[f], templates[f], rng))
    rng.shuffle(parts)
    text = cap["stripped"].strip()
    if text[-1] not in ".!?":
        text += "."
    return {"combo": P.combo_name(fams) if fams else "caption", "k": len(fams), "families": list(fams), "params": params,
            "caption_id": cap["caption_id"], "caption": text, "templates": templates,
            "prompt": " ".join([text] + parts), "window_s": None}


def in_grid(lo, hi):
    return P.RANGE_LOW[0] <= lo <= P.RANGE_LOW[1] and P.RANGE_WIDTH[0] <= hi - lo <= P.RANGE_WIDTH[1]


def verdict(tokens, row):
    """reward.score; a caption-only row has no checks, so its mean partial score is an empty mean (numpy warns)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return R.score(tokens, row)


# --- build --------------------------------------------------------------------

def split_of(caption_id, seed, val_share):
    h = int(hashlib.md5(f"{seed}|{caption_id}".encode()).hexdigest(), 16)
    return "val" if h % 10_000 < val_share * 10_000 else "train"


def build_one(job):
    """All rows of one file: {"rows": [...], "diag": {...}} or {"error": ...}."""
    cap, source, meta_key, o = job
    cid = str(cap["caption_id"])
    try:
        full = LY.clip_tokens(source, max_events=None) if isinstance(source, str) else list(source)
    except Exception as ex:  # anticipation cannot read some files
        return {"error": f"{type(ex).__name__}: {ex}"[:200], "caption_id": cid}
    diag, rows = Counter(), []
    variants = [(None, full[:3 * LY.MAX_EVENTS])]
    if cap["n_pitched"] <= 1 and len(R.parse_parts(full)) == 1:
        diag["top_line_files"] += 1
        if rebuild(*strip_rests(full)) != full:          # the RESTs here are not where rest_pad puts them
            diag["top_line_skipped_rest_layout"] += 1
        else:
            variants.append(("top_line", top_line(full)))
    bench_range = o.get("range_mode", "extent") == "benchmark"
    inst_range = o.get("range_mode") == "instrument"
    listed = I.named(cap) if o.get("instrument_filter") else None
    for edit, toks in variants:
        lengths, fit, own = list(o["lengths"]), None, None
        if bench_range:
            fit = fit_length(toks[:3 * LY.MAX_EVENTS])
            own = fit if fit == 3 * LY.MAX_EVENTS else fit // o["range_step"] * o["range_step"]
            if o["range_cut"] and own >= o["range_cut"]:
                lengths = sorted(set(lengths) | {own})
            else:
                own = None
        for n in lengths:
            if len(toks) < n:
                continue
            clip = toks[:n]
            m = LY.measure(clip)
            if not m["gate"]:
                diag[f"no_gate_{edit or 'clip'}_{n if n in o['lengths'] else 'range_cut'}"] += 1
                continue
            if listed is not None and not listed_play(clip, {"instruments": listed}):
                diag[f"listed_instrument_missing_{edit or 'clip'}_{n}"] += 1
                continue
            rng = random.Random(f"sft|{o['seed']}|{cid}|{n}|{edit}")
            values, info = true_labels(m, meta_key, rng, o["slack"], o["min_pairs"], o["max_width"], o.get("range_mode", "extent"))
            can = None
            if inst_range:
                ranges, can = instrument_ranges(cap, R.parse_parts(clip), rng)
                if ranges:                               # after polyphony and intervals in `values`; every reader goes by P.FAMILIES
                    values["range"] = ranges
            if edit:
                if values.get("polyphony", {}).get("max") != 1:
                    diag["top_line_not_one_line"] += 1
                    continue
                values.pop("intervals", None)
            cut = "range" if n == own else None
            if cut and "range" not in values:            # only with malformed tokens (model samples in a dry run)
                diag["range_cut_without_label"] += 1
                if n not in o["lengths"]:
                    continue
                cut = None
            if o.get("plan") is not None:
                forced = (("polyphony",) if edit else ()) + (("range",) if cut and n not in o["lengths"] else ())
                probs = o["plan"].get(CP.class_key(values, values.get("polyphony", {}).get("max"), forced))
                fams = CP.draw(probs, rng)
                if fams is None:
                    diag["class_not_in_plan" if probs is None else "left_out_by_plan"] += 1
                    continue
            else:
                fams = choose([f for f in P.FAMILIES if f in values], rng, o["caption_only"],
                              (("polyphony",) if edit else ()) + (("range",) if cut else ()))
            row = {"id": f"sft_{cid[:16]}_{n}{'_top' if edit else ''}", "split": split_of(cid, o["seed"], o["val_share"]),
                   **render(cap, fams, values, rng), "length": n, "edit": edit, **({"cut": cut} if bench_range else {}),
                   "location": cap.get("location"), **({"instruments": listed} if listed is not None else {}),
                   "stats": {"n_pitched": m["n_pitched"], "n_parts": m["n_parts"], "last_onset_s": m["last_onset_s"],
                             "span": m["pmax"] - m["pmin"], "poly_worst": m["poly_worst"], "iv_pairs": m["iv_pairs"],
                             "true": [f for f in P.FAMILIES if f in values], "key_source": info.get("key_source"),
                             "range_in_grid": None if "range" not in values else True if inst_range else in_grid(*values["range"]),
                             **({"range_fit": fit} if bench_range else {}),
                             **({"range_can": can, "listed": len(I.named(cap))} if inst_range else {})},
                   "tokens": clip}
            s = verdict(clip, row)
            if s["malformed"]:                           # never from a MIDI file; model samples in a dry run can have them
                diag["malformed_tokens"] += 1
                continue
            if not s["gate"] or not s["all"] or not listed_play(clip, row):
                diag["own_label_fail"] += 1
                diag["first_fail"] = diag.get("first_fail") or f"{row['id']}: {s['checks']}"
                continue
            rows.append(row)
    return {"rows": rows, "diag": dict(diag), "caption_id": cid}


def build(a):
    caps = P.load_captions(a.captions)
    meta = {}
    if a.meta:
        want = {str(c["caption_id"]) for c in caps}
        for line in open(Path(a.meta).expanduser(), encoding="utf-8"):
            if line[:1] != "{":
                continue
            o = json.loads(line.rstrip().rstrip(","))
            stem = Path(o.get("location", "")).stem
            if stem in want:
                meta[stem] = (parse_key(o.get("key")), bool(o.get("test_set")))
        leaked = sorted(c for c, (_, test) in meta.items() if test)
        assert not leaked, f"{len(leaked)} captions are MidiCaps test-split files, e.g. {leaked[:3]}"
    o = {"lengths": sorted(a.lengths), "seed": a.seed, "slack": a.range_slack, "max_width": a.range_max_width,
         "min_pairs": a.min_pairs, "caption_only": a.caption_only, "val_share": a.val_share}
    if a.range_mode == "benchmark":                # the old sets' options (and so their build summaries) stay as they were
        o.update(range_mode="benchmark", range_cut=a.range_cut_min, range_step=a.range_step)
        assert a.range_step % 3 == 0 and a.range_cut_min % 3 == 0, "range cut: whole note events"
    if a.range_mode == "instrument":
        o["range_mode"] = "instrument"
    if a.instrument_filter:
        o["instrument_filter"] = True
    plan_note = None
    if a.combo_plan:
        raw = Path(a.combo_plan).expanduser().read_bytes()
        plan = json.loads(raw)
        o["plan"] = plan["classes"]
        plan_note = {"file": a.combo_plan, "sha256": hashlib.sha256(raw).hexdigest(), "n": plan["n"], "counts": plan["counts"],
                     "caption_only": plan["caption_only"], "rows_planned": plan["rows_planned"]}
    assert all(n % 3 == 0 and n <= 3 * LY.MAX_EVENTS for n in o["lengths"]), "lengths: whole note events, at most 2,046 tokens"
    if a.tokens:                                   # dry run: token lists stand in for files, captions in file order
        outs = [json.loads(line) for line in open(a.tokens, encoding="utf-8")][:a.limit]
        jobs = [(caps[i % len(caps)], x["tokens"], None, o) for i, x in enumerate(outs)]
    else:
        root = Path(a.midi_root).expanduser()
        jobs = [(c, str(root / c["location"]), meta.get(str(c["caption_id"]), (None, False))[0], o) for c in caps][:a.limit]
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    diag, errors, n_rows, files = Counter(), [], 0, 0
    first_fail = None
    with open(out, "w", encoding="utf-8") as fh, Pool(a.workers) as pool:
        for i, res in enumerate(pool.imap(build_one, jobs, chunksize=8), 1):
            if "error" in res:
                errors.append(res)
                continue
            first_fail = first_fail or res["diag"].pop("first_fail", None)
            res["diag"].pop("first_fail", None)
            diag.update(res["diag"])
            files += bool(res["rows"])
            for row in res["rows"]:
                fh.write(json.dumps(row) + "\n")
                n_rows += 1
            if i % 1000 == 0:
                print(f"{i}/{len(jobs)} files, {n_rows} rows", flush=True)
    summary = {"captions": a.captions, "files": len(jobs), "files_with_rows": files, "unreadable": len(errors),
               "rows": n_rows, "with_midicaps_key": sum(k is not None for k, _ in meta.values()),
               "options": {k: v for k, v in o.items() if k != "plan"}, **({"combo_plan": plan_note} if plan_note else {}),
               "diag": dict(sorted(diag.items())), "first_fail": first_fail, "errors": errors[:20]}
    out.with_name(out.stem + "_build.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "errors"}, indent=1))
    if diag["own_label_fail"]:
        sys.exit(f"{diag['own_label_fail']} rows failed their own labels (not written); first: {first_fail}")
    print(f"wrote {n_rows} rows from {files} files to {out}")


# --- check --------------------------------------------------------------------

def check_one(job):
    """One row again, from the file: its own labels, and the same types with another row's values."""
    line, shuf = job
    row = json.loads(line)
    s = verdict(row["tokens"], row)
    notes, parts, _, _ = R.parsed(row["tokens"], row)
    other = {f: bool(R.run_check(f, v, notes, parts)[0]) for f, v in shuf.items()} if s["gate"] else {f: False for f in shuf}
    triple_ok = len(row["tokens"]) == row["length"] and s["malformed"] == 0
    return {"id": row["id"], "split": row["split"], "length": row["length"], "edit": row["edit"], "cut": row.get("cut"), "bench_range": "cut" in row, "k": row["k"],
            "instruments": row.get("instruments"), "listed_play": listed_play(row["tokens"], row),
            "families": row["families"], "params": row["params"], "templates": row["templates"], "stats": row["stats"],
            "caption_id": row["caption_id"], "gate": s["gate"], "own": {f: c[0] for f, c in s["checks"].items()},
            "other": other, "well_formed": triple_ok, "n_notes": s["n_notes"], "last_onset_s": s["last_onset_s"]}


def pct(x):
    return "     -" if x is None else f"{100 * x:5.1f}%"


def share(xs):
    return float(np.mean(xs)) if len(xs) else None


def check(a):
    path = Path(a.rows).expanduser()
    pool_vals = defaultdict(list)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            head = json.loads(line[:line.index(', "tokens"')] + "}")       # everything before the token list
            for f, v in head["params"].items():
                if f == "range" and "parts" in v:                          # benchmark v3: a pool per instrument
                    for part in v["parts"]:
                        pool_vals[f"range|{part['instrument']}"].append(part)
                else:
                    pool_vals[f].append(v)
    rng = random.Random(a.seed)

    def another(f, v):
        """Another row's value of the same type; a v3 range keeps its instruments."""
        if f == "range" and "parts" in v:
            return {"parts": [rng.choice(pool_vals[f"range|{part['instrument']}"]) for part in v["parts"]]}
        return rng.choice(pool_vals[f])

    def jobs():
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                head = json.loads(line[:line.index(', "tokens"')] + "}")
                yield line, {f: another(f, v) for f, v in head["params"].items()}

    with Pool(a.workers) as pool:
        res = list(pool.imap(check_one, jobs(), chunksize=64))
    lengths = sorted({r["length"] for r in res if not r["cut"]})        # range-cut rows can have a length of their own
    extra = [r for r in res if r["length"] not in lengths]
    lines = []
    p = lines.append
    bad = [r["id"] for r in res if not r["gate"] or not all(r["own"].values()) or not r["well_formed"] or not r["listed_play"]]
    ids = Counter(r["id"] for r in res)
    dup = [i for i, c in ids.items() if c > 1]
    by_file = defaultdict(set)
    for r in res:
        by_file[r["caption_id"]].add(r["split"])
    mixed = [c for c, s in by_file.items() if len(s) > 1]
    p(f"{path.name}: {len(res)} rows from {len(by_file)} files")
    p(f"own labels: {len(res) - len(bad)} of {len(res)} rows pass the benchmark's gate and every constraint in their prompt"
      f"{'' if not bad else ' -- FAILING: ' + ', '.join(bad[:5])}")
    p(f"duplicate ids: {len(dup)}; files in both splits: {len(mixed)}")
    filtered = [r for r in res if r["instruments"] is not None]
    if filtered:
        n_listed = Counter(len(r["instruments"]) for r in filtered)
        p(f"instruments: in {sum(r['listed_play'] for r in filtered)} of {len(filtered)} rows every instrument the caption lists plays"
          f" at least {R.MIN_INSTRUMENT_NOTES} notes; rows by number of listed instruments: "
          + ", ".join(f"{k}: {n_listed[k]}" for k in sorted(n_listed)))

    p("\nRows by length")
    p(f"{'tokens':>7s} {'rows':>7s} {'train':>7s} {'val':>6s} {'top line':>9s} {'caption only':>13s} "
      + " ".join(f"{k} con." for k in (1, 2, 3, 4)) + f" {'pitched':>8s} {'last_s':>7s}")
    for n in lengths:
        rs = [r for r in res if r["length"] == n]
        p(f"{n:7d} {len(rs):7d} {sum(r['split'] == 'train' for r in rs):7d} {sum(r['split'] == 'val' for r in rs):6d} "
          f"{sum(bool(r['edit']) for r in rs):9d} {sum(r['k'] == 0 for r in rs):13d} "
          + " ".join(f"{sum(r['k'] == k for r in rs):6d}" for k in (1, 2, 3, 4))
          + f" {np.median([r['stats']['n_pitched'] for r in rs]):8.0f} {np.median([r['stats']['last_onset_s'] for r in rs]):7.1f}")
    p("pitched: median pitched notes. last_s: median last onset.")
    con = [r for r in res if r["k"]]
    by_combo = Counter("+".join(f for f in P.FAMILIES if f in r["families"]) for r in con)
    p(f"\nRows by combination of constraint types (every row; the benchmark has the same number of items for each): "
      f"{len(con)} rows with constraints, {len(res) - len(con)} caption only")
    for k in (1, 2, 3, 4):
        names = [P.combo_name(c) for c in P.COMBOS if len(c) == k]
        p(f"  {k} type{'s' if k > 1 else ' '} {sum(by_combo[n] for n in names):7d} ({pct(share([r['k'] == k for r in con])).strip()} of them;"
          f" benchmark {pct(len(names) / len(P.COMBOS)).strip()}): " + ", ".join(f"{n} {by_combo[n]}" for n in names))
    one = [r for r in con if r["params"].get("polyphony", {}).get("max") == 1]
    p(f"  polyphony limit 1: {len(one)} rows ({pct(len(one) / max(1, len(con))).strip()} of them; benchmark "
      f"{pct(sum('polyphony' in c and 'intervals' not in c for c in P.COMBOS) / len(P.COMBOS) / len(P.POLYPHONY_LIMITS)).strip()}),"
      f" {sum('intervals' in r['params'] for r in one)} of them with an interval ban (benchmark: never)")
    cuts = [r for r in res if r["cut"]]
    if cuts:
        edges = [0] + lengths + [10 ** 9]
        says = ("each carries its range sentence" if all("range" in r["families"] for r in cuts)
                else "those at a length of their own carry their range sentence")
        p(f"\nRange-cut rows (the longest opening of a file that fits a range; {says}): {len(cuts)},"
          f" {len(cuts) - len(extra)} at one of the lengths above and {len(extra)} at a length of their own (not in the tables by length)")
        p("  by length: " + ", ".join(f"{'under ' + str(b) if not a else str(a) if b > 10 ** 8 else f'{a}-{b - 1}'}: "
                                      f"{sum(a <= r['length'] < b for r in cuts)}" for a, b in zip(edges, edges[1:])))
        p(f"  top-line rows among them: {sum(bool(r['edit']) for r in cuts)}; their other labels: "
          + ", ".join(f"{f} {sum(f in r['families'] for r in cuts)}" for f in P.FAMILIES if f != "range")
          + f"; median last onset {np.median([r['stats']['last_onset_s'] for r in cuts]):.1f} s")

    p("\nConstraint types: share of rows where it is true / share of rows that carry it (unedited clips)")
    p(f"{'tokens':>7s}   " + "   ".join(f"{f:^15s}" for f in P.FAMILIES) + "   all four true")
    for n in lengths:
        rs = [r for r in res if r["length"] == n and not r["edit"]]
        p(f"{n:7d}   " + "   ".join(f"{pct(share([f in r['stats']['true'] for r in rs]))} / {pct(share([f in r['families'] for r in rs]))}"
                                   for f in P.FAMILIES) + f"   {pct(share([len(r['stats']['true']) == 4 for r in rs]))}")
    v3_range = any("range_can" in r["stats"] for r in res[:1000])
    if v3_range:
        p("range is true when at least one of the four range instruments the caption names can carry one of benchmark v3's ranges as it plays.")
    elif res and res[0]["bench_range"]:
        p("range is true when the notes lie on the piano and span at most 35 semitones, the benchmark's widest range.")
    else:
        p("range is the clip's own extent, not one of the benchmark's ranges: true when the notes lie on the piano and span at most the width cap.")

    p("\nPass rate with another row's value of the same type (chance), rows that carry the type")
    p(f"{'tokens':>7s} " + " ".join(f"{f:>10s}" for f in P.FAMILIES))
    for n in lengths:
        rs = [r for r in res if r["length"] == n]
        p(f"{n:7d} " + " ".join(f"{pct(share([r['other'][f] for r in rs if f in r['other']])):>10s}" for f in P.FAMILIES))

    p("\nDensity by number of constraints: median pitched notes (median last onset, s), unedited clips")
    p(f"{'tokens':>7s} " + " ".join(f"{str(k) + ' con.':>14s}" for k in (0, 1, 2, 3, 4)) + f" {'top line':>14s}")
    for n in lengths:
        cells = []
        for k in (0, 1, 2, 3, 4, "top"):
            rs = [r for r in res if r["length"] == n and (bool(r["edit"]) if k == "top" else (not r["edit"] and r["k"] == k))]
            cells.append(f"{np.median([r['stats']['n_pitched'] for r in rs]):6.0f} ({np.median([r['stats']['last_onset_s'] for r in rs]):5.1f})"
                         if rs else f"{'-':>14s}")
        p(f"{n:7d} " + " ".join(f"{c:>14s}" for c in cells))

    keyed = [r for r in res if "key" in r["params"]]
    kname = lambda r: r["params"]["key"]["tonic"] + " " + r["params"]["key"]["mode"]
    names = Counter(kname(r) for r in keyed)
    rare = {"Db major", "Gb major", "Cb major", "A# minor", "D# minor", "Ab minor"}
    p(f"\nKey: {len(keyed)} rows; mode major {pct(share([r['params']['key']['mode'] == 'major' for r in keyed]))};"
      f" named from MidiCaps' key {pct(share([r['stats']['key_source'] == 'midicaps' for r in keyed]))};"
      f" spellings MidiCaps never uses {pct(share([kname(r) in rare for r in keyed]))}")
    p("  " + ", ".join(f"{k} {v}" for k, v in names.most_common()))
    ranged = [r for r in res if "range" in r["params"]]
    if v3_range:
        rparts = [part for r in ranged for part in r["params"]["range"]["parts"]]
        n_inst = Counter(len(r["params"]["range"]["parts"]) for r in ranged)
        can = Counter(r["stats"]["range_can"] for r in res)
        p(f"Range (benchmark v3, per instrument): {len(ranged)} rows with {len(rparts)} range sentences; rows by number of restricted "
          "instruments: " + ", ".join(f"{k}: {n_inst[k]}" for k in sorted(n_inst)))
        p("  sentences by instrument: " + ", ".join(f"{g} {sum(x['instrument'] == g for x in rparts)}" for g in P3.INSTRUMENTS)
          + "; by kind: " + ", ".join(f"{k} {sum(x['kind'] == k for x in rparts)}" for k in P3.KIND_WEIGHTS))
        p("  all rows by number of instruments that can carry a range: " + ", ".join(f"{k}: {can[k]}" for k in sorted(can))
          + f"; rows that state a range for fewer instruments than can carry one: {sum(len(r['params']['range']['parts']) < r['stats']['range_can'] for r in ranged)}")
    else:
        widths = [R.v1.parse_pitch(r["params"]["range"]["high"]) - R.v1.parse_pitch(r["params"]["range"]["low"]) for r in ranged]
        p(f"Range: {len(ranged)} rows; width p10 {np.percentile(widths, 10):.0f}, median {np.median(widths):.0f}, p90 {np.percentile(widths, 90):.0f} semitones;"
          f" at most 35 wide {pct(share([w <= 35 for w in widths]))}; inside the benchmark's value grid {pct(share([r['stats']['range_in_grid'] for r in ranged]))}")
        p("  by length, width at most 35: " + ", ".join(
            f"{n}: {pct(share([w <= 35 for w, r in zip(widths, ranged) if r['length'] == n])).strip()}" for n in lengths))
    p("  rows that carry a range, by length: " + ", ".join(f"{n}: {sum(r['length'] == n for r in ranged)}" for n in lengths)
      + (f", other lengths: {sum(r['length'] not in lengths for r in ranged)}" if extra else ""))
    poly = [r for r in res if "polyphony" in r["params"]]
    p(f"Polyphony: {len(poly)} rows; " + ", ".join(
        f"limit {m}: {sum(r['params']['polyphony']['max'] == m for r in poly)}" for m in P.POLYPHONY_LIMITS)
      + f" (limit 1: {sum(bool(r['edit']) for r in poly)} top-line rows, "
        f"{sum(r['params']['polyphony']['max'] == 1 and not r['edit'] for r in poly)} unedited)")
    iv = [r for r in res if "intervals" in r["params"]]
    dist = Counter(d for r in iv for d in r["params"]["intervals"]["semitones"])
    p(f"Intervals: {len(iv)} rows; two distances banned {pct(share([len(r['params']['intervals']['semitones']) == 2 for r in iv]))};"
      " by distance " + ", ".join(f"{d}: {dist[d]}" for d in INTERVAL_CANDIDATES))
    words = Counter((f, t) for r in res for f, t in r["templates"].items())
    p("Wordings used (index per type; the last index, " + str(N_WORDINGS) + ", is benchmark-only): "
      + ", ".join(f"{f} {sorted(t for ff, t in words if ff == f)}" for f in P.FAMILIES))
    text = "\n".join(lines)
    print(text)
    if a.report:
        Path(a.report).expanduser().write_text(text + "\n", encoding="utf-8")
    if bad or dup or mixed or any(t >= N_WORDINGS for _, t in words):
        sys.exit("CHECK FAILED")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--captions", required=True)
    b.add_argument("--midi-root")
    b.add_argument("--tokens")
    b.add_argument("--meta")
    b.add_argument("--out", required=True)
    b.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS))
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--range-slack", type=int, default=3)
    b.add_argument("--range-max-width", type=int, default=60)
    b.add_argument("--range-mode", choices=["extent", "benchmark", "instrument"], default="extent")
    b.add_argument("--instrument-filter", action="store_true",
                   help="benchmark v3: only clips in which every instrument the caption lists plays at least 8 notes")
    b.add_argument("--range-cut-min", type=int, default=96, help="benchmark mode: shortest range-cut row in tokens; 0 = none")
    b.add_argument("--range-step", type=int, default=96, help="benchmark mode: range-cut rows are whole multiples of this")
    b.add_argument("--min-pairs", type=int, default=16)
    b.add_argument("--caption-only", type=float, default=0.10)
    b.add_argument("--combo-plan", help="a combo_plan.py file: state the combinations in the benchmark's proportions")
    b.add_argument("--val-share", type=float, default=0.05)
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--limit", type=int)
    c = sub.add_parser("check")
    c.add_argument("rows")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--workers", type=int, default=8)
    c.add_argument("--report")
    a = ap.parse_args()
    if a.cmd == "build":
        if bool(a.midi_root) == bool(a.tokens):
            ap.error("give one of --midi-root or --tokens")
        build(a)
    else:
        check(a)


if __name__ == "__main__":
    main()
