"""How many real clips can carry a benchmark-v0 label, by clip length.

For benchmark-style SFT the labels come from the music itself: a clip gets the constraint
sentences it already satisfies. This script counts, per clip length, how many clips have
such a label for each constraint type, using the benchmark's own value ranges.

  # real music: the opening of each MidiCaps train file
  python bench/sft/label_yield.py scan --captions bench/oscar/captions/midicaps_train10k_stripped_qwen38_27b.jsonl \
         --midi-root ~/scratch/midicaps --out yield_train10k.jsonl [--limit N] [--workers 8]
  # any MIDI files, or model outputs (jsonl with "id" and "tokens" as AMT ids), for comparison
  python bench/sft/label_yield.py scan --midi-glob "bench/structure_ref/*.mid" --out yield_ref.jsonl
  python bench/sft/label_yield.py scan --tokens bench/oscar/outputs/v0_main_p148/merged.jsonl --out yield_model.jsonl
  python bench/sft/label_yield.py report yield_train10k.jsonl [--json summary.json]

Clips
  A clip is the opening of a file as the model would see it in training: anticipation events
  with AMT's REST padding, shifted so the first event is at time 0, cut before 100 s (where
  AMT's time tokens end) and at 682 events = 2,046 tokens, the benchmark's sample length.
  This is how the team's caption -> MIDI replay rows are cut (relabel/capeval.py).
  Each clip is measured at every length in LENGTHS (events, i.e. tokens / 3; drums and RESTs
  count, as in the benchmark). A file with fewer events than a length is left out at that length.

What is measured (per clip and length)
  The notes are read by reward.py's own parsers. From them:
    gate        reward.py's gate: at least 16 pitched notes, at most 64 events at one onset
    key         pitch-class counts -> the diatonic scales that hold every note
    range       lowest and highest pitch -> the benchmark ranges (low A1-C3, width 20-35) that hold them
    polyphony   most notes sounding on one instrument -> the smallest of 1 / 4 / 8 that holds
    intervals   simultaneous pairs at each candidate distance -> the distances that never sound
  Also kept for bench/sft/yield_dist.py: the pitch counts from the lowest to the highest note ("ph"), and
  per instrument its program, notes and distinct onsets ("inst"; the onsets are what a top-line cut keeps).
  The polyphony and interval counts are numpy rewrites of the checkers. --verify-every K
  (default 25) runs the real checks from reward.py on every K-th clip, at every length, on the
  tightest passing value and on a failing one, and stops on any disagreement.
"""

import argparse
import glob
import json
import multiprocessing as mp
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "v0"))
sys.path.insert(0, str(HERE.parent / "v1"))
import check as v1  # noqa: E402
import reward  # noqa: E402
from prompts import POLYPHONY_LIMITS, RANGE_LOW, RANGE_WIDTH, n_pitched_instruments  # noqa: E402
from vocab import INTERVAL_CANDIDATES, KEYS, pitch_name, scale_pcs  # noqa: E402

MAX_EVENTS = 682                                  # 2,046 tokens, the benchmark's sample length
LENGTHS = (32, 64, 128, 192, 256, 384, 512, 682)  # events; x3 for tokens
MAX_TIME = 10_000                                 # AMT time tokens cover 0..100 s in 10 ms steps
TQ = v1.tol_q(1.0)                                # reward.py checks in seconds (beat_s 1.0)

KEY_SETS = {}                                     # pitch-class set -> its key names (relative/enharmonic share one)
for _t, _m in KEYS:
    KEY_SETS.setdefault(frozenset(scale_pcs(_t, _m)), []).append((_t, _m))
SCALES = sorted(KEY_SETS, key=sorted)
RANGES = [(lo, lo + w) for lo in range(RANGE_LOW[0], RANGE_LOW[1] + 1)
          for w in range(RANGE_WIDTH[0], RANGE_WIDTH[1] + 1)]


# --- clips --------------------------------------------------------------------

def clip_tokens(path, max_events=MAX_EVENTS):
    """AMT ids of the file's opening: REST-padded events from time 0, before 100 s, at most max_events
    (None: every event before 100 s; the default clip is a prefix of that)."""
    from anticipation import ops
    from anticipation.convert import midi_to_events
    ev = ops.pad(midi_to_events(str(path)))
    if not ev:
        return []
    t0 = min(ev[0::3])
    out = []
    for k in range(0, len(ev) if max_events is None else min(len(ev), 3 * max_events), 3):
        t = ev[k] - t0
        if t >= MAX_TIME:
            break
        out += [t, ev[k + 1], ev[k + 2]]
    return out


# --- measurements ---------------------------------------------------------------

def poly_stats(parts):
    """(most notes sounding on one instrument, (instrument, onset) points, points above each limit).
    Same counting as reward.check_polyphony_per_instrument."""
    worst = points = 0
    over = {m: 0 for m in POLYPHONY_LIMITS}
    for notes in parts.values():
        s = np.array([n.start for n in notes])
        e = np.array([n.end for n in notes])
        p = np.array([n.pitch for n in notes])
        u = np.unique(s)
        sounding = (s[:, None] <= u[None, :] + v1.EPS) & (e[:, None] > u[None, :] + TQ)
        by_pitch = np.zeros((128, len(u)), np.int32)
        np.add.at(by_pitch, p, sounding)
        c = (by_pitch > 0).sum(0)
        worst = max(worst, int(c.max()))
        points += len(u)
        for m in over:
            over[m] += int((c > m).sum())
    return worst, points, over


def interval_stats(notes):
    """(simultaneous pairs, pairs at each candidate distance). Same pairs as v1.check_intervals."""
    if len(notes) < 2:
        return 0, {d: 0 for d in INTERVAL_CANDIDATES}
    s = np.array([n.start for n in notes])
    e = np.array([n.end for n in notes])
    p = np.array([n.pitch for n in notes])
    # both of the checker's tests, in its float arithmetic: its loop stops at the first later note b with
    # b.start >= a.end - tq (rows are a, columns b), then skips pairs overlapping by tq or less
    together = (s[None, :] < e[:, None] - TQ) & \
               ((np.minimum(e[:, None], e[None, :]) - np.maximum(s[:, None], s[None, :])) > TQ)
    dist = np.abs(p[:, None] - p[None, :])
    counts = np.bincount(dist[np.triu(together, 1) & (dist > 0)], minlength=128)
    return int(counts.sum()), {d: int(counts[d]) for d in INTERVAL_CANDIDATES}


def range_fit(row):
    """(largest share of the clip's notes inside one benchmark range as is, that range's low pitch,
    largest share inside any window as wide as the benchmark's widest range)."""
    ph = np.zeros(128 + RANGE_WIDTH[1], np.int64)
    ph[row["pmin"]:row["pmin"] + len(row["ph"])] = row["ph"]
    inside = np.convolve(ph, np.ones(RANGE_WIDTH[1] + 1, np.int64))[RANGE_WIDTH[1]:]   # inside[lo] = notes in lo..lo+35
    lows = np.arange(RANGE_LOW[0], RANGE_LOW[1] + 1)
    best = int(lows[np.argmax(inside[lows])])
    return float(inside[best] / ph.sum()), best, float(inside.max() / ph.sum())


def measure(tokens):
    notes, last, _ = reward.parse_tokens(tokens)
    parts = reward.parse_parts(tokens)
    crowd = reward.max_onset_events(tokens)
    row = {"n_events": len(tokens) // 3, "n_pitched": len(notes), "n_parts": len(parts),
           "last_onset_s": round(last, 2), "crowd": crowd,
           "gate": len(notes) >= reward.MIN_NOTES and crowd <= reward.MAX_ONSET_EVENTS}
    if not notes:
        return row
    pitches = [n.pitch for n in notes]
    worst, points, over = poly_stats(parts)
    pairs, iv = interval_stats(notes)
    row.update(pcs=np.bincount(np.array(pitches) % 12, minlength=12).tolist(),
               pmin=min(pitches), pmax=max(pitches),
               ph=np.bincount(np.array(pitches), minlength=128)[min(pitches):max(pitches) + 1].tolist(),
               inst=[[prog, len(ns), len({n.start for n in ns})] for prog, ns in sorted(parts.items())],
               poly_worst=worst, poly_points=points, poly_over=[over[m] for m in POLYPHONY_LIMITS],
               iv_pairs=pairs, iv=[iv[d] for d in INTERVAL_CANDIDATES])
    return row


def verify(tokens, row):
    """The real checks from reward.py must agree with `row` on a passing and a failing value."""
    notes, _, _ = reward.parse_tokens(tokens)
    parts = reward.parse_parts(tokens)
    item = {"params": {"polyphony": {"max": 8, "scope": "instrument"}}, "window_s": None}
    assert reward.score(tokens, item)["gate"] == row["gate"], "gate"
    if not notes:
        return 1
    n = 1
    used = {i for i, c in enumerate(row["pcs"]) if c}
    for sc in SCALES:
        tonic, mode = KEY_SETS[sc][0]
        ok, part, _ = reward.run_check("key", {"tonic": tonic, "mode": mode}, notes, parts)
        assert ok == (used <= sc), "key"
        assert abs(part - sum(row["pcs"][i] for i in sc) / sum(row["pcs"])) < 1e-9, "key partial"
        n += 1
    lo, hi = row["pmin"], row["pmax"]
    for a, b in ((lo, hi), (lo + 1, hi), (lo, hi - 1)):
        if a <= b:
            ok = reward.run_check("range", {"low": pitch_name(a), "high": pitch_name(b)}, notes, parts)[0]
            assert ok == ((a, b) == (lo, hi)), "range"
            n += 1
    fit, best, moved = range_fit(row)
    part = reward.run_check("range", {"low": pitch_name(best), "high": pitch_name(best + RANGE_WIDTH[1])}, notes, parts)[1]
    assert abs(part - fit) < 1e-9 and fit <= moved + 1e-12 and (fit == 1.0) == any(a <= lo and hi <= b for a, b in RANGES), "range partial"
    assert sum(row["ph"]) == sum(row["pcs"]) == len(notes), "pitch counts"
    assert sum(i[2] for i in row["inst"]) == row["poly_points"], "onsets per instrument"
    n += 3
    w = row["poly_worst"]
    for m, k in zip(POLYPHONY_LIMITS, row["poly_over"]):
        ok, part, _ = reward.run_check("polyphony", {"max": m, "scope": "instrument"}, notes, parts)
        assert ok == (w <= m), "polyphony"
        assert abs(part - (1 - k / row["poly_points"])) < 1e-9, "polyphony partial"
        n += 1
    if w > 1:
        assert not reward.run_check("polyphony", {"max": w - 1, "scope": "instrument"}, notes, parts)[0], "polyphony tight"
    assert reward.run_check("polyphony", {"max": w, "scope": "instrument"}, notes, parts)[0], "polyphony worst"
    for d, c in zip(INTERVAL_CANDIDATES, row["iv"]):
        ok, part, _ = reward.run_check("intervals", {"semitones": [d]}, notes, parts)
        assert ok == (c == 0), "intervals"
        assert abs(part - (1 - c / row["iv_pairs"] if row["iv_pairs"] else 1.0)) < 1e-9, "intervals partial"
        n += 1
    return n


def scan_one(job):
    cid, source, meta, check = job
    try:
        tokens = clip_tokens(source) if isinstance(source, str) else list(source)[:3 * MAX_EVENTS]
    except Exception as ex:  # anticipation cannot read some files
        return {"id": cid, "error": f"{type(ex).__name__}: {ex}"[:200], **meta}
    total = len(tokens) // 3
    out = {"id": cid, "events": total, **meta, "len": {}, "verified": 0}
    for n in LENGTHS:
        if total < n:
            break
        row = measure(tokens[:3 * n])
        if check:
            out["verified"] += verify(tokens[:3 * n], row)
        out["len"][str(n)] = row
    return out


def scan(a):
    jobs = []
    if a.captions:
        root = Path(a.midi_root).expanduser()
        for line in open(a.captions, encoding="utf-8"):
            c = json.loads(line)
            jobs.append((c["caption_id"], str(root / c["location"]), {"caption_pitched": n_pitched_instruments(c)}))
    elif a.midi_glob:
        jobs = [(Path(p).stem, p, {}) for p in sorted(glob.glob(a.midi_glob))]
    else:
        for line in open(a.tokens, encoding="utf-8"):
            o = json.loads(line)
            jobs.append((o["id"], o["tokens"], {}))
    jobs = jobs[:a.limit] if a.limit else jobs
    jobs = [(*j, bool(a.verify_every) and i % a.verify_every == 0) for i, j in enumerate(jobs)]
    done = errors = verified = 0
    with open(a.out, "w", encoding="utf-8") as fh:
        if a.workers > 1:
            pool = mp.Pool(a.workers)
            results = pool.imap_unordered(scan_one, jobs, chunksize=8)
        else:
            results = map(scan_one, jobs)
        for r in results:
            fh.write(json.dumps(r) + "\n")
            done += 1
            errors += "error" in r
            verified += r.get("verified", 0)
            if done % 500 == 0:
                print(f"{done}/{len(jobs)} clips, {errors} unreadable", flush=True)
    print(f"wrote {done} clips to {a.out}: {errors} unreadable, {verified} checks agreed with reward.py")


# --- report ---------------------------------------------------------------------

def labels(row):
    """What labels a measured clip can carry, and how often a random benchmark value would pass on it."""
    used = {i for i, c in enumerate(row["pcs"]) if c}
    fits = [sc for sc in SCALES if used <= sc]
    best = max(sum(row["pcs"][i] for i in sc) for sc in SCALES) / sum(row["pcs"])
    lo, hi = row["pmin"], row["pmax"]
    holding = sum(a <= lo and hi <= b for a, b in RANGES)
    absent = sum(c == 0 for c in row["iv"])
    n_iv = len(INTERVAL_CANDIDATES)
    return {
        "key": bool(fits), "key_one": len(fits) == 1, "key_best": best,
        "key_chance": sum(len(KEY_SETS[sc]) for sc in fits) / len(KEYS),
        "range": holding > 0, "range_shift": hi - lo <= RANGE_WIDTH[1], "span": hi - lo,
        "range_chance": holding / len(RANGES),
        "poly": {m: row["poly_worst"] <= m for m in POLYPHONY_LIMITS}, "poly_worst": row["poly_worst"],
        "iv1": absent >= 1, "iv2": absent >= 2, "iv_none": row["iv_pairs"] == 0,
        "iv_absent": [c == 0 for c in row["iv"]],
        "iv_chance": 0.5 * absent / n_iv + 0.5 * comb(absent, 2) / comb(n_iv, 2),
    }


def summarize(rows):
    clips = [r for r in rows if "error" not in r]
    out = {"files": len(rows), "unreadable": len(rows) - len(clips), "lengths": {}}
    for n in LENGTHS:
        ms = [r["len"][str(n)] for r in clips if str(n) in r["len"]]
        caps = [r["caption_pitched"] == 1 for r in clips if str(n) in r["len"] and "caption_pitched" in r]
        if not ms:
            continue
        ok = [m["gate"] and "pcs" in m for m in ms]
        ls = [labels(m) if g else None for m, g in zip(ms, ok)]
        good = [x for x in ls if x]
        share = lambda f: float(sum(f(x) for x in good) / len(ms))          # of all clips this long; gate required
        mean = lambda f: float(np.mean([f(x) for x in good])) if good else 0.0
        solo = [m["n_parts"] == 1 for m, g in zip(ms, ok) if g]
        s = {"clips": len(ms), "gate": float(np.mean(ok)),
             "last_onset_s_median": float(np.median([m["last_onset_s"] for m in ms])),
             "pitched_median": float(np.median([m["n_pitched"] for m in ms])),
             "key": share(lambda x: x["key"]), "key_one_scale": share(lambda x: x["key_one"]),
             "key_99": share(lambda x: x["key_best"] >= 0.99), "key_95": share(lambda x: x["key_best"] >= 0.95),
             "key_90": share(lambda x: x["key_best"] >= 0.90), "key_best_median": float(np.median([x["key_best"] for x in good])) if good else 0.0,
             "key_chance": mean(lambda x: x["key_chance"]),
             "range": share(lambda x: x["range"]), "range_shift": share(lambda x: x["range_shift"]),
             "span_median": float(np.median([x["span"] for x in good])) if good else 0.0,
             "range_chance": mean(lambda x: x["range_chance"]),
             **{f"poly{m}": share(lambda x, m=m: x["poly"][m]) for m in POLYPHONY_LIMITS},
             "solo_clips": float(sum(solo) / len(ms)),
             "poly1_solo": float(np.mean([x["poly"][1] for x, so in zip(good, solo) if so])) if any(solo) else None,
             "solo_captions": float(np.mean(caps)) if caps else None,
             "poly_worst_median": float(np.median([x["poly_worst"] for x in good])) if good else 0.0,
             "iv1": share(lambda x: x["iv1"]), "iv2": share(lambda x: x["iv2"]), "iv_no_pairs": share(lambda x: x["iv_none"]),
             "iv_absent": {str(d): share(lambda x, i=i: x["iv_absent"][i]) for i, d in enumerate(INTERVAL_CANDIDATES)},
             "iv_chance": mean(lambda x: x["iv_chance"]),
             "all4": share(lambda x: x["key"] and x["range"] and x["poly"][8] and x["iv1"]),
             "all4_shift": share(lambda x: x["key"] and x["range_shift"] and x["poly"][8] and x["iv1"]),
             "all4_poly4": share(lambda x: x["key"] and x["range_shift"] and x["poly"][4] and x["iv1"]),
             "any": share(lambda x: x["key"] or x["range_shift"] or x["poly"][8] or x["iv1"])}
        out["lengths"][str(n)] = s
    return out


MEDIANS = {"pitched", "last_s", "span med", "worst med"}   # columns that are medians, not shares


def table(title, summary, cols, note=None):
    print(f"\n{title}")
    print(f"{'events':>7s} {'tokens':>7s} {'clips':>7s} " + " ".join(f"{h:>{max(9, len(h))}s}" for h, _ in cols))
    for n, s in summary["lengths"].items():
        cells = []
        for h, k in cols:
            v = k(s)   # shares print with 3 decimals, medians (keys ending in _median) with 1
            text = "-" if v is None else format(v, ".1f" if h in MEDIANS else ".3f")
            cells.append(f"{text:>{max(9, len(h))}s}")
        print(f"{n:>7s} {3 * int(n):7d} {s['clips']:7d} " + " ".join(cells))
    if note:
        print(note)


def report(a):
    rows = [json.loads(line) for line in open(a.stats, encoding="utf-8")]
    s = summarize(rows)
    print(f"{s['files']} files, {s['unreadable']} unreadable. Shares are of all clips with at least that many events;"
          " a clip that fails the gate carries no label.")
    table("Clips", s, [("gate", lambda x: x["gate"]), ("pitched", lambda x: x["pitched_median"]),
                       ("last_s", lambda x: x["last_onset_s_median"]), ("solo", lambda x: x["solo_clips"])],
          "pitched: median pitched notes. last_s: median last onset. solo: share of clips with one pitched instrument.")
    table("Key: every note inside one diatonic scale", s,
          [("label", lambda x: x["key"]), ("one scale", lambda x: x["key_one_scale"]), (">=99%", lambda x: x["key_99"]),
           (">=95%", lambda x: x["key_95"]), (">=90%", lambda x: x["key_90"]), ("best med", lambda x: x["key_best_median"]),
           ("random", lambda x: x["key_chance"])],
          "label: some key holds every note. one scale: exactly one does. >=99% etc: best scale holds that share of notes."
          " random: a random benchmark key passes.")
    table("Range: low A1-C3, width 20-35 semitones", s,
          [("label", lambda x: x["range"]), ("if moved", lambda x: x["range_shift"]), ("span med", lambda x: x["span_median"]),
           ("random", lambda x: x["range_chance"])],
          "label: some benchmark range holds every note as is. if moved: after transposing the whole clip (span <= 35)."
          " random: a random benchmark range passes.")
    table("Polyphony per instrument", s,
          [("<=1", lambda x: x["poly1"]), ("<=4", lambda x: x["poly4"]), ("<=8", lambda x: x["poly8"]),
           ("<=1 solo", lambda x: x["poly1_solo"]), ("worst med", lambda x: x["poly_worst_median"])],
          "<=1 solo: among clips with one pitched instrument. worst med: median of the most notes sounding on one instrument.")
    table("Intervals: candidate distances " + ", ".join(map(str, INTERVAL_CANDIDATES)), s,
          [(">=1 free", lambda x: x["iv1"]), (">=2 free", lambda x: x["iv2"]), ("no pairs", lambda x: x["iv_no_pairs"]),
           *[(f"no {d}", lambda x, d=d: x["iv_absent"][str(d)]) for d in INTERVAL_CANDIDATES],
           ("random", lambda x: x["iv_chance"])],
          ">=1 free: at least one candidate distance never sounds. no pairs: no two notes sound together at all."
          " random: a random benchmark ban passes.")
    table("Combined", s,
          [("all 4", lambda x: x["all4"]), ("all 4 moved", lambda x: x["all4_shift"]),
           ("moved, <=4", lambda x: x["all4_poly4"]), ("any", lambda x: x["any"])],
          "all 4: key + range + polyphony <= 8 + one free distance, as is. moved: range after transposing."
          " moved, <=4: the same with polyphony <= 4. any: at least one type.")
    if a.json:
        Path(a.json).write_text(json.dumps(s, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("scan")
    sc.add_argument("--captions")
    sc.add_argument("--midi-root")
    sc.add_argument("--midi-glob")
    sc.add_argument("--tokens")
    sc.add_argument("--out", required=True)
    sc.add_argument("--limit", type=int)
    sc.add_argument("--workers", type=int, default=1)
    sc.add_argument("--verify-every", type=int, default=25)
    rp = sub.add_parser("report")
    rp.add_argument("stats")
    rp.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "scan":
        if sum(bool(x) for x in (a.captions, a.midi_glob, a.tokens)) != 1 or (a.captions and not a.midi_root):
            ap.error("give one of --captions (with --midi-root), --midi-glob or --tokens")
        scan(a)
    else:
        report(a)


if __name__ == "__main__":
    main()
