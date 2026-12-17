"""Self-tests for bench/sft/build_sft.py.  python bench/sft/test_build_sft.py   (no MIDI files or anticipation needed)"""

import itertools
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import build_sft as B  # noqa: E402
import combo_plan as CP  # noqa: E402
import label_yield as LY  # noqa: E402
import prompts as P  # noqa: E402
import reward as R  # noqa: E402
from vocab import parse_pitch, scale_pcs  # noqa: E402

REST = (R.DUR_OFFSET, R.REST)
CAP = {"caption_id": "abc123", "stripped": "A calm solo piano piece", "n_pitched": 1, "location": "x/abc123.mid"}


def toks(notes):
    """[(tick, duration ticks, program or 128, pitch)] -> AMT tokens in (time, program, pitch) order."""
    return [x for t, d, i, p in sorted(notes, key=lambda n: (n[0], n[2], n[3])) for x in (t, R.DUR_OFFSET + d, R.NOTE_OFFSET + 128 * i + p)]


def test_rest_pad():
    ev = [(0, R.DUR_OFFSET + 10, 11060), (250, R.DUR_OFFSET + 10, 11062), (350, R.DUR_OFFSET + 10, 11064)]
    assert B.rest_pad(ev) == [ev[0], (100, *REST), (200, *REST), ev[1], ev[2]]      # 350 is exactly 1 s later: no REST
    assert B.rest_pad([(100, R.DUR_OFFSET + 1, 11060)]) == [(100, R.DUR_OFFSET + 1, 11060)]   # 1.00 s of silence: none
    # a clip of a file that starts with silence keeps its REST at time 0
    clip = [0, *REST, 100, *REST, 150, R.DUR_OFFSET + 5, 11060]
    assert B.rebuild(*B.strip_rests(clip)) == clip
    plain = toks([(0, 50, 0, 60), (40, 50, 0, 64), (300, 20, 128, 36)])
    padded = B.rebuild(*B.strip_rests(plain))
    assert padded == plain[:6] + [140, *REST, 240, *REST] + plain[6:]


def test_rest_pad_is_anticipations():
    try:
        from anticipation import ops
    except ImportError:
        print("   (anticipation is not installed here: comparison with its ops.pad skipped)")
        return
    rng = random.Random(5)
    for _ in range(300):
        ev = sorted((rng.randrange(0, 9000), R.DUR_OFFSET + rng.randrange(0, 500), R.NOTE_OFFSET + rng.randrange(0, 128 * 129))
                    for _ in range(rng.randrange(1, 60)))
        assert [x for e in B.rest_pad(ev) for x in e] == ops.pad([x for e in ev for x in e])


def test_top_line():
    notes = [(0, 200, 0, 72),      # melody note, held for 2 s
             (0, 50, 0, 48),       # bass under it at the same onset: dropped
             (50, 50, 0, 55),      # accompaniment under the held note: dropped
             (100, 50, 0, 76),     # a higher note while 72 still sounds: kept, and 72 is cut to 1 s
             (150, 30, 0, 60),     # starts exactly where 76 ends: kept
             (160, 100, 0, 60),    # the same pitch again while it sounds: kept, the first is cut to 0.1 s
             (500, 40, 0, 67),     # after a gap of over 1 s: kept, with RESTs in between
             (20, 10, 128, 36)]    # a drum hit: untouched
    out = B.triples(B.top_line(toks(notes)))
    assert out == [(0, R.DUR_OFFSET + 100, 11072), (20, R.DUR_OFFSET + 10, R.NOTE_OFFSET + 128 * 128 + 36),
                   (100, R.DUR_OFFSET + 50, 11076), (150, R.DUR_OFFSET + 10, 11060), (160, R.DUR_OFFSET + 100, 11060),
                   (260, *REST), (360, *REST), (460, *REST), (500, R.DUR_OFFSET + 40, 11067)], out
    flat = [x for e in out for x in e]
    parts = R.parse_parts(flat)
    assert R.check_polyphony_per_instrument(parts, {"max": 1})[0]
    assert not R.check_polyphony_per_instrument(R.parse_parts(toks(notes)), {"max": 1})[0]


def test_top_line_random():
    rng = random.Random(1)
    for _ in range(200):
        notes = [(rng.randrange(0, 3000), rng.randrange(0, 300), 0, rng.randrange(36, 96)) for _ in range(rng.randrange(1, 120))]
        notes += [(rng.randrange(0, 3000), 10, 128, 38) for _ in range(rng.randrange(0, 10))]
        src = B.rebuild(*B.strip_rests(toks(notes)))
        out = B.top_line(src)
        ok, _, detail = R.check_polyphony_per_instrument(R.parse_parts(out), {"max": 1})
        assert ok, detail
        ev, src_ev = B.triples(out), B.triples(src)
        assert [e for e in ev if B.is_drum(e)] == [e for e in src_ev if B.is_drum(e)]
        times = [e[0] for e in ev]
        assert times == sorted(times) and all(b - a <= B.REST_STEP for a, b in zip([0] + times, times))
        assert B.rebuild(*B.strip_rests(out)) == out                    # RESTs sit where AMT would put them
        kept = [(e[0], e[2]) for e in ev if e[2] != R.REST and not B.is_drum(e)]
        assert set(kept) <= {(e[0], e[2]) for e in src_ev}             # nothing new, nothing moved
        first = min(n[0] for n in notes if n[2] == 0)
        assert kept[0] == (first, R.NOTE_OFFSET + max(n[3] for n in notes if n[2] == 0 and n[0] == first))


def test_parse_key():
    assert B.parse_key("Ab major") == (8, "major") and B.parse_key("f# Minor") == (6, "minor")
    assert B.parse_key(None) is None and B.parse_key("unknown") is None


def test_key_name():
    rng = random.Random(0)
    cmaj = frozenset(scale_pcs("C", "major"))
    assert {B.key_name([cmaj], (9, "minor"), rng) for _ in range(20)} == {("A", "minor", "midicaps")}
    assert {B.key_name([cmaj], (2, "major"), rng)[:2] for _ in range(200)} == {("C", "major"), ("A", "minor")}   # MidiCaps' key does not fit
    assert {B.key_name([cmaj], None, rng)[2] for _ in range(20)} == {"fit"}
    dflat = frozenset(scale_pcs("Db", "major"))
    assert {B.key_name([dflat], (1, "major"), rng)[:2] for _ in range(200)} == {("C#", "major"), ("Db", "major")}  # both spellings


def clips():
    """Clips of different kinds: (tokens, what to expect)."""
    rng = random.Random(3)
    c_major = [60, 62, 64, 65, 67, 69, 71, 72]
    chords = [(40 * i, 38, 0, p) for i in range(40) for p in (c_major[i % 7], c_major[i % 7] + 4 if i % 7 in (0, 3, 4) else c_major[i % 7] + 3, c_major[i % 7] + 7)]
    yield "triads", toks(chords)
    yield "line", toks([(30 * i, 28, 73, rng.choice(c_major)) for i in range(80)])
    yield "chromatic", toks([(25 * i, 60, 0, 48 + (7 * i) % 30) for i in range(120)])
    yield "two parts", toks([(30 * i, 28, 0, rng.choice(c_major)) for i in range(60)] + [(60 * i, 55, 33, 36 + rng.choice((0, 5, 7))) for i in range(30)])
    yield "wide", toks([(30 * i, 28, 0, 30 + (61 * i) % 62) for i in range(80)])          # spans 61 semitones
    yield "edge", toks([(30 * i, 28, 0, 46 + (59 * i) % 61) for i in range(80)])          # spans exactly 60
    yield "effects", toks([(30 * i, 28, 0, (10, 60, 62, 64)[i % 4]) for i in range(80)])  # a note below the piano


def test_rows():
    o = {"lengths": [96, 192], "seed": 0, "slack": 3, "max_width": 60, "min_pairs": 16, "caption_only": 0.1, "val_share": 0.05}
    seen = set()
    for name, tk in clips():
        for seed in range(40):
            res = B.build_one(({**CAP, "caption_id": f"{name}{seed}"}, tk, (0, "major"), {**o, "seed": seed}))
            assert not res["diag"].get("own_label_fail"), (name, res["diag"])
            for row in res["rows"]:
                s = B.verdict(row["tokens"], row)
                assert s["gate"] and s["all"], (name, row["prompt"], s["checks"])
                assert len(row["tokens"]) == row["length"] and row["window_s"] is None
                assert all(t < B.N_WORDINGS for t in row["templates"].values())            # no benchmark-only wording
                assert row["prompt"].startswith("A calm solo piano piece.") and row["k"] == len(row["families"]) == len(row["params"])
                assert (row["prompt"] == row["caption"]) == (row["k"] == 0)
                seen.add((name, row["edit"], row["combo"]))
                if "range" in row["params"]:
                    lo, hi = parse_pitch(row["params"]["range"]["low"]), parse_pitch(row["params"]["range"]["high"])
                    m = LY.measure(row["tokens"])
                    assert 0 <= m["pmin"] - lo <= 3 and 0 <= hi - m["pmax"] <= 3 and hi - lo <= 60 and 21 <= lo and hi <= 108
                    assert name not in ("wide", "effects"), (name, row["params"]["range"])
                if "polyphony" in row["params"]:
                    m = LY.measure(row["tokens"])["poly_worst"]
                    assert row["params"]["polyphony"]["max"] == next(x for x in P.POLYPHONY_LIMITS if m <= x)
                if row["edit"]:
                    assert "polyphony" in row["params"] and row["params"]["polyphony"]["max"] == 1 and "intervals" not in row["params"]
                if name == "chromatic":
                    assert "key" not in row["params"]
                if name == "line":
                    assert "intervals" not in row["params"]                                # no notes sound together
    assert any(n == "edge" and "range" in c for n, _, c in seen), "a clip spanning exactly 60 semitones keeps its range label"
    kinds = {(n, e) for n, e, _ in seen}
    assert ("triads", "top_line") in kinds and ("line", "top_line") in kinds and ("two parts", "top_line") not in kinds, kinds
    assert any(c == "caption" for _, _, c in seen) and any(c == "key+range+polyphony+intervals" for _, _, c in seen), seen


def test_range_value():
    rng = random.Random(2)
    assert B.range_value(40, 76, rng) is None and B.range_value(20, 40, rng) is None and B.range_value(90, 109, rng) is None
    for pmin, pmax in [(40, 75), (33, 68), (48, 83), (60, 60), (45, 50), (21, 30), (28, 60), (72, 96), (100, 108), (49, 70), (36, 84 - 13)]:
        got = {B.range_value(pmin, pmax, rng) for _ in range(600)}
        assert all(lo <= pmin and pmax <= hi and 20 <= hi - lo <= 35 and 21 <= lo and hi <= 108 for lo, hi in got), (pmin, pmax)
        own = {(lo, hi) for lo, hi in LY.RANGES if lo <= pmin and pmax <= hi}          # the benchmark's ranges that hold the clip
        # only the benchmark's own ranges when any holds the clip (most of them turn up in 600 draws); none of them otherwise
        assert (got <= own and len(got) > 0.8 * len(own)) if own else not any(B.in_grid(*r) for r in got), (pmin, pmax, len(got), len(own))
    assert B.range_value(40, 75, rng) == (40, 75) and len({B.range_value(28, 60, rng) for _ in range(600)}) == 10   # off the grid (low below A1): widths 32..35, 1 + 2 + 3 + 4 places


def test_fit_length():
    line = [(30 * i, 28, 0, 48 + i % 30) for i in range(100)]                             # C3 and 29 semitones up
    assert B.fit_length(toks(line)) == 300
    assert B.fit_length(toks(line + [(3100, 28, 0, 84), (3200, 28, 0, 60)])) == 300       # 36 above the lowest: the opening ends before it
    assert B.fit_length(toks(line + [(3100, 28, 0, 83)])) == 303                          # exactly 35: fits
    assert B.fit_length(toks(line + [(3100, 28, 128, 100), (3200, 28, 0, 60)])) == 306    # a drum hit is no pitch
    assert B.fit_length(toks([(0, 28, 0, 60), (1, 28, 0, 20)] + [(t + 5, d, i, p) for t, d, i, p in line])) == 3   # below the piano
    assert B.fit_length([0, *REST, 100, *REST] + toks([(150, 28, 0, 60)])) == 9           # RESTs count as events of the opening


def test_rows_benchmark_range():
    o = {"lengths": [192, 384], "seed": 0, "slack": 3, "max_width": 60, "min_pairs": 16, "caption_only": 0.1, "val_share": 0.05,
         "range_mode": "benchmark", "range_cut": 96, "range_step": 96}
    rng = random.Random(4)
    widening = [(30 * i, 28, 0, 50 + rng.randrange(25)) for i in range(110)] + [(3300 + 30 * i, 28, 0, 50 + rng.randrange(60)) for i in range(60)]
    low = [(30 * i, 28, 33, 26 + rng.randrange(20)) for i in range(140)]                 # a bass line below A1: fits no benchmark range
    cases = {"widening": toks(widening), "low": toks(low), "narrow": toks([(30 * i, 28, 0, 60 + i % 12) for i in range(140)]),
             **{name: tk for name, tk in clips() if name in ("wide", "effects", "triads", "two parts")}}
    seen = set()
    for name, tk in cases.items():
        fit = B.fit_length(tk[:3 * LY.MAX_EVENTS])
        for seed in range(40):
            res = B.build_one(({**CAP, "caption_id": f"{name}{seed}"}, tk, (0, "major"), {**o, "seed": seed}))
            assert not res["diag"].get("own_label_fail") and not res["diag"].get("range_cut_without_label"), (name, res["diag"])
            assert len({r["id"] for r in res["rows"]}) == len(res["rows"])
            for row in res["rows"]:
                s = B.verdict(row["tokens"], row)
                assert s["gate"] and s["all"] and len(row["tokens"]) == row["length"], (name, row["prompt"], s["checks"])
                m = LY.measure(row["tokens"])
                fits = m["pmax"] - m["pmin"] <= 35 and 21 <= m["pmin"] and m["pmax"] <= 108
                assert ("range" in row["stats"]["true"]) == fits, (name, row["length"])   # a wider clip never has a range label
                if "range" in row["params"]:
                    lo, hi = parse_pitch(row["params"]["range"]["low"]), parse_pitch(row["params"]["range"]["high"])
                    assert lo <= m["pmin"] and m["pmax"] <= hi and 20 <= hi - lo <= 35 and 21 <= lo and hi <= 108
                    assert row["stats"]["range_in_grid"] == B.in_grid(lo, hi) == (name != "low"), (name, lo, hi)
                if not row["edit"]:
                    assert row["stats"]["range_fit"] == fit
                    own = fit if fit == 2046 else fit // 96 * 96
                    assert (row["cut"] == "range") == (row["length"] == own), (name, row["length"], fit)
                    assert row["length"] in o["lengths"] or row["cut"] == "range"
                if row["cut"]:
                    assert "range" in row["params"], (name, row["prompt"])                 # the range-cut row always says its range
                seen.add((name, row["edit"], row["length"], row["cut"], "range" in row["params"]))
    plain = {(n, length, cut, has) for n, edit, length, cut, has in seen if not edit}
    assert ("widening", 288, "range", True) in plain and ("widening", 192, None, True) in plain and ("widening", 192, None, False) in plain
    assert not any(n == "widening" and length == 384 and has for n, length, cut, has in plain)       # 384 tokens no longer fit
    assert ("narrow", 384, "range", True) in plain and not any(n == "narrow" and length not in (192, 384) for n, length, _, _ in plain)
    assert ("low", 384, "range", True) in plain                                            # one of the lengths: that row carries it
    assert not any(has or cut for n, _, cut, has in plain if n in ("wide", "effects")), "a clip that never fits has no range row"
    assert any(edit and cut for _, edit, _, cut, _ in seen), "top-line rows have a range-cut row too"


def test_extent_rows_unchanged():
    """The old range rule (sft_v1, sft_v2) still gives the same rows, without the new fields."""
    o = {"lengths": [96, 192], "seed": 0, "slack": 3, "max_width": 60, "min_pairs": 16, "caption_only": 0.1, "val_share": 0.05}
    for name, tk in clips():
        rows = B.build_one(({**CAP, "caption_id": name}, tk, (0, "major"), o))["rows"]
        again = B.build_one(({**CAP, "caption_id": name}, tk, (0, "major"), {**o, "range_mode": "extent"}))["rows"]
        assert rows == again and all("cut" not in r and "range_fit" not in r["stats"] for r in rows)
        assert {r["length"] for r in rows} <= {96, 192}


def test_combo_plan():
    assert CP.class_key({"range": 1, "key": 1, "polyphony": 1}, 1, ("polyphony",)) == "key+range+polyphony|one|polyphony"
    assert CP.class_key([], None, ()) == "||" and CP.class_key(["polyphony"], 4, ()) == "polyphony||"
    assert CP.can_state(("key", "polyphony"), False, (), ("key",)) and not CP.can_state(("key",), False, (), ("key", "range"))
    assert not CP.can_state(("key", "polyphony"), True, ("polyphony",), ("key",))                     # a top-line row states polyphony
    assert not CP.can_state(("polyphony", "intervals"), True, (), ("polyphony", "intervals"))        # limit 1 never comes with intervals
    assert CP.can_state(("polyphony", "intervals"), True, (), ("intervals",)) and CP.can_state(("polyphony", "intervals"), False, (), ("polyphony", "intervals"))
    rng = random.Random(0)
    probs = [["key", 0.2], ["key+range", 0.3], [CP.CAPTION, 0.1], [CP.DROP, 0.4]]
    got = Counter(None if x is None else tuple(x) for x in (CP.draw(probs, rng) for _ in range(20000)))
    assert abs(got[("key",)] - 4000) < 300 and abs(got[("key", "range")] - 6000) < 300 and abs(got[()] - 2000) < 200 and abs(got[None] - 8000) < 300
    assert CP.draw(None, rng) is None and CP.draw([["key", 1.0]], rng) == ["key"] and CP.draw([[CP.CAPTION, 1.0]], rng) == []
    cols = CP.columns()                              # 15 combinations; the 4 with polyphony and no intervals have a limit-1 third
    assert len(cols) == 19 and abs(sum(w for _, _, w in cols) - 15) < 1e-9 and abs(sum(w for _, part, w in cols if part == "one") - 4 / 3) < 1e-9
    assert [c for c, part, _ in cols if part == "one"] == [("polyphony",), ("key", "polyphony"), ("range", "polyphony"), ("key", "range", "polyphony")]
    # 1,500 clips where everything holds (limit above 1) and 400 top lines in a key and a range
    classes = [(tuple(P.FAMILIES), False, ()), (("key", "range", "polyphony"), True, ("polyphony",))]
    counts = np.array([1500.0, 400.0])
    try:
        best = CP.max_n(classes, counts, cols)
    except ImportError:                              # no scipy here: the plan is made where there is one
        best = 1500 / (15 - 4 / 3)
    assert abs(best - 1500 / (15 - 4 / 3)) < 1e-6    # the top lines fill the limit-1 thirds; the other clips everything else
    quotas = np.array([100 * w for _, _, w in cols] + [50, 1900 - 1500 - 50])
    x, _, err = CP.spread(classes, counts, cols, quotas)
    assert err < 1e-6 and np.allclose(x.sum(0), quotas, rtol=1e-5) and np.allclose(x.sum(1), counts)
    assert all(x[i, j] == 0 for i, c in enumerate(classes) for j, col in enumerate(cols) if not CP.fits(c, col)) and x[1, -2] == 0


def test_rows_combo_plan():
    """With a plan a row states what its class draws: a true combination with the forced types in it, or nothing, or it is left out."""
    o = {"lengths": [192, 384], "seed": 0, "slack": 3, "max_width": 60, "min_pairs": 16, "caption_only": 0.1, "val_share": 0.05,
         "range_mode": "benchmark", "range_cut": 96, "range_step": 96}
    plans = {"largest": {}, "smallest": {}, "mixed": {}}
    for k in range(5):
        for true in itertools.combinations(P.FAMILIES, k):
            for one in (False, True):
                for forced in [(), ("polyphony",), ("range",), ("polyphony", "range")]:
                    if not set(forced) <= set(true) or (one and "polyphony" not in true):
                        continue
                    ok = [P.combo_name(c) for c in P.COMBOS if CP.can_state(true, one, forced, c)]
                    key = CP.class_key(true, 1 if one else 4 if "polyphony" in true else None, forced)
                    plans["largest"][key] = [[ok[-1], 1.0]] if ok else [[CP.DROP, 1.0]]
                    plans["smallest"][key] = [[ok[0], 1.0]] if ok else [[CP.CAPTION, 1.0]]
                    plans["mixed"][key] = ([[c, (0.8 if forced else 0.6) / len(ok)] for c in ok] + ([] if forced else [[CP.CAPTION, 0.2]])
                                           + [[CP.DROP, 0.2]]) if ok else [[CP.DROP, 1.0]]
    rng = random.Random(4)
    widening = [(30 * i, 28, 0, 50 + rng.randrange(25)) for i in range(110)] + [(3300 + 30 * i, 28, 0, 50 + rng.randrange(60)) for i in range(60)]
    cases = {"widening": toks(widening), **{name: tk for name, tk in clips() if name in ("triads", "line", "two parts", "wide", "chromatic")}}
    seen, n_rows = set(), Counter()
    for kind, plan in plans.items():
        for name, tk in cases.items():
            for seed in range(30):
                res = B.build_one(({**CAP, "caption_id": f"{name}{seed}"}, tk, (0, "major"), {**o, "seed": seed, "plan": plan}))
                assert not res["diag"].get("own_label_fail") and not res["diag"].get("class_not_in_plan"), (kind, name, res["diag"])
                n_rows[kind] += len(res["rows"])
                for row in res["rows"]:
                    s = B.verdict(row["tokens"], row)
                    true, fams = row["stats"]["true"], row["families"]
                    assert s["gate"] and s["all"] and set(fams) <= set(true) and row["k"] == len(fams), (kind, name, row["prompt"])
                    one = row["params"].get("polyphony", {}).get("max") == 1
                    assert not (one and "intervals" in fams), (kind, name, row["prompt"])
                    forced = (("polyphony",) if row["edit"] else ()) + (("range",) if row["cut"] and row["length"] not in o["lengths"] else ())
                    assert set(forced) <= set(fams), (kind, name, row["id"], fams)
                    limit = 1 if row["edit"] else next((x for x in P.POLYPHONY_LIMITS if row["stats"]["poly_worst"] <= x), None)
                    ok = [P.combo_name(c) for c in P.COMBOS if CP.can_state(true, limit == 1, forced, c)]
                    if kind == "largest":
                        assert row["combo"] == ok[-1], (name, row["id"], row["combo"], ok)
                    if kind == "smallest":
                        assert row["combo"] == (ok[0] if ok else "caption"), (name, row["id"], row["combo"], ok)
                    seen.add((kind, name, bool(row["edit"]), row["combo"]))
    assert ("largest", "triads", False, "range+polyphony+intervals") in seen and ("largest", "triads", True, "key+range+polyphony") in seen, seen
    assert ("smallest", "triads", False, "range") in seen and ("smallest", "triads", True, "range+polyphony") in seen, seen   # its top line is a range-cut row
    assert ("largest", "two parts", False, "key+intervals") in seen, seen     # every part is one line: polyphony and intervals are not stated together
    assert ("smallest", "wide", False, "polyphony") in seen and not any(n == "wide" and "range" in c for _, n, _, c in seen), seen
    assert any(k == "mixed" and c == "caption" for k, _, _, c in seen) and 0.7 * n_rows["smallest"] < n_rows["mixed"] < 0.9 * n_rows["smallest"]
    res = B.build_one(({**CAP, "caption_id": "triads0"}, cases["triads"], (0, "major"), {**o, "plan": {}}))
    assert not res["rows"] and res["diag"]["class_not_in_plan"] > 0          # a class the plan does not know gives no row


def test_instrument_range_options():
    """Every range offered holds the part, and it is exactly the benchmark's ranges that do."""
    rng = random.Random(7)
    for inst, t in B.P3.INSTRUMENTS.items():
        every = {"window": [(a, a + w) for w in range(t["widths"][0], t["widths"][1] + 1) for a in range(t["home"][0], t["home"][1] - w + 1)],
                 "floor": [(f, None) for f in range(t["floor"][0], t["floor"][1] + 1)],
                 "ceiling": [(None, c) for c in range(t["ceiling"][0], t["ceiling"][1] + 1)] if t["ceiling"] else []}
        for _ in range(300):
            pmin = rng.randrange(t["playable"][0] - 3, t["playable"][1])
            pmax = rng.randrange(pmin, min(pmin + 50, 127))
            got = B.instrument_range_options(inst, pmin, pmax)
            want = {k: [(lo, hi) for lo, hi in v if (lo is None or lo <= pmin) and (hi is None or pmax <= hi)] for k, v in every.items()}
            assert {k: sorted(v, key=str) for k, v in got.items()} == {k: sorted(v, key=str) for k, v in want.items() if v}, (inst, pmin, pmax)
    assert set(B.instrument_range_options("piano", 55, 67)) == {"window", "floor", "ceiling"}
    assert B.instrument_range_options("piano", 36, 85) == {} and set(B.instrument_range_options("bass", 28, 35)) == {"window"}
    assert set(B.instrument_range_options("piano", 30, 65)) == {"ceiling"}        # below the home range: only "never above" holds


def band_clip(piano=(55, 67), bass=(36, 43), bass_from=0, drums=True, sax=False, n=260):
    """A piano line (program 0), a bass line (33) that enters at tick bass_from, drum hits and, if asked, a saxophone."""
    c_major = [p for p in range(21, 109) if p % 12 in (0, 2, 4, 5, 7, 9, 11)]
    in_c = lambda lo, hi: [p for p in c_major if lo <= p <= hi]
    pp, bp = in_c(*piano), in_c(*bass)
    notes = [(30 * i, 28, 0, pp[(5 * i) % len(pp)] if i % 9 else (piano[0] if i % 2 else piano[1])) for i in range(n)]
    notes += [(bass_from + 60 * i + 5, 50, 33, bp[i % len(bp)]) for i in range(n // 2)]
    if drums:
        notes += [(60 * i + 10, 5, 128, 36) for i in range(n // 2)]
    if sax:
        notes += [(90 * i + 15, 80, 65, 60 + (7 * i) % 12) for i in range(n // 3)]
    return toks(notes)


BAND = {**CAP, "stripped": "A song with piano, electric bass and drums", "n_pitched": 2,
        "instrument_summary": ["Piano", "Electric Bass", "Drums"]}


def test_rows_instrument():
    """sft_v5: only clips in which every listed instrument plays; a range per instrument, for 1 to all that can carry one."""
    o = {"lengths": [192, 384], "seed": 0, "slack": 3, "max_width": 60, "min_pairs": 16, "caption_only": 0.1, "val_share": 0.05,
         "range_mode": "instrument", "instrument_filter": True}
    cases = {"band": (BAND, band_clip()), "late bass": (BAND, band_clip(bass_from=900)), "no drums": (BAND, band_clip(drums=False)),
             "with sax": (BAND, band_clip(sax=True)), "wide piano": (BAND, band_clip(piano=(30, 100))),
             "nothing listed": ({**CAP, "instrument_summary": []}, band_clip()),
             "violin": ({**CAP, "instrument_summary": ["Violin"]}, toks([(30 * i, 28, 40, 60 + i % 12) for i in range(200)])),
             "solo piano": ({**CAP, "instrument_summary": ["Piano"]}, toks([(40 * i, 38, 0, p) for i in range(100) for p in (60 + i % 5, 64 + i % 5)]))}
    seen, sizes = set(), Counter()
    for name, (cap, tk) in cases.items():
        for seed in range(60):
            res = B.build_one(({**cap, "caption_id": f"{name}{seed}"}, tk, (0, "major"), {**o, "seed": seed}))
            assert not res["diag"].get("own_label_fail"), (name, res["diag"])
            if name == "no drums":
                assert not res["rows"] and res["diag"]["listed_instrument_missing_clip_192"] == 1 == res["diag"]["listed_instrument_missing_clip_384"]
            if name == "late bass":                                    # the bass comes in after the first 192 tokens
                assert {r["length"] for r in res["rows"]} == {384} and res["diag"]["listed_instrument_missing_clip_192"] == 1
            for row in res["rows"]:
                s = B.verdict(row["tokens"], row)
                assert s["gate"] and s["all"] and B.listed_play(row["tokens"], row), (name, row["prompt"], s["checks"])
                assert row["instruments"] == cap["instrument_summary"] and row["stats"]["listed"] == len(cap["instrument_summary"])
                assert "cut" not in row and all(t < B.N_WORDINGS for t in row["templates"].values())
                can = row["stats"]["range_can"]
                assert ("range" in row["stats"]["true"]) == (can > 0)
                assert can == {"band": 2, "late bass": 2, "with sax": 2, "wide piano": 1, "nothing listed": 0, "violin": 0, "solo piano": 1}[name]
                if "range" in row["params"]:
                    parts = row["params"]["range"]["parts"]
                    insts = [x["instrument"] for x in parts]
                    assert 1 <= len(parts) <= can and len(set(insts)) == len(insts) and set(insts) <= {"piano", "bass"}
                    assert name != "wide piano" or insts == ["bass"]          # a part no benchmark range holds gets no sentence
                    for x, text in zip(parts, B.P3.range_sentences(row["params"]["range"], row["templates"]["range"])):
                        t = B.P3.INSTRUMENTS[x["instrument"]]
                        lo, hi = B.P3.bounds(x)
                        assert text in row["prompt"] and x["programs"] == list(t["programs"])
                        if x["kind"] == "window":                              # the benchmark's own values, nothing else
                            assert t["home"][0] <= lo and hi <= t["home"][1] and t["widths"][0] <= hi - lo <= t["widths"][1]
                        elif x["kind"] == "floor":
                            assert x["high"] is None and t["floor"][0] <= lo <= t["floor"][1]
                        else:
                            assert x["low"] is None and t["ceiling"][0] <= hi <= t["ceiling"][1]
                        seen.add((name, x["instrument"], x["kind"]))
                    sizes[name, len(parts), tuple(sorted(insts))] += 1
                seen.add((name, row["edit"], row["combo"]))
    for inst, kinds in (("piano", ("window", "floor", "ceiling")), ("bass", ("window", "floor"))):
        assert all(("band", inst, k) in seen for k in kinds) and ("band", "bass", "ceiling") not in seen, seen
    # with two instruments that can carry a range: one or two sentences equally often, and either instrument alone
    one, two = sizes["band", 1, ("piano",)] + sizes["band", 1, ("bass",)], sizes["band", 2, ("bass", "piano")]
    assert sizes["band", 1, ("piano",)] > 5 and sizes["band", 1, ("bass",)] > 5 and 0.6 < one / two < 1.7, sizes
    assert ("with sax", None, "caption") in seen or any(n == "with sax" for n, _, _ in seen)        # an unlisted instrument does not matter
    assert not any(n in ("nothing listed", "violin") and "range" in str(c) for n, e, c in seen if e in (None, "top_line"))
    assert ("solo piano", "top_line", "range+polyphony") in seen or any(n == "solo piano" and e == "top_line" and "range" in c for n, e, c in seen)
    # without the filter the rows are there whatever plays, and carry no list
    res = B.build_one(({**BAND, "caption_id": "nd"}, cases["no drums"][1], (0, "major"), {**o, "instrument_filter": False}))
    assert len(res["rows"]) == 2 and all("instruments" not in r and B.listed_play(r["tokens"], r) for r in res["rows"])
    # a row cut shorter, as to_token_file.py does: the list is checked again
    row = B.build_one(({**BAND, "caption_id": "lb"}, cases["late bass"][1], (0, "major"), o))["rows"][0]
    assert B.listed_play(row["tokens"], row) and not B.listed_play(row["tokens"][:192], row)


def test_rows_instrument_combo_plan():
    """The combination plan works on the v3 range as on the old one: range is a type that is true or not."""
    o = {"lengths": [192, 384], "seed": 0, "slack": 3, "max_width": 60, "min_pairs": 16, "caption_only": 0.1, "val_share": 0.05,
         "range_mode": "instrument", "instrument_filter": True}
    plan = {}
    for k in range(5):
        for true in itertools.combinations(P.FAMILIES, k):
            for one in (False, True):
                for forced in [(), ("polyphony",)]:
                    if not set(forced) <= set(true) or (one and "polyphony" not in true):
                        continue
                    ok = [P.combo_name(c) for c in P.COMBOS if CP.can_state(true, one, forced, c)]
                    plan[CP.class_key(true, 1 if one else 4 if "polyphony" in true else None, forced)] = [[ok[-1], 1.0]] if ok else [[CP.DROP, 1.0]]
    combos = Counter()
    for seed in range(20):
        for cap, tk in ((BAND, band_clip()), (BAND, band_clip(piano=(30, 100), bass=(26, 60)))):
            res = B.build_one(({**cap, "caption_id": f"p{seed}{len(tk)}{tk[5]}"}, tk, (0, "major"), {**o, "seed": seed, "plan": plan}))
            assert not res["diag"].get("own_label_fail") and not res["diag"].get("class_not_in_plan"), res["diag"]
            for row in res["rows"]:
                assert ("range" in row["families"]) == ("range" in row["stats"]["true"])      # this plan states everything it can
                combos[row["combo"], "range" in row["stats"]["true"]] += 1
    assert any(has for (_, has), n in combos.items()) and any(not has for (_, has), n in combos.items()), combos


def test_split():
    ids = [f"{i:032x}" for i in range(4000)]
    val = sum(B.split_of(i, 0, 0.05) == "val" for i in ids)
    assert 140 <= val <= 260 and B.split_of(ids[7], 0, 0.05) == B.split_of(ids[7], 0, 0.05)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
