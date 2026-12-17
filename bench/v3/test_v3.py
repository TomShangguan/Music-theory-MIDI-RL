"""Self-tests for benchmark v3 (a range per named instrument).  python bench/v3/test_v3.py

Uses bench/v3/main.jsonl as generated (run prompts_v3.py main first) and the test captions.
"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v0"))
import prompts_v3 as P3  # noqa: E402
import reward as R  # noqa: E402

CAPTIONS = HERE.parent / "oscar" / "captions" / "midicaps_test_stripped_qwen38_27b.jsonl"
ITEMS = [json.loads(line) for line in open(HERE / "main.jsonl", encoding="utf-8")]
NEW = [it for it in ITEMS if "range" in it["families"]]


def tokens(notes, inst=0):
    """[(start_s, end_s, pitch)] -> AMT tokens, time-ordered, 10 ms resolution."""
    out = []
    for s, e, p in sorted(notes):
        out += [round(s * 100), 10000 + round((e - s) * 100), 11000 + 128 * inst + p]
    return out


def merge(*seqs):
    trip = [tuple(s[i:i + 3]) for s in seqs for i in range(0, len(s), 3)]
    return [x for t in sorted(trip) for x in t]


def line(pitches, inst, step=0.5, t0=0.0):
    return tokens([(t0 + i * step, t0 + (i + 1) * step, p) for i, p in enumerate(pitches)], inst)


def part(inst="piano", low="C3", high="G5"):
    kind = "window" if low and high else "floor" if low else "ceiling"
    return {"instrument": inst, "programs": list(P3.INSTRUMENTS[inst]["programs"]), "kind": kind, "low": low, "high": high}


def rng_item(*parts, **more):
    return {"params": {"range": {"parts": list(parts) or [part()]}, **more}, "window_s": None}


def test_items():
    v0 = {json.loads(line)["id"]: line for line in open(HERE.parent / "v0" / "main.jsonl", encoding="utf-8")}
    assert len(ITEMS) == 15000 and len(NEW) == 8000
    for it in ITEMS:
        if "range" not in it["families"]:
            assert json.loads(v0[it["id"]]) == it                    # the 7 other combinations are v0's rows
    caps = {c["caption_id"]: c for c in P3.load_captions(CAPTIONS)}
    seen, sizes = set(), Counter()
    for it in NEW:
        parts = it["params"]["range"]["parts"]
        named = caps[it["caption_id"]]["range_groups"]
        assert it["id"].startswith("v3_") and list(it["params"]) == it["families"] and list(it["params"]["range"]) == ["parts"]
        insts = [v["instrument"] for v in parts]
        assert 1 <= len(parts) <= len(named) and len(set(insts)) == len(insts) and set(insts) <= set(named)
        sizes[len(parts)] += 1
        if it["params"].get("polyphony", {}).get("max") == 1:
            assert caps[it["caption_id"]]["n_pitched"] <= 1 and len(parts) == 1    # a limit of 1 keeps its solo caption
        assert it["prompt"].startswith(it["caption"])
        for v, text in zip(parts, P3.range_sentences(it["params"]["range"], it["templates"]["range"])):
            t = P3.INSTRUMENTS[v["instrument"]]
            assert v["programs"] == list(t["programs"]) and text in it["prompt"] and v["instrument"] in text
            lo, hi = P3.bounds(v)
            if v["kind"] == "window":
                assert t["home"][0] <= lo and hi <= t["home"][1] and t["widths"][0] <= hi - lo <= t["widths"][1]
                assert t["playable"][0] <= lo and hi <= t["playable"][1]
            elif v["kind"] == "floor":
                assert v["high"] is None and t["floor"][0] <= lo <= t["floor"][1] and t["home"][1] - lo >= 12
            else:
                assert v["low"] is None and t["ceiling"][0] <= hi <= t["ceiling"][1] and hi - t["home"][0] >= 12
            seen.add((v["instrument"], v["kind"], it["templates"]["range"]))
    kinds = {(g, k) for g in P3.INSTRUMENTS for k in P3.kinds_of(g)}
    assert {(g, k) for g, k, _ in seen} == kinds and ("bass", "ceiling") not in kinds
    assert all((g, k, 3) in seen for g, k in kinds)                  # the held-out wording is used in the test split
    assert set(sizes) == {1, 2, 3, 4} and sizes[1] > sizes[2] > sizes[3] > sizes[4] > 0     # no cap on the number
    caps_list = P3.load_captions(CAPTIONS)
    again = P3.build_main(caps_list, 3, 0, "test")                   # same seed, same items
    assert [x for x in again if x["id"] == "v3_range_00002"][0] == [x for x in NEW if x["id"] == "v3_range_00002"][0]
    train = [P3.sample_item(("range",), caps_list, random.Random(k), "train") for k in range(300)]
    assert max(x["templates"]["range"] for x in train) == 2          # training never sees the held-out wording
    # the number of restricted instruments is even over 1..(named in the caption)
    four = [c for c in caps_list if len(c["range_groups"]) == 4][0]
    n = Counter(len(P3.sample_ranges(four["range_groups"], random.Random(k))["parts"]) for k in range(4000))
    assert set(n) == {1, 2, 3, 4} and all(850 < n[k] < 1150 for k in n), n
    return sizes


def test_check():
    it = rng_item(part("piano", "C3", "G5"))
    ok = line([60, 62, 64, 65, 67, 69, 71, 72] * 3, 0)
    r = R.score(ok, it)
    assert r["gate"] and r["all"] and r["checks"]["range"][1] == 1.0
    one_low = line([47] + [60, 62, 64, 65, 67, 69, 71] + [60] * 16, 0)             # one of 24 notes below C3
    r = R.score(one_low, it)
    assert not r["all"] and abs(r["checks"]["range"][1] - 23 / 24) < 1e-9
    assert not R.score(line([60] * 23 + [80], 0), it)["all"]                        # one note above G5
    assert R.score(line([48] * 12 + [79] * 12, 0), it)["all"]                       # the bounds themselves are inside
    # other instruments and drums are free
    free = merge(ok, line([30, 100] * 8, 40, t0=0.25), line([20] * 8, 128, t0=0.1))
    assert R.score(free, it)["all"]
    # every program the caption name can stand for counts as the instrument
    assert not R.score(merge(ok, line([100] * 8, 4, t0=0.25)), it)["all"]           # electric piano out of range
    assert R.score(line([60] * 24, 5), it)["all"]                                   # electric piano alone, in range
    # the instrument must play at least 8 notes
    absent = line([60] * 24, 40)
    r = R.score(absent, it)
    assert r["gate"] and not r["all"] and r["checks"]["range"][1] == 0.0
    assert not R.score(merge(absent, line([60] * 7, 0, t0=0.25)), it)["all"]
    assert R.score(merge(absent, line([60] * 8, 0, t0=0.25)), it)["all"]
    # one-sided limits
    floor = rng_item(part("piano", "C4", None))
    assert R.score(line([60] * 12 + [108] * 12, 0), floor)["all"] and not R.score(line([60] * 23 + [59], 0), floor)["all"]
    ceil = rng_item(part("bass", None, "E2"))
    assert R.score(line([40] * 12 + [20] * 12, 33), ceil)["all"] and not R.score(line([40] * 23 + [41], 33), ceil)["all"]
    # a sample that fails the gate fails
    assert not R.score(line([60] * 10, 0), it)["all"]
    # v0's whole-sample range is untouched
    old = {"params": {"range": {"low": "C3", "high": "G5"}}, "window_s": None}
    assert R.score(ok, old)["all"] and not R.score(free, old)["all"]


def test_several_instruments():
    two = rng_item(part("piano", "C4", None), part("bass", "E1", "E2"))
    piano, bass = line([60, 64, 67, 72] * 3, 0), line([28, 33, 40] * 4, 33, t0=0.25)
    r = R.score(merge(piano, bass), two)
    assert r["all"] and r["checks"]["range"][1] == 1.0
    # each instrument answers for its own range only: the bass is far below the piano's floor and passes
    assert not R.score(merge(piano, line([28, 33, 41] * 4, 33, t0=0.25)), two)["all"]        # 4 of 12 bass notes above E2
    r = R.score(merge(piano, line([28, 33, 41] * 4, 33, t0=0.25)), two)
    assert abs(r["checks"]["range"][1] - (1 + 8 / 12) / 2) < 1e-9                          # the mean of the two instruments
    # every restricted instrument must play: the piano alone fails, with half the partial score
    r = R.score(line([60, 64, 67, 72] * 6, 0), two)
    assert r["gate"] and not r["all"] and r["checks"]["range"][1] == 0.5
    assert not R.score(merge(piano, line([28] * 7, 33, t0=0.25)), two)["all"]              # 7 bass notes are not enough
    # a third, unrestricted instrument is free
    assert R.score(merge(piano, bass, line([100, 20] * 6, 26, t0=0.1)), two)["all"]
    # four at once
    four = rng_item(part("piano", "C3", "G5"), part("acoustic guitar", "E3", None), part("electric guitar", None, "E4"),
                    part("bass", "E1", "E2"))
    parts4 = [line([60] * 8, 0), line([55] * 8, 24, t0=0.1), line([52] * 8, 27, t0=0.2), line([30] * 8, 34, t0=0.3)]
    assert R.score(merge(*parts4), four)["all"]
    assert not R.score(merge(*parts4[:3], line([30] * 7 + [41], 34, t0=0.3)), four)["all"]


def test_witness_and_stops():
    n = Counter()
    for it in NEW[::4]:
        lines = P3.witness(it["params"])
        tk = merge(*(tokens(notes, prog) for notes, prog in lines))
        r = R.score(tk, it)
        assert r["all"], (it["id"], r["checks"])
        parts = it["params"]["range"]["parts"]
        assert len(lines) == len(parts)
        for v in parts:                                              # one note just outside breaks the range
            lo, hi = P3.bounds(v)
            bad = lo - 1 if v.get("low") else hi + 1
            r = R.score(merge(tk, tokens([(0.0, 0.2, bad)], v["programs"][0])), it)
            assert not r["checks"]["range"][0], it["id"]
        cut = tk[:R.stop_index(tk, 10)[0]]                          # scored at a 10 s stop like any v2 sample
        assert R.score(cut, it)["checks"]["range"][0], it["id"]
        n[len(parts)] += 1
    return n


def test_by_time_chance():
    import by_time as BT
    items = [rng_item(part("piano", "C3", "G5"), part("bass", "E1", "E2"), key={"tonic": "C", "mode": "major"}),
             rng_item(part("piano", "C4", None)), rng_item(part("bass", "A1", None)),
             {"params": {"range": {"low": "C3", "high": "G5"}, "key": {"tonic": "D", "mode": "minor"}}}]
    pool = BT.chance_pools(items)
    assert len(pool["range|piano"]) == 2 and len(pool["range|bass"]) == 2 and len(pool["range"]) == 1 and len(pool["key"]) == 2
    rng = random.Random(0)
    for _ in range(50):                                              # a chance range keeps the item's instruments
        c = BT.chance_value("range", items[0]["params"]["range"], pool, rng)
        assert [p["instrument"] for p in c["parts"]] == ["piano", "bass"]
    assert BT.chance_value("range", items[3]["params"]["range"], pool, rng) == {"low": "C3", "high": "G5"}


if __name__ == "__main__":
    sizes = test_items()
    test_check()
    test_several_instruments()
    n = test_witness_and_stops()
    test_by_time_chance()
    print(f"all v3 tests passed ({len(NEW)} range items checked: " + ", ".join(f"{sizes[k]} with {k}" for k in sorted(sizes))
          + f" instruments; {sum(n.values())} witnesses, " + ", ".join(f"{n[k]} with {k}" for k in sorted(n)) + ")")
