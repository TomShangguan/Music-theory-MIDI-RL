"""Self-tests for benchmark v0.  python bench/v0/test_v0.py

Uses the dev caption pool (captions_dev.jsonl), so it runs before the real
MidiCaps captions exist.
"""

import random
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import prompts as P  # noqa: E402
import reward as R  # noqa: E402
from vocab import parse_pitch, scale_pcs  # noqa: E402  (v1 vocab, put on the path by prompts)

CAPS = P.load_captions(HERE / "captions_dev.jsonl")
ITEMS = P.build_main(CAPS, 200, seed=0, split="test")


def tokens(notes, inst=0):
    """[(start_s, end_s, pitch)] -> AMT tokens, time-ordered, 10 ms resolution."""
    out = []
    for s, e, p in sorted(notes):
        out += [round(s * 100), 10000 + round((e - s) * 100), 11000 + 128 * inst + p]
    return out


def merge(*seqs):
    trip = [tuple(s[i:i + 3]) for s in seqs for i in range(0, len(s), 3)]
    return [x for t in sorted(trip) for x in t]


def bounds(params):
    if "range" in params:
        return parse_pitch(params["range"]["low"]), parse_pitch(params["range"]["high"])
    return 48, 72


def mutate(params, fam, notes):
    """Witness notes changed so that constraint `fam` is broken."""
    notes = list(notes)
    s, e, p = notes[3]
    lo, hi = bounds(params)
    pcs = set(scale_pcs(**params["key"])) if "key" in params else set(range(12))
    if fam == "key":
        notes[3] = (s, e, next(q for q in range(lo, hi + 1) if q % 12 not in pcs))
    elif fam == "range":
        notes[3] = (s, e, next(q for q in range(lo - 1, 0, -1) if q % 12 in pcs))
    elif fam == "polyphony":
        extra = [q for q in range(lo, hi + 1) if q % 12 in pcs and q != p][: params["polyphony"]["max"]]
        notes += [(s, e, q) for q in extra]
    elif fam == "intervals":
        d = params["intervals"]["semitones"][0]
        notes.append((s, e, p + d if p + d <= hi else p - d))
    return notes


def test_witness_passes():
    for it in ITEMS:
        r = R.score(tokens(P.witness(it["params"])), it)
        assert r["gate"] and r["all"], (it["id"], r)
        assert R.reward(tokens(P.witness(it["params"])), it, graded=True) == 1.0


def test_mutations_caught():
    n = 0
    for it in ITEMS:
        for fam in it["families"]:
            r = R.score(tokens(mutate(it["params"], fam, P.witness(it["params"]))), it)
            assert r["gate"] and not r["checks"][fam][0], (it["id"], fam, r["checks"][fam])
            assert r["checks"][fam][1] < 1     # intervals can be 0: the added pair is the only simultaneous one
            n += 1
    return n


def windowed(it, w=15.0):
    return dict(it, window_s=w)


def test_gate():
    it = next(i for i in ITEMS if i["combo"] == "polyphony")
    assert it["window_s"] is None                                            # default: whole sample
    w = P.witness(it["params"])
    assert not R.score([], it)["gate"]
    assert R.score([], it)["checks"]["polyphony"] == (
        False, 0.0, "gate: 0 pitched notes scored, last onset 0.0s, 0 events at one onset")
    assert not R.score(tokens(w[:R.MIN_NOTES - 2] + [(14.0, 14.5, w[0][2])]), it)["gate"]   # 15 notes: too few
    assert R.score(tokens(w[:R.MIN_NOTES - 1] + [(14.0, 14.5, w[0][2])]), it)["gate"]       # 16 notes: enough
    early = [x for x in w if x[0] < 11.5]
    assert len(early) >= R.MIN_NOTES and R.score(tokens(early), it)["gate"]   # whole sample: no reach rule
    crowd = lambda n: merge(tokens(w), tokens([(5.0, 5.1, 36)] * n, inst=128))
    assert R.score(crowd(R.MAX_ONSET_EVENTS - 1), it)["gate"]                 # 64 events at 5.0 s (1 is the witness note)
    r = R.score(crowd(R.MAX_ONSET_EVENTS), it)                                # 65: MIDI-LLM's invalid output
    assert not r["gate"] and r["max_onset_events"] == R.MAX_ONSET_EVENTS + 1
    # with a 15 s window the sample must also reach 12 s
    iw = windowed(it)
    assert not R.score(tokens(early), iw)["gate"]                             # stops before 12 s
    drums_late = merge(tokens(early), tokens([(13.0, 13.1, 36)], inst=128))
    assert R.score(drums_late, iw)["gate"]                       # drums still show the music went on


def test_window_and_drums():
    it = next(i for i in ITEMS if i["combo"] == "key+range")
    w = P.witness(it["params"])
    lo, _ = bounds(it["params"])
    assert not R.score(tokens(w + [(40.0, 40.5, lo - 1)]), it)["all"]      # whole sample: a late note counts
    iw = windowed(it)
    assert R.score(tokens(w + [(15.2, 15.6, lo - 1)]), iw)["all"]          # after the window: ignored
    assert not R.score(tokens(w + [(14.9, 15.6, lo - 1)]), iw)["all"]      # inside: counted
    drum = tokens([(1.0, 1.1, lo - 5), (2.0, 2.1, 37)], inst=128)
    assert R.score(merge(tokens(w), drum), it)["all"]                       # drums never count
    assert R.score(merge(tokens(w), drum), iw)["all"]


def test_malformed_and_partial_triples():
    it = next(i for i in ITEMS if i["combo"] == "key")
    t = tokens(P.witness(it["params"]))
    bad = t[:6] + [10005, 10005, 10005] + t[6:] + [7, 10010]               # one bad triple + a cut-off note
    r = R.score(bad, it)
    assert r["malformed"] == 3 and r["all"]                                 # 3 stray tokens skipped
    shifted = t[:9] + [10020] + t[9:]                                       # one stray token mid-sequence
    r = R.score(shifted, it)
    assert r["malformed"] == 1 and r["all"] and r["n_notes"] == len(t) // 3   # later notes still aligned
    rests = merge(t, [500, 10000, R.REST, 1450, 10000, R.REST])            # AMT gap padding
    r = R.score(rests, it)
    assert r["malformed"] == 0 and r["all"] and r["n_notes"] == len(t) // 3
    early = tokens([x for x in P.witness(it["params"]) if x[0] < 11.5])
    assert not R.score(merge(early, [1300, 10000, R.REST]), windowed(it))["gate"]   # a rest is not music reaching 13 s


def test_nesting():
    small = P.build_main(CAPS, 50, seed=0, split="test")
    big = {x["id"]: x for x in P.build_main(CAPS, 100, seed=0, split="test")}
    assert all(big[x["id"]] == x for x in small)


def test_pairing_and_wording():
    caps = {c["caption_id"]: c for c in CAPS}
    used, limits = set(), {}
    for it in ITEMS:
        p = it["params"]
        if "polyphony" in p:
            m, n = p["polyphony"]["max"], caps[it["caption_id"]]["n_pitched"]
            assert m in P.POLYPHONY_LIMITS and (m > 1 or n == 1)       # a limit of 1 only on solo captions
            limits.setdefault("intervals" in p, set()).add(m)
    assert limits == {False: {1, 4, 8}, True: {4, 8}}                  # never 1 with banned intervals
    big = [dict(c, caption_id=f"big_{j}", n_pitched=6) for j, c in enumerate(CAPS[:3])]
    its = [P.sample_item(("polyphony",), big + CAPS, random.Random(j)) for j in range(100)]
    assert any(i["params"]["polyphony"]["max"] == 4 and i["caption_id"].startswith("big") for i in its)  # 6 instruments, 4 each
    for it in ITEMS:
        assert "{" not in it["prompt"] and it["prompt"].startswith(it["caption"])
        used |= {(f, t) for f, t in it["templates"].items()}
    assert len(used) == 4 * 4                                       # every wording of every type appears
    train = P.build_main(CAPS, 100, seed=0, split="train")
    assert max(t for it in train for t in it["templates"].values()) == 2   # held-out wording never in train


def test_polyphony_per_instrument():
    assert all("instrument" in t.lower() for t in P.TEMPLATES["polyphony"] + P.TEMPLATES["polyphony1"])
    poly = [i for i in ITEMS if i["combo"] == "polyphony"]
    assert all(i["params"]["polyphony"]["scope"] == "instrument" for i in poly)
    it = next(i for i in poly if i["params"]["polyphony"]["max"] >= 2)
    m = it["params"]["polyphony"]["max"]
    old = dict(it, params={"polyphony": {"max": m}})          # older item files: all instruments together
    w = P.witness(it["params"])                               # one line on program 0, pitches 48..72
    s, e, _ = w[3]
    chord = lambda n, inst: tokens([(s, e, 80 + j) for j in range(n)], inst=inst)
    ok = merge(tokens(w), chord(m, 1))                        # m notes on program 1 while program 0 plays
    assert R.score(ok, it)["all"] and not R.score(ok, old)["all"]
    r = R.score(merge(tokens(w), chord(m + 1, 1)), it)        # one voice too many on program 1
    assert not r["all"] and 0 < r["checks"]["polyphony"][1] < 1 and "program 1" in r["checks"]["polyphony"][2]
    assert R.score(merge(tokens(w), chord(m + 1, 128)), it)["all"]   # drums never count

    mono = next(i for i in poly if i["params"]["polyphony"]["max"] == 1)
    w = P.witness(mono["params"])
    two_lines = merge(tokens(w), tokens([(a, b, p + 12) for a, b, p in w], inst=33))
    assert R.score(two_lines, mono)["all"]                    # every instrument monophonic: passes
    assert not R.score(two_lines, dict(mono, params={"polyphony": {"max": 1}}))["all"]   # the old global count fails it
    assert R.score(merge(tokens(w), tokens(w, inst=40)), mono)["all"]   # unison doubling on two instruments
    assert R.score(merge(tokens(w), tokens(w)), mono)["all"]            # an exact duplicate note counts once
    s, e, p = w[5]
    assert not R.score(merge(tokens(w), tokens([(s, e, p + 7)])), mono)["all"]   # a second note on program 0


def test_counts():
    assert len(P.COMBOS) == 15 and len(ITEMS) == 15 * 200
    assert {c["caption_id"]: c["n_pitched"] for c in CAPS} == {
        "dev_00": 2, "dev_01": 2, "dev_02": 1, "dev_03": 1, "dev_04": 1, "dev_05": 4, "dev_06": 1, "dev_07": 3}


def test_time_stop():
    """by_time.cut: generation ends at the first event that starts at or after the stop time."""
    import by_time as BT
    ev = lambda t, pitch=60: [round(t * 100), 10050, 11000 + pitch]
    rest = lambda t: [round(t * 100), 10000, 27512]
    seq = ev(0) + ev(5) + ev(14.99) + ev(15.0) + ev(16) + ev(14.5) + rest(14.0)
    assert BT.cut(seq, 15) == (9, 1)              # the three events before 15 s; one note after the cut starts earlier
    assert BT.cut(seq, 20) == (len(seq), 0)       # never reaches 20 s: the whole sample
    assert BT.cut(ev(0) + rest(15.0) + ev(15.5), 15) == (3, 0)        # a rest at the stop time ends it too
    assert BT.cut([10050] + ev(0) + ev(15.0), 15) == (4, 0)           # a stray token is skipped, not counted
    # one sample, all stops: the cut prefix is scored like a whole sample, and "full" is the whole sample
    item = {"params": {"key": {"tonic": "C", "mode": "major"}}, "k": 1, "combo": "key"}
    in_key = [x for i in range(40) for x in ev(i * 0.5, 60 + (0, 2, 4, 5, 7)[i % 5])]       # 20 s of C major
    off = [x for i in range(20) for x in ev(20 + i * 0.5, 61)]                               # then C sharp
    res, extra = BT.work((in_key + off, item, {"key": {"tonic": "D", "mode": "major"}}, [15, 20, None]))
    assert [r[3] for r in res] == [True, True, False] and [r[1] for r in res] == [30, 40, 60]
    assert [e[0] for e in extra] == [True, True, False] and all(e[2] for e in extra)        # cut twice; a single line


if __name__ == "__main__":
    test_time_stop()
    test_counts()
    test_witness_passes()
    n = test_mutations_caught()
    test_gate()
    test_window_and_drums()
    test_malformed_and_partial_triples()
    test_nesting()
    test_pairing_and_wording()
    test_polyphony_per_instrument()
    print(f"all v0 tests passed ({len(ITEMS)} witnesses, {n} single-constraint mutations)")
