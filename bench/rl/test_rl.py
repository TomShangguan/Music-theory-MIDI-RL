"""CPU tests for the RL reward and the GRPO trainer (tiny random Llama, no vLLM).

  .venv/Scripts/python.exe bench/rl/test_rl.py      (needs torch + transformers)
The vLLM side (rollouts, adapter loading) is checked on Oscar with grpo.py --check_sync.
"""

import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v0"))
import prompts as P  # noqa: E402
import reward_rl as RL  # noqa: E402

R = RL.R
CAPS = P.load_captions(HERE.parent / "v0" / "captions_dev.jsonl")


def tokens(notes, inst=0):
    out = []
    for s, e, p in sorted(notes):
        out += [round(s * 100), 10000 + round((e - s) * 100), 11000 + 128 * inst + p]
    return out


def merge(*seqs):
    trip = [tuple(s[i:i + 3]) for s in seqs for i in range(0, len(s), 3)]
    return [x for t in sorted(trip) for x in t]


def item(params):
    return {"id": "t", "params": params, "window_s": None}


def chords(n_notes, size, pcs_from=(60, 64, 67, 71), step=0.5):
    """Block chords of `size` notes (C major tones, octave 4), one every `step` s, on program 0."""
    return [(i * step, (i + 1) * step, pcs_from[j]) for i in range(n_notes) for j in range(size)]


def test_reward():
    key = {"key": {"tonic": "C", "mode": "major"}}
    w = P.witness(key)
    r, info = RL.reward(tokens(w), item(key))
    assert r == 1.0 and "gate_why" not in info                               # a clean pass is worth 1
    drums = tokens([(i * 0.1, i * 0.1 + 0.05, 36) for i in range(200)], inst=128)
    r, info = RL.reward(merge(tokens(w), drums), item(key))
    assert r == 0.0 and info["gate_why"] == "drums"                            # 30 pitched of 230 events
    late = merge(tokens(w), tokens([(99.5, 99.6, 60)]))
    r, info = RL.reward(late, item(key))
    assert r == 0.0 and info["gate_why"] == "time_limit"
    r, info = RL.reward(tokens(w[:10]), item(key))
    assert r == 0.0 and info["gate_why"] == "benchmark"                        # 10 pitched notes

    floor = RL.base_stats()["texture_floor"]["0"]                              # piano family
    assert 1.5 < floor < 3
    poly = lambda m: {"polyphony": {"max": m, "scope": "instrument"}}
    line = tokens(chords(32, 1))
    triads = tokens(chords(32, 3))
    r1, i1 = RL.reward(line, item(poly(4)))
    r3, i3 = RL.reward(triads, item(poly(4)))
    assert i1["all"] and i3["all"] and i3["fill"] == 1.0 and abs(i1["fill"] - 1 / floor) < 1e-6
    assert r3 == 1.0 and 0.5 < r1 < r3                                         # a thin pass earns less
    rv, iv = RL.reward(tokens(chords(32, 4)), item(poly(3)))                   # 4-note chords, limit 3
    assert not iv["all"] and rv < 0.5 < r1                                     # violating < any pass
    r, i = RL.reward(line, item(poly(1)))
    assert r == 1.0 and i["fill"] == 1.0                                       # limit 1: target 1
    bass = tokens([(a, b, p - 24) for a, b, p in chords(32, 1)], inst=33)
    r, i = RL.reward(bass, item(poly(4)))
    assert i["fill"] == 1.0                                                    # bass floor is 1
    iv = {"intervals": {"semitones": [1]}}
    r_thin, _ = RL.reward(line, item(iv))
    r_full, _ = RL.reward(triads, item(iv))                                    # C-E-G has no minor 2nd
    assert r_full == 1.0 and r_thin < r_full
    cap = {"instrument_summary": ["Piano", "Electric Bass", "Drums"], "instrument_numbers_sorted": [0, 33, 128, 0, 48]}
    assert RL.caption_families(cap) == {0, 4}
    assert RL.instrument_recall(line, cap) == 0.5 and RL.instrument_recall(merge(line, bass), cap) == 1.0

    # requested minus chance (since 2026-11-28), with the note-length and pitch-variety guards
    st = RL.base_stats()
    ch = lambda p, g: {"intervals": {"pass": p, "partial": g}}
    scale = [60, 62, 64, 65, 67, 69, 71]
    rich = [(i * 0.5, i * 0.5 + d, scale[(i + j) % 7] + (12 if (i + j) % 7 < i % 7 else 0))
            for i in range(35) for j, d in ((0, 0.5), (2, 0.5), (4, 0.5))]      # the seven triads of C major, in turn
    r, i = RL.reward(tokens(rich), item(iv), ch(1.0, 1.0))
    assert i["all"] and i["fill"] == i["len_guard"] == i["var_guard"] == 1.0 and abs(i["variety"] - 7) < 1e-6
    assert abs(r - 0.5) < 1e-9                                 # passes whatever is banned: worth no more than ignoring the prompt
    r, i = RL.reward(tokens(rich), item(iv), ch(0.2, 0.9))
    assert abs(r - (0.5 + 0.5 * (1 - 0.55))) < 1e-9 and i["chance"] == {"intervals": [0.2, 0.9]}   # fits this prompt, not the others
    # the guards scale the gap between pass and chance pass: no gap, nothing to scale; a gap is worth less
    g3 = 3 / st["variety_floor"]
    r3, i3 = RL.reward(triads, item(iv), ch(1.0, 1.0))         # one chord repeated: 3 pitch classes
    assert abs(i3["variety"] - 3) < 1e-6 and abs(i3["var_guard"] - g3) < 1e-9 and abs(r3 - 0.5) < 1e-9
    assert abs(RL.reward(triads, item(iv), ch(0.2, 0.9))[0] - (0.5 + 0.5 * (0.05 + 0.5 * g3 * 0.8))) < 1e-9
    short = tokens([(a, a + 0.05, p) for a, b, p in rich])
    gl = 0.05 / st["note_len_floor"]
    rs, i_s = RL.reward(short, item(iv), ch(0.2, 0.9))
    assert abs(i_s["len_guard"] - gl) < 1e-6 and i_s["fill"] == 1.0 and abs(rs - (0.5 + 0.5 * (0.05 + 0.5 * gl * 0.8))) < 1e-6
    fail = merge(tokens(rich), tokens([(0.0, 0.5, 61)]))       # one C#-C clash: fails the ban on 1
    rf, i_f = RL.reward(fail, item(iv), ch(0.6, 0.99))
    assert not i_f["all"] and rf < 0.5                         # failing where most prompts would pass: below 0.5
    key_ch = {"key": {"pass": 0.5, "partial": 0.9}}
    r, i = RL.reward(short, item(key), key_ch)                 # key: the length guard does not apply, variety does
    assert abs(r - (0.5 + 0.5 * (1 - 0.7))) < 1e-9
    one = tokens([(k * 0.2, k * 0.2 + 0.05, scale[k % 7]) for k in range(70)])
    pch = lambda m: (item(poly(m)), {"polyphony": {"pass": 0.5, "partial": 0.9}})
    r1 = RL.reward(one, *pch(1))[0]
    assert abs(r1 - (0.5 + 0.5 * (0.05 + 0.25))) < 1e-9        # limit 1: short notes are how one line is played
    assert 0.5 < RL.reward(one, *pch(4))[0] < r1               # limit 4: a thin, short way of keeping it is worth less
    r, i = RL.reward(tokens(w[:10]), item(key), key_ch)
    assert r == 0.0 and i["gate_why"] == "benchmark" and i["chance"] == {"key": [0.5, 0.9]}


def test_credit():
    import json
    import numpy as np
    import credit as C
    T, D, NT = C.TIME, C.DUR, C.NOTE
    iv = lambda *d: item({"intervals": {"semitones": list(d)}})

    # Cmaj9 as one chord, major 7ths banned: only C and B are blamed, the note written second more
    chord = [(0.0, 1.0, p) for p in (60, 64, 67, 71, 74)]                      # C E G B D, written low to high
    tk = tokens(chord)
    p = C.penalties(tk, iv(11))["intervals"]
    pen = p["pen"].reshape(-1, 3)
    assert p["count"] == 1 and p["total"] == 10 and abs(p["note_sum"] - 1) < 1e-6
    assert np.allclose(pen[0], [0.25, 0, 0.25]) and np.allclose(pen[3], [0.75, 0, 0.75])   # C first, B second
    assert not pen[[1, 2, 4]].any()                                            # E, G, D: nothing
    p = C.penalties(tk, iv(11), intervals="group")["intervals"]
    assert np.allclose(p["pen"].reshape(-1, 3), [[0.2, 0, 0.2]] * 5) and abs(p["note_sum"] - 1) < 1e-6
    tk = tokens([(0.0, 1.0, 71, )]) + tokens([(0.0, 1.0, 60)])                 # same chord pair, B written first
    pen = C.penalties(tk, iv(11))["intervals"]["pen"].reshape(-1, 3)
    assert np.allclose(pen[0], [0.25, 0, 0.25]) and np.allclose(pen[1], [0.75, 0, 0.75])

    # a held C meets a new B: C pays through its duration and pitch, B through its start time and pitch
    pen = C.penalties(tokens([(0.0, 2.0, 60), (1.0, 2.0, 71)]), iv(11))["intervals"]["pen"].reshape(-1, 3)
    assert np.allclose(pen[0], [0, 0.25, 0.25]) and np.allclose(pen[1], [0.75, 0, 0.75])
    # the C stops as the B starts, or overlaps it by 20 ms: not sounding together, no penalty
    for end in (1.0, 1.02):
        p = C.penalties(tokens([(0.0, end, 60), (1.0, 2.0, 71)]), iv(11))["intervals"]
        assert p["count"] == 0 and not p["pen"].any()
    assert C.penalties(tokens([(0.0, 1.04, 60), (1.0, 2.0, 71)]), iv(11))["intervals"]["count"] == 1
    # an octave more is another distance
    assert C.penalties(tokens([(0.0, 1.0, 60), (0.0, 1.0, 83)]), iv(11))["intervals"]["count"] == 0

    # polyphony: everything sounding on that instrument shares; a held note pays through its duration only
    poly = lambda m: item({"polyphony": {"max": m, "scope": "instrument"}})
    p = C.penalties(tokens([(0.0, 2.0, 60), (1.0, 2.0, 64), (1.0, 2.0, 67)]), poly(2))["polyphony"]
    pen = p["pen"].reshape(-1, 3)
    assert p["count"] == 1 and p["total"] == 2
    assert np.allclose(pen[0], [0, 1 / 3, 0]) and np.allclose(pen[1:], [[1 / 3, 0, 1 / 3]] * 2)
    other = tokens([(1.0, 2.0, 72)], inst=40)                                  # another instrument does not count
    assert C.penalties(merge(tokens([(0.0, 2.0, 60), (1.0, 2.0, 64)]), other), poly(2))["polyphony"]["count"] == 0
    assert C.penalties(tokens([(0.0, 1.0, 60), (1.0, 2.0, 64), (1.0, 2.0, 67)]), poly(2))["polyphony"]["count"] == 0

    # key and range: the note token only; drums are never eligible; a doubled note is blamed on both tokens
    p = C.penalties(tokens([(0.0, 1.0, 60), (1.0, 2.0, 61)]), item({"key": {"tonic": "C", "mode": "major"}}))["key"]
    assert np.allclose(p["pen"], [0, 0, 0, 0, 0, 1]) and list(p["cls"]) == [-1, -1, NT, -1, -1, NT]
    tk = merge(tokens([(0.0, 1.0, 30)]), tokens([(0.0, 1.0, 30)], inst=40), tokens([(0.0, 1.0, 36)], inst=128))
    p = C.penalties(tk, item({"range": {"low": "C3", "high": "C5"}}))["range"]
    assert p["count"] == 1 and p["total"] == 1 and p["pen"][2] == 1 and p["pen"][5] == 1 and p["cls"][8] == -1

    # on real rollouts the blame adds up to the benchmark's own counts, in both interval modes
    rows = [json.loads(line) for f in ("step_00001.jsonl", "step_00041.jsonl")
            for line in open(HERE / "runs" / "rl_basic" / f, encoding="utf-8")]
    seen = set()
    for r in rows:
        it = {"params": r["params"], "window_s": None}
        sc = R.score(r["tokens"], it)
        for mode in ("pair", "group"):
            for f, p in C.penalties(r["tokens"], it, intervals=mode).items():
                assert len(p["pen"]) == len(r["tokens"]) and (p["pen"][p["cls"] < 0] == 0).all()
                assert abs(p["note_sum"] - p["count"]) < 1e-6 * max(1, p["count"])
                if sc["gate"]:
                    part = 1 - p["count"] / p["total"] if p["total"] else 1.0
                    assert abs(part - sc["checks"][f][1]) < 1e-9 and (p["count"] == 0) == sc["checks"][f][0], (f, r["id"])
                    seen.add(f)
    assert seen == set(RL.FAMILIES)

    # advantages: blamed tokens go down, clean eligible tokens up; mean 0 per class; gated samples get none
    it = iv(11)
    clean = tokens([(0.0, 1.0, p) for p in (60, 64, 67, 72, 74)])
    pens = [C.penalties(t, it) for t in (tokens(chord), clean, tokens(chord), clean)]
    adv, stats = C.advantages(pens, [it], 4, [False, False, True, False])
    a = adv[0].reshape(-1, 3)
    assert a[3, T] < a[0, T] < 0 < a[1, T] and a[3, NT] < 0 and not adv[2].any()
    assert adv[1].reshape(-1, 3)[:, [T, NT]].min() > 0
    assert (a[:, D] == 0).all()                           # no duration is blamed here, so no duration signal
    assert abs(sum(x.reshape(-1, 3)[:, NT].sum() for x in adv)) < 1e-4 and stats["tok_intervals_blamed"] > 0
    both = item({"intervals": {"semitones": [11]}, "key": {"tonic": "C", "mode": "major"}})
    adv2, _ = C.advantages([C.penalties(t, both) for t in (tokens(chord), clean)], [both], 2, [False, False])
    assert np.abs(adv2[0]).max() <= 5.0 and adv2[0].reshape(-1, 3)[3, NT] < 0

    # --- the other-prompt baseline ("chance") ---
    # the generator's values: 1 or 2 of 7 distances, so each is banned in 3/14 of the prompts
    q = 3 / 14
    assert abs(sum(p for _, p in C.BANS) - 1) < 1e-12 and all(abs(x - q) < 1e-12 for x in C.Q_BAN.values())
    # key: the 12 scales count equally, so every pitch class has the same chance of being out of key
    assert len(C.KEY_SETS) == len(P.KEYS) and len(C.KEY_SCALES) == 12 and all(abs(x - 5 / 12) < 1e-12 for x in C.Q_KEY)
    kw = lambda t, m: C.weight("key", {"tonic": t, "mode": m})  # noqa: E731
    assert abs(kw("C", "major") - 1.25) < 1e-12 and abs(kw("Cb", "major") - 0.625) < 1e-12
    assert abs(kw("A", "minor") - 1.25) < 1e-12 and abs(kw("G#", "minor") - 0.625) < 1e-12
    assert abs(sum(kw(t, m) for t, m in P.KEYS) / len(P.KEYS) - 1) < 1e-12 and C.weight("range", {}) == 1.0
    for pc in range(12):                    # weighted over the generator's key names, each pitch class is out 5/12
        out = sum(kw(t, m) * (pc not in R.v1.scale_pcs(t, m)) for t, m in P.KEYS) / len(P.KEYS)
        assert abs(out - 5 / 12) < 1e-12
    # so in a sample that stays in key no note is credited more than another (the first key pilot ended on
    # D, G and A alone: over the 30 key names those are out of key most often)
    cmaj = item({"key": {"tonic": "C", "mode": "major"}})
    scale = tokens([(i * 0.5, i * 0.5 + 0.5, p) for i, p in enumerate((60, 62, 64, 65, 67, 69, 71))])
    slip = tokens([(i * 0.5, i * 0.5 + 0.5, p) for i, p in enumerate((62, 67, 69, 61))])
    kp = [C.penalties(t, cmaj, chance_cap=0.5) for t in (scale, slip)]
    assert kp[0]["key"]["weight"] == 1.25 and np.ptp(kp[0]["key"]["chance"][2::3]) < 1e-7
    ka, _ = C.advantages(kp, [cmaj], 2, [False, False], clip=None, scale={"key": 1.0})
    in_key = np.concatenate([ka[0][2::3], ka[1][2::3][:3]])
    assert np.ptp(in_key) < 1e-6 and in_key[0] > 0 and abs(ka[1][2::3][3] - (in_key[0] - 1.25)) < 1e-6
    # nothing out of key in the whole group: exactly zero, and no spread to divide rounding noise by
    long = tokens([(i * 0.37, i * 0.37 + 0.3, 60 + (0, 2, 4, 5, 7, 9, 11)[i % 7]) for i in range(450)])
    kz, zs = C.advantages([C.penalties(t, cmaj, chance_cap=0.5) for t in (long, scale, long)], [cmaj], 3, [False] * 3)
    assert not any(a.any() for a in kz) and zs["tok_key_std"] == 0.0 and zs["tok_key_blamed"] == 0.0
    half = item({"key": {"tonic": "B", "mode": "major"}})       # a scale with two spellings counts half
    hb = tokens([(i * 0.5, i * 0.5 + 0.5, p) for i, p in enumerate((61, 66, 68, 60))])
    kb, _ = C.advantages([C.penalties(t, half, chance_cap=0.5) for t in (hb, hb)], [half], 2, [False, False],
                         clip=None, scale={"key": 1.0})
    assert abs((kb[0][2::3][0] - kb[0][2::3][3]) - 0.625) < 1e-6
    assert C.Q_RANGE[50] == 0 and C.Q_RANGE[40] == 0.5 and C.Q_RANGE[32] == C.Q_RANGE[84] == 1
    assert C.caption_limit_probs(("polyphony",), False, 0.1) == {4: 0.5, 8: 0.5}        # limit 1 only with solo captions
    assert C.caption_limit_probs(("polyphony", "intervals"), True, 0.1) == {4: 0.5, 8: 0.5}
    lp = C.caption_limit_probs(("polyphony",), True, 0.1)
    assert abs(lp[1] - 10 / 12) < 1e-12 and abs(lp[4] - 1 / 12) < 1e-12
    # Cmaj9, major 7ths banned: C-B is banned here (11), E-D could be banned elsewhere (10)
    p = C.penalties(tokens(chord), iv(11), chance_cap=1.0)["intervals"]
    cha = p["chance"].reshape(-1, 3)
    assert np.allclose(cha[0], [0.25 * q, 0, 0.25 * q]) and np.allclose(cha[3], [0.75 * q, 0, 0.75 * q])     # C, B
    assert np.allclose(cha[1], [0.25 * q, 0, 0.25 * q]) and np.allclose(cha[4], [0.75 * q, 0, 0.75 * q])     # E, D
    assert not cha[2].any() and abs(p["chance_partial"] - (1 - 2 * q / 10)) < 1e-12                          # G
    assert abs(p["chance_pass"] - (0.5 * 5 / 7 + 0.5 * 10 / 21)) < 1e-12        # ban sets with neither 10 nor 11
    assert not C.penalties(tokens(chord), iv(11))["intervals"]["chance"].any()  # cap 0: off, as in the first pilots
    # the cap: a note above every range still costs 1 - cap when a range is requested
    rng_it = item({"range": {"low": "C3", "high": "C5"}})
    tk = tokens([(0.0, 1.0, 100), (1.0, 2.0, 50), (2.0, 3.0, 40)])
    for cap, want in ((1.0, [1.0, 0.0, 0.5]), (0.5, [0.5, 0.0, 0.5]), (0.25, [0.25, 0.0, 0.25])):
        assert np.allclose(C.penalties(tk, rng_it, chance_cap=cap)["range"]["chance"][2::3], want)
    # polyphony: under a limit of 4 a three-note onset could be over the limit only in limit-1 prompts
    p = C.penalties(tokens([(0.0, 2.0, 60), (1.0, 2.0, 64), (1.0, 2.0, 67)]), poly(4), chance_cap=1.0)["polyphony"]
    assert p["count"] == 0 and np.allclose(p["chance"].reshape(-1, 3), [[0, 1 / 9, 0]] + [[1 / 9, 0, 1 / 9]] * 2)
    assert abs(p["chance_pass"] - 2 / 3) < 1e-12 and abs(p["chance_partial"] - (1 - (1 / 3) / 2)) < 1e-12

    # on real rollouts, chance is exactly the mean over the generator's values: of the per-token penalty
    # (so penalty - chance sums to zero over the values for every token), of the benchmark's pass and partial.
    # The mean is weighted by credit.weight (1 except for key), which the advantages and the reward apply too.
    def values(fam, it):
        """(value, the generator's probability, the prompt's weight)"""
        if fam == "key":
            return [({"tonic": t, "mode": m}, 1 / len(P.KEYS), kw(t, m)) for t, m in P.KEYS]
        if fam == "range":
            return [({"low": P.pitch_name(lo, False), "high": P.pitch_name(hi, False)}, 1 / len(C.RANGES), 1.0)
                    for lo, hi in C.RANGES]
        if fam == "polyphony":
            return [({**it["params"]["polyphony"], "max": m}, pr, 1.0) for m, pr in C.limit_probs(it).items()]
        return [({"semitones": sorted(s)}, pr, 1.0) for s, pr in C.BANS]

    done = {f: 0 for f in RL.FAMILIES}
    for r in rows:
        it = {"params": r["params"], "window_s": None}
        if not R.score(r["tokens"], it)["gate"]:
            continue
        for fam in it["params"]:
            if done[fam] >= 2:
                continue
            done[fam] += 1
            vals = values(fam, it)
            alt = lambda v: {"params": {fam: v}, "window_s": None}
            for mode in (("pair", "group") if fam == "intervals" else ("pair",)):
                got = C.penalties(r["tokens"], it, intervals=mode, chance_cap=1.0)[fam]
                mean = sum(pr * wt * C.penalties(r["tokens"], alt(v), intervals=mode)[fam]["pen"].astype(np.float64)
                           for v, pr, wt in vals)
                assert np.allclose(got["chance"], mean, atol=1e-4), (fam, mode, np.abs(got["chance"] - mean).max())
            sc = [(pr * wt, R.score(r["tokens"], alt(v))["checks"][fam]) for v, pr, wt in vals]
            assert abs(got["chance_pass"] - sum(pr * c[0] for pr, c in sc)) < 1e-9, (fam, r["id"])
            assert abs(got["chance_partial"] - sum(pr * c[1] for pr, c in sc)) < 1e-9, (fam, r["id"])
            if fam != "polyphony":      # (there the guards depend on the limit asked for)
                rew = [(pr, RL.reward(r["tokens"], alt(v), {fam: {"pass": got["chance_pass"],
                                                                   "partial": got["chance_partial"], "weight": wt}}))
                       for v, pr, wt in vals]
                if "gate_why" not in rew[0][1][1]:              # the reward averages 0.5 over the generator's values
                    assert abs(sum(pr * x[0] for pr, x in rew) - 0.5) < 1e-9, (fam, r["id"])
    assert all(n == 2 for n in done.values()), done

    # with a scale that does not depend on the batch and no clip, the advantage of every token is zero
    # on average over the generator's values: ignoring the prompt gains nothing in either direction
    group = [tokens(chord), clean, tokens([(0.0, 1.0, p) for p in (60, 61, 66, 70)]), tokens(chord[:3])]
    total = [np.zeros(len(t)) for t in group]
    for s, pr in C.BANS:
        v = iv(*sorted(s))
        adv, _ = C.advantages([C.penalties(t, v, chance_cap=0.5) for t in group], [v], 4, [False] * 4,
                              clip=None, scale={"intervals": 0.2})
        for k in range(4):
            total[k] += pr * adv[k]
    assert max(np.abs(t).max() for t in total) < 1e-6
    by_batch = [np.zeros(len(t)) for t in group]               # the first pilots' scaling is not: it tilts
    for s, pr in C.BANS:
        v = iv(*sorted(s))
        adv, _ = C.advantages([C.penalties(t, v, chance_cap=0.5) for t in group], [v], 4, [False] * 4, clip=5.0)
        for k in range(4):
            by_batch[k] += pr * adv[k]
    assert max(np.abs(t).max() for t in by_batch) > 0.05

    # advantages with chance: in a sample that keeps the ban, a pair other prompts forbid is credited
    pens = [C.penalties(t, iv(11), chance_cap=0.5) for t in (tokens(chord), clean)]     # clean has 8, 10 and 2
    adv, stats = C.advantages(pens, [iv(11)], 2, [False, False])
    b = adv[1].reshape(-1, 3)                              # clean = C E G C5 D5: G is in no bannable pair
    assert b[1, NT] > b[2, NT] and b[4, NT] > b[2, NT] and adv[0].reshape(-1, 3)[3, NT] < b[2, NT]
    assert stats["tok_intervals_chance"] > 0

    # the trainer's scoring and step metrics with the baseline on (two prompts x 8 real samples)
    import grpo as G
    its = [{"params": rows[k]["params"], "window_s": None} for k in (0, 8)]
    assert all(rows[k]["params"] == its[k // 8]["params"] for k in range(16))
    scored = [G._score((rows[k]["tokens"], its[k // 8], None, "pair", 0.75, 0.5)) for k in range(16)]
    assert all(0 <= s[0] <= 1 and "chance" in s[1] and s[2] is not None for s in scored)
    summ = G.summarize(its, [s[0] for s in scored], [s[1] for s in scored], 8)
    for f in its[0]["params"]:
        assert 0 <= summ[f"{f}_pass_chance"] <= 1 and 0 <= summ[f"{f}_partial_chance"] <= 1
    assert "variety" in summ and "len_guard" in summ and "var_guard" in summ
    adv, _ = C.advantages([s[2] for s in scored], its, 8, ["gate_why" in s[1] for s in scored])
    assert len(adv) == 16 and all(np.isfinite(a).all() for a in adv)
    # step_advantages: a first batch is divided by its own standard deviations, later ones by the running average
    rew, pens, infos = [s[0] for s in scored], [s[2] for s in scored], [s[1] for s in scored]
    args = Namespace(group=8, credit="pair", w_seq=0.25, w_tok=1.0, adv_clip=20.0, scale_ema=0.9)
    scales = {}
    a1, live, st1 = G.step_advantages(rew, pens, its, infos, args, scales)
    own, _, _ = G.step_advantages(rew, pens, its, infos, Namespace(**{**vars(args), "scale_ema": 0.0}), {})
    assert live and all(np.allclose(x, y) for x, y in zip(a1, own)) and "seq" in scales
    first = dict(scales)
    scales.update({k: 2 * v for k, v in scales.items()})        # pretend earlier batches had twice the spread
    doubled = dict(scales)
    a2, _, st2 = G.step_advantages(rew, pens, its, infos, args, scales)
    assert all(np.allclose(2 * y, x, atol=1e-5) for x, y in zip(a1, a2)) and st2["scale_seq"] == doubled["seq"]
    assert all(abs(scales[k] - (0.9 * doubled[k] + 0.1 * first[k])) < 1e-9 for k in first)   # then this batch is folded in
    flat, live, _ = G.step_advantages(rew, None, its, infos, Namespace(**{**vars(args), "credit": "none"}), {})
    assert live and len(flat) == 16 and isinstance(flat[0], float)
    plain = G._score((rows[0]["tokens"], its[0], None, "none", 0.75, 0.0))          # the first runs: no credit, no chance
    assert plain[2] is None and "chance" not in plain[1] and abs(plain[0] - rows[0]["reward"]) < 1e-9
    assert G._score((rows[0]["tokens"], its[0], None, "none", 0.75, 0.5))[2] is None


def test_credit_fams():
    """--credit_fams key on mixed prompts: a prompt with a key is treated exactly as in a run that draws key
    prompts alone, and a prompt without one gets nothing (the KL term is all that acts on it)."""
    import json
    import numpy as np
    import grpo as G
    rows = [json.loads(line) for f in ("step_00001.jsonl", "step_00041.jsonl")
            for line in open(HERE / "runs" / "rl_basic" / f, encoding="utf-8")]
    groups = [rows[k:k + 8] for k in range(0, len(rows), 8)]
    with_key = [g for g in groups if "key" in g[0]["params"] and len(g[0]["params"]) > 1][:2]
    no_key = [g for g in groups if "key" not in g[0]["params"]][:2]
    assert len(with_key) == 2 and len(no_key) == 2
    mixed = [with_key[0], no_key[0], with_key[1], no_key[1]]
    its = [{"params": g[0]["params"], "window_s": None} for g in mixed]
    toks = [r["tokens"] for g in mixed for r in g]
    toks[8] = toks[8][:30]                                      # a gated sample on a prompt without a key
    keyed, unkeyed = list(range(0, 8)) + list(range(16, 24)), list(range(8, 16)) + list(range(24, 32))
    only = G.credit_fams("key")
    assert only == {"key"} and G.credit_fams("all") is None and G.credit_fams("key/range") == {"key", "range"}
    scored = [G._score((t, its[k // 8], None, "pair", 0.75, 0.5, only)) for k, t in enumerate(toks)]
    # the same samples as a key-only run sees them: the key prompts alone, their other types removed
    key_its = [{"params": {"key": its[j]["params"]["key"]}, "window_s": None} for j in (0, 2)]
    ref = [G._score((toks[k], key_its[n // 8], None, "pair", 0.75, 0.5)) for n, k in enumerate(keyed)]
    assert all(abs(scored[k][0] - ref[n][0]) < 1e-12 for n, k in enumerate(keyed))
    assert all(set(scored[k][1]["checks"]) == set(its[k // 8]["params"]) for k in range(32))    # all still checked
    assert scored[8][1]["gate_why"] == "benchmark" and scored[8][0] == 0.0
    assert all(scored[k][0] == (0.0 if "gate_why" in scored[k][1] else 0.5) for k in unkeyed)
    plain, _ = RL.reward(toks[0], its[0], None, only)           # without the chance baseline too
    assert abs(plain - RL.reward(toks[0], key_its[0])[0]) < 1e-12 and RL.reward(toks[9], its[1], None, only)[0] == 0.0

    col = lambda s, j: [x[j] for x in s]
    args = Namespace(group=8, credit="pair", w_seq=0.25, w_tok=1.0, adv_clip=20.0, scale_ema=0.9, credit_fams="key")
    sc_mixed, sc_key = {}, {}
    adv, live, st = G.step_advantages(col(scored, 0), col(scored, 2), its, col(scored, 1), args, sc_mixed)
    want, _, st_key = G.step_advantages(col(ref, 0), col(ref, 2), key_its, col(ref, 1),
                                        Namespace(**{**vars(args), "credit_fams": "all"}), sc_key)
    assert live and all(not np.abs(adv[k]).any() for k in unkeyed)             # gated or not: exactly zero
    assert all(np.allclose(adv[k], want[n], atol=1e-6) for n, k in enumerate(keyed))
    assert any(np.abs(adv[k]).max() > 0.1 for k in keyed)
    assert set(sc_mixed) == {"seq", "tok_key"} and all(abs(sc_mixed[x] - sc_key[x]) < 1e-9 for x in sc_key)
    assert abs(st["adv_tok_abs_credited"] - st_key["adv_tok_abs"]) < 1e-9 and "tok_range_std" not in st
    # without the option the same batch credits every type, and the prompts without a key do get advantages
    every, _, _ = G.step_advantages(col(scored, 0), col(scored, 2), its, col(scored, 1),
                                    Namespace(**{**vars(args), "credit_fams": "all"}), {})
    assert any(np.abs(every[k]).any() for k in unkeyed)
    flat, _, _ = G.step_advantages(col(scored, 0), None, its, col(scored, 1),
                                   Namespace(**{**vars(args), "credit": "none"}), {})
    assert all(flat[k] == 0.0 for k in unkeyed) and any(flat[k] != 0.0 for k in keyed)
    summ = G.summarize(its, col(scored, 0), col(scored, 1), 8, only)
    assert summ["credited_share"] == 0.5 and abs(summ["reward_credited"] - np.mean(col(ref, 0))) < 1e-12
    n_poly = sum(8 for it in its if "polyphony" in it["params"])
    assert sum(summ[f"poly{m}_n"] for m in (1, 4, 8)) == n_poly
    assert "pitch_classes_uncred" in summ and "gate_uncred" in summ and "pitch_classes_cred" in summ
    assert "credited_share" not in G.summarize(its, col(scored, 0), col(scored, 1), 8)


def test_stops():
    """--stops 10/20/30: the reward is the mean over the cuts, a token gets the mean over the stops of what each
    cut gives it and nothing from a stop it comes after, and one stop alone is the old path on the cut samples."""
    import json
    import numpy as np
    import credit as C
    import grpo as G
    rows = [json.loads(line) for line in open(HERE / "runs" / "rl_basic" / "step_00001.jsonl", encoding="utf-8")]
    groups = [rows[k:k + 8] for k in range(0, len(rows), 8)]
    picked = [g for g in groups if "key" in g[0]["params"]][:1] + [g for g in groups if "polyphony" in g[0]["params"]][:1]
    its = [{"params": g[0]["params"], "window_s": None} for g in picked]
    toks = [r["tokens"] for g in picked for r in g]
    stops = G.stop_times("10/20/30")
    assert stops == (10.0, 20.0, 30.0) and G.stop_times("") == () and G.stop_times("15") == (15.0,)
    fl = [RL.floors_for(s)["variety_floor"] for s in stops] + [RL.floors_for()["variety_floor"]]
    assert fl == sorted(fl) and fl[0] < fl[-1]                 # fewer notes, fewer pitch classes: a lower floor

    scored = [G._score((t, its[k // 8], None, "pair", 0.75, 0.5, None, stops)) for k, t in enumerate(toks)]
    cuts = [[R.stop_index(t, s)[0] for s in stops] for t in toks]
    one = [[G._score_one(t[:n], its[k // 8], None, "pair", 0.75, 0.5, None, s) for n, s in zip(cuts[k], stops)]
           for k, t in enumerate(toks)]
    for k, (r, info, pens) in enumerate(scored):
        assert info["cuts"] == cuts[k] and cuts[k] == sorted(cuts[k]) and info["ended_by_stop"] == (cuts[k][-1] < len(toks[k]))
        assert abs(r - np.mean([o[0] for o in one[k]])) < 1e-12 and len(pens) == 3
        assert all(len(next(iter(p.values()))["pen"]) == n for p, n in zip(pens, cuts[k]))
        assert info["texture"] == one[k][-1][1]["texture"] and list(info["stops"]) == ["10", "20", "30"]
        assert all(info["stops"][lab]["reward"] == o[0] for lab, o in zip(info["stops"], one[k]))
    assert any(c[0] < c[1] < c[2] < len(t) for c, t in zip(cuts, toks)) and any(c[-1] == len(t) for c, t in zip(cuts, toks))
    late = G._score_one(toks[0][:cuts[0][0]], its[0], None, "pair", 0.75, 0.5, None, None)[1]    # same cut, whole-sample floors
    assert one[0][0][1]["var_guard"] >= late["var_guard"]

    col = lambda s, j: [x[j] for x in s]
    base = dict(group=8, credit="pair", w_seq=0.25, w_tok=1.0, adv_clip=20.0, scale_ema=0.9)
    adv, live, st = G.step_advantages(col(scored, 0), col(scored, 2), its, col(scored, 1), Namespace(**base, stops="10/20/30"), {})
    assert live and all(len(a) == c[-1] for a, c in zip(adv, cuts))
    # by hand: per stop the cut's reward minus its group mean over the scale of the mean, and credit.advantages per stop
    r = np.array([[o[0] for o in one[k]] for k in range(16)]).reshape(2, 8, 3)
    cen = (r - r.mean(1, keepdims=True)).reshape(16, 3)
    sd = cen.mean(1).std()
    assert abs(st["scale_seq"] - sd) < 1e-9
    want = [np.zeros(c[-1]) for c in cuts]
    for j, lab in enumerate(("10", "20", "30")):
        tok_j, _ = C.advantages([one[k][j][2] for k in range(16)], its, 8, ["gate_why" in one[k][j][1] for k in range(16)], 20.0)
        for k in range(16):
            want[k][:cuts[k][j]] += (0.25 * cen[k, j] / (sd + 1e-6) + tok_j[k]) / 3
    assert all(np.allclose(a, w, atol=1e-5) for a, w in zip(adv, want))
    k = next(k for k, c in enumerate(cuts) if c[0] < c[1] < c[2])           # a token after the first cut: two stops reach it
    seq_only, _, _ = G.step_advantages(col(scored, 0), col(scored, 2), its, col(scored, 1),
                                       Namespace(**{**base, "credit": "none"}, stops="10/20/30"), {})
    c = cuts[k]
    assert abs(seq_only[k][c[0]] - 0.25 * (cen[k, 1] + cen[k, 2]) / (sd + 1e-6) / 3) < 1e-5
    assert abs(seq_only[k][c[1]] - 0.25 * cen[k, 2] / (sd + 1e-6) / 3) < 1e-5
    assert abs(seq_only[k][0] - 0.25 * cen[k].mean() / (sd + 1e-6)) < 1e-5           # before every cut: the mean reward's

    # one stop alone = the old path on the samples cut there
    s30 = [G._score((t, its[k // 8], None, "pair", 0.75, 0.5, None, (30.0,))) for k, t in enumerate(toks)]
    a30, _, _ = G.step_advantages(col(s30, 0), col(s30, 2), its, col(s30, 1), Namespace(**base, stops="30"), {})
    old = [one[k][2] for k in range(16)]
    b30, _, _ = G.step_advantages(col(old, 0), col(old, 2), its, col(old, 1), Namespace(**base), {})
    assert all(np.allclose(a, b, atol=1e-5) for a, b in zip(a30, b30))
    # the running scales carry over like before, and the log has the curve
    scales = {}
    G.step_advantages(col(scored, 0), col(scored, 2), its, col(scored, 1), Namespace(**base, stops="10/20/30"), scales)
    assert "seq" in scales and all(f"tok_{f}" in scales for it in its for f in it["params"])
    summ = G.summarize(its, col(scored, 0), col(scored, 1), 8)
    assert summ["key_pass"] == summ["key_pass@30"] and 0 <= summ["key_pass@10"] <= 1 and "gate@20" in summ
    assert 0 < summ["tokens_scored"] <= 2046 and 0 <= summ["ended_by_stop"] <= 1 and abs(
        summ["reward"] - np.mean([summ[f"reward@{lab}"] for lab in ("10", "20", "30")])) < 1e-9
    assert "ended_by_stop" not in G.summarize(its, col(old, 0), col(old, 1), 8)


def tiny_model():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    import grpo as G
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=G.MIDI_HI + 2, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=False)
    return LlamaForCausalLM(cfg).float()


def seqs_for_test(n=3, T=12):
    import random
    import grpo as G
    rng = random.Random(0)
    out = []
    for k in range(n):
        p = [rng.randrange(1000, 5000) for _ in range(5 + 3 * k)] + [G.AMT_GPT2_BOS_ID + G.LLAMA_VOCAB_SIZE]
        c = [G.MIDI_LO + rng.randrange(0, G.MIDI_HI - G.MIDI_LO) for _ in range(T)]
        out.append((p, c))
    return out


def test_trainer():
    import torch
    import grpo as G
    model = tiny_model()
    seqs = seqs_for_test()
    dev = torch.device("cpu")
    ids, mask, start, comp = G.collate(seqs, range(3), dev)
    with torch.no_grad():
        before = model(input_ids=ids, attention_mask=mask).logits
    mods = G.add_lora(model, 4, 8)
    assert len(mods) == 2 * 7 and all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
    with torch.no_grad():
        assert torch.allclose(model(input_ids=ids, attention_mask=mask).logits, before, atol=1e-6)   # B = 0

    # padded batch log-probs == one sequence at a time, MIDI-only softmax
    model.eval()
    with torch.no_grad():
        logp, ent = G.midi_logprobs(model, ids, mask, start, comp.size(1), entropy=True)
        for r, (p, c) in enumerate(seqs):
            x = torch.tensor([p + c])
            lg = model(input_ids=x).logits[0, len(p) - 1:len(p) - 1 + len(c), G.MIDI_LO:G.MIDI_HI]
            ref = torch.log_softmax(lg.float(), -1)[torch.arange(len(c)), torch.tensor(c) - G.MIDI_LO]
            assert torch.allclose(logp[r], ref, atol=1e-4), (r, (logp[r] - ref).abs().max())
        assert (ent > 0).all()

    # completions of different lengths in one batch (samples cut at a stop time): each row over its own length
    short = [(p, c[:12 - 4 * k]) for k, (p, c) in enumerate(seqs)]
    ids_s, mask_s, start_s, comp_s = G.collate(short, range(3), dev)
    assert comp_s.sum(1).tolist() == [12, 8, 4]
    with torch.no_grad():
        logp_s, _ = G.midi_logprobs(model, ids_s, mask_s, start_s, comp_s.size(1))
        for r, (p, c) in enumerate(short):
            assert torch.allclose(logp_s[r, :len(c)], logp[r, :len(c)], atol=1e-4), r       # a prefix: the same log-probs

    # PEFT export: names and shapes vLLM expects
    from safetensors.torch import load_file
    out = HERE / "_test_adapter"
    G.save_peft(model, out, 4, 8)
    sd = load_file(str(out / "adapter_model.safetensors"))
    a = sd["base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight"]
    b = sd["base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight"]
    assert a.shape == (4, 32) and b.shape == (16, 4) and len(sd) == 2 * 2 * 7    # k_proj: 32 -> 2 heads x 8
    import json
    cfg = json.loads((out / "adapter_config.json").read_text())
    assert cfg["r"] == 4 and cfg["lora_alpha"] == 8 and set(cfg["target_modules"]) == set(G.TARGETS)
    del sd, a, b
    import shutil
    import merge_adapter
    with torch.no_grad():
        for m in G.lora_modules(model).values():
            m.lora_B.normal_(0, 0.05)
        G.save_peft(model, out, 4, 8)
        want = model(input_ids=ids, attention_mask=mask).logits
        merged = tiny_model()                                      # same seed: same base weights
        assert merge_adapter.merge_into(merged, out) == 2 * 7
        assert torch.allclose(merged(input_ids=ids, attention_mask=mask).logits, want, atol=1e-4)
        # the merge check's two routes agree: the adapter loaded on a fresh model, and the merged model
        fresh = tiny_model()
        lp_base = merge_adapter.mean_logp(fresh, seqs, dev)
        assert merge_adapter.load_adapter(fresh, out) == 2 * 7
        lp_adapter = merge_adapter.mean_logp(fresh, seqs, dev)
        assert abs(lp_adapter - merge_adapter.mean_logp(merged, seqs, dev)) < 1e-4 and abs(lp_adapter - lp_base) > 1e-4
        for m in G.lora_modules(model).values():
            m.lora_B.zero_()
    shutil.rmtree(out, ignore_errors=True)                         # NFS may keep a .nfs file for a moment

    # one GRPO step: positive advantage raises a sequence's log-prob, negative lowers it
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    opt = torch.optim.AdamW(G.lora_params(model), lr=1e-2)
    args = Namespace(micro_bs=2, beta=0.04, max_grad_norm=1.0)
    with torch.no_grad():
        l0, _ = G.midi_logprobs(model, ids, mask, start, comp.size(1))
    stats = G.train_step(model, opt, seqs, [1.0, -1.0, 0.0], args, dev)
    model.eval()
    with torch.no_grad():
        l1, _ = G.midi_logprobs(model, ids, mask, start, comp.size(1))
        G.set_lora(model, False)
        lb, _ = G.midi_logprobs(model, ids, mask, start, comp.size(1))
        G.set_lora(model, True)
    assert l1[0].sum() > l0[0].sum() and l1[1].sum() < l0[1].sum(), (l0.sum(1), l1.sum(1))
    assert torch.allclose(lb, l0, atol=1e-5)                       # adapter off = the base model
    assert stats["kl"] >= 0 and stats["grad_norm"] > 0

    # per-token advantages: only the marked tokens move, each in its own direction
    import numpy as np
    for m in G.lora_modules(model).values():
        m.lora_B.data.zero_()
    opt = torch.optim.AdamW(G.lora_params(model), lr=1e-2)
    tok_adv = [np.zeros(12, dtype=np.float32) for _ in seqs]
    tok_adv[0][2], tok_adv[0][5], tok_adv[1][8] = 3.0, -3.0, -3.0
    model.eval()
    with torch.no_grad():
        l0, _ = G.midi_logprobs(model, ids, mask, start, comp.size(1))
    G.train_step(model, opt, seqs, tok_adv, Namespace(micro_bs=2, beta=0.0, max_grad_norm=1.0), dev)
    model.eval()
    with torch.no_grad():
        l1, _ = G.midi_logprobs(model, ids, mask, start, comp.size(1))
    d = l1 - l0
    assert d[0, 2] > 0 > d[0, 5] and d[1, 8] < 0, d
    # the same with completions cut to different lengths: the arrays follow each completion's own length
    for m in G.lora_modules(model).values():
        m.lora_B.data.zero_()
    opt = torch.optim.AdamW(G.lora_params(model), lr=1e-2)
    cut_adv = [np.zeros(len(c), dtype=np.float32) for _, c in short]
    cut_adv[0][2], cut_adv[1][5], cut_adv[2][3] = 3.0, -3.0, 3.0
    st_cut = G.train_step(model, opt, short, cut_adv, Namespace(micro_bs=2, beta=0.04, max_grad_norm=1.0), dev)
    model.eval()
    with torch.no_grad():
        l2, _ = G.midi_logprobs(model, ids_s, mask_s, start_s, comp_s.size(1))
    d = l2 - logp_s
    assert d[0, 2] > 0 > d[1, 5] and d[2, 3] > 0 and st_cut["kl"] >= 0, d
    for m in G.lora_modules(model).values():
        m.lora_B.data.zero_()
    opt = torch.optim.AdamW(G.lora_params(model), lr=1e-2)
    model.eval()
    with torch.no_grad():
        l1, _ = G.midi_logprobs(model, ids, mask, start, comp.size(1))
    st = G.lora_state(model)
    fresh = tiny_model()
    G.add_lora(fresh, 4, 8)
    G.load_lora_state(fresh, st)
    fresh.eval()
    with torch.no_grad():
        assert torch.allclose(G.midi_logprobs(fresh, ids, mask, start, comp.size(1))[0], l1, atol=1e-5)


def test_environment():
    import grpo as G
    args = Namespace(seed=0, prompts_per_step=16)
    a, b = G.draw_items(CAPS, 3, args), G.draw_items(CAPS, 3, args)
    assert a == b and a != G.draw_items(CAPS, 4, args)
    assert all(max(it["templates"].values()) <= 2 for it in a)      # the held-out wording never trains
    assert len({it["id"] for it in a}) == 16
    only = G.draw_items(CAPS, 3, Namespace(seed=0, prompts_per_step=16, combos="intervals/key+range"))
    assert {tuple(it["params"]) for it in only} == {("intervals",), ("key", "range")}
    assert G.combos("range+key") == [("key", "range")] and len(G.combos("all")) == 15
    # polyphony items carry the limits their caption could have come with; a limit of 1 only on solo captions
    solo = {c["caption_id"] for c in CAPS if c["n_pitched"] <= 1}
    seen = set()
    for step in range(20):
        for it in G.draw_items(CAPS, step, Namespace(seed=0, prompts_per_step=16, combos="polyphony/polyphony+intervals")):
            lp = it["limit_probs"]
            assert abs(sum(lp.values()) - 1) < 1e-12 and it["params"]["polyphony"]["max"] in lp
            assert (1 in lp) == (it["caption_id"] in solo and "intervals" not in it["params"])
            seen.add(it["params"]["polyphony"]["max"])
    assert seen == {1, 4, 8} and all("limit_probs" not in it for it in a if "polyphony" not in it["params"])


def test_v3_range():
    """Benchmark v3's range (one per named instrument, --bench v3): the chance tables are the generator's own
    draws, the blame adds up to the benchmark's check, ignoring the request gains nothing, each instrument is
    centred and guarded on its own, and a restricted instrument that does not play is charged."""
    import random
    from collections import Counter
    import numpy as np
    import credit as C
    import grpo as G
    P3, NT = C.P3, C.NOTE
    rng = random.Random(0)
    for g in P3.INSTRUMENTS:
        rs = C.INST_RANGES[g]
        assert abs(sum(p for _, _, p in rs) - 1) < 1e-12 and len({(lo, hi) for lo, hi, _ in rs}) == len(rs)
        seen = Counter(P3.bounds(P3.sample_range(g, rng)) for _ in range(30000))
        assert set(seen) == {(lo, hi) for lo, hi, _ in rs}
        assert max(abs(seen[(lo, hi)] / 30000 - p) for lo, hi, p in rs) < 0.005
        for x in range(128):
            assert abs(sum(p * (not lo <= x <= hi) for lo, hi, p in rs) - C.Q_INST[g][x]) < 1e-12
    assert C.Q_INST["piano"][63] < 0.03 and C.Q_INST["piano"][36] > 0.7 and C.fit_chance("piano", 63, 63) > 0.97

    part = lambda g, lo, hi, kind="window": {"instrument": g, "programs": list(P3.INSTRUMENTS[g]["programs"]),  # noqa: E731
                                             "kind": kind, "low": lo, "high": hi}
    one = lambda v: item({"range": {"parts": [v]}})  # noqa: E731
    ch = lambda q: {"range": {"pass": q["chance_pass"], "partial": q["chance_partial"], "weight": 1.0, "parts": q["parts"]}}  # noqa: E731
    pen_of = lambda t, it: C.penalties(t, it, chance_cap=1.0)["range"]  # noqa: E731
    piano = tokens([(i * 0.5, i * 0.5 + 0.4, p) for i, p in enumerate((48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 84))])
    bass = tokens([(i * 0.5 + 0.1, i * 0.5 + 0.4, p) for i, p in enumerate((28, 31, 33, 35, 36, 38, 40, 43, 45, 47))], inst=33)
    violin = tokens([(i * 0.5 + 0.2, i * 0.5 + 0.4, 88 + i % 5) for i in range(10)], inst=40)
    drums = tokens([(i * 0.5 + 0.3, i * 0.5 + 0.4, 36) for i in range(8)], inst=128)
    tk = merge(piano, bass, violin, drums)
    own = [part("piano", "C3", "C5"), part("bass", "A1", None, "floor")]       # one piano note above, two bass notes below
    two = item({"range": {"parts": own}})
    sc = R.score(tk, two)
    p = pen_of(tk, two)
    assert sc["gate"] and not sc["checks"]["range"][0]
    assert p["count"] == 3 and p["total"] == 22 and abs(p["note_sum"] - 3) < 1e-9
    assert abs(p["partial"] - (11 / 12 + 8 / 10) / 2) < 1e-12 and abs(p["partial"] - sc["checks"]["range"][1]) < 1e-12
    trip = np.array(tk).reshape(-1, 3)
    prog, pit = (trip[:, 2] - 11000) // 128, (trip[:, 2] - 11000) % 128
    judged = np.isin(prog, (0, 33))
    cls, which = p["cls"].reshape(-1, 3), p["part"].reshape(-1, 3)
    assert (cls[:, :2] == -1).all() and ((cls[:, 2] == NT) == judged).all()       # the note token of a restricted instrument
    assert (which[prog == 0, 2] == 0).all() and (which[prog == 33, 2] == 1).all() and (which[~judged] == -1).all()
    pen, cha = p["pen"].reshape(-1, 3)[:, 2], p["chance"].reshape(-1, 3)[:, 2]
    assert pen[(prog == 0) & (pit == 84)].sum() == 1 == pen[prog == 0].sum() and pen[prog == 33].sum() == 2
    assert not pen[~judged].any() and not cha[~judged].any()                      # violin and drums: nothing asked of them
    assert np.allclose(cha[prog == 0], C.Q_INST["piano"][pit[prog == 0]])
    assert np.allclose(cha[prog == 33], C.Q_INST["bass"][pit[prog == 33]])
    assert np.allclose(C.penalties(tk, two, chance_cap=0.5)["range"]["chance"], np.minimum(p["chance"], 0.5))

    # chance is exactly the mean over the ranges the generator draws for that instrument: of the per-token penalty,
    # of the benchmark's pass and partial; and the reward averages 0.5 over them
    alts = lambda g: [(part(g, None if lo == 0 else P3.pitch_name(lo), None if hi == 127 else P3.pitch_name(hi)), pr)  # noqa: E731
                      for lo, hi, pr in C.INST_RANGES[g]]
    for j, g in enumerate(("piano", "bass")):
        mean = np.zeros(len(tk))
        for alt, pr in alts(g):
            mean += pr * C.penalties(tk, item({"range": {"parts": [alt, own[1]] if j == 0 else [own[0], alt]}}))["range"]["pen"]
        assert np.allclose(mean[p["part"] == j], p["chance"][p["part"] == j], atol=1e-6)
        got = pen_of(tk, one(own[j]))
        res = [(pr, R.score(tk, one(alt))["checks"]["range"]) for alt, pr in alts(g)]
        assert abs(got["chance_pass"] - sum(pr * c[0] for pr, c in res)) < 1e-9
        assert abs(got["chance_partial"] - sum(pr * c[1] for pr, c in res)) < 1e-9
        assert abs(sum(pr * RL.reward(tk, one(alt), ch(pen_of(tk, one(alt))))[0] for alt, pr in alts(g)) - 0.5) < 1e-9
    fit = [pen_of(tk, one(v))["chance_pass"] for v in own]
    assert abs(p["chance_pass"] - fit[0] * fit[1]) < 1e-12 and 0 < fit[0] < 1 and 0 < fit[1] < 1

    # the prompt's score is the mean of its instruments' own scores; a missing instrument is the worst of them
    single = lambda t, v: RL.reward(t, one(v), ch(pen_of(t, one(v))))[0] - 0.5  # noqa: E731
    r2, i2 = RL.reward(tk, two, ch(p))
    assert abs((r2 - 0.5) - (single(tk, own[0]) + single(tk, own[1])) / 2) < 1e-12
    assert [r["plays"] for r in i2["range_parts"]] == [True, True] and i2["part_guard"] == [1.0, 1.0]
    no_bass = merge(piano, violin, drums)
    q = pen_of(no_bass, two)
    r_miss, i_miss = RL.reward(no_bass, two, ch(q))
    assert not i_miss["range_parts"][1]["plays"] and q["chance_pass"] == 0.0 and abs(q["partial"] - (11 / 12) / 2) < 1e-12
    assert RL.MISS_COST == 1.0 and abs((r_miss - 0.5) - (single(no_bass, own[0]) - 0.5 * RL.MISS_COST) / 2) < 1e-12
    low_bass = tokens([(i * 0.5 + 0.1, i * 0.5 + 0.4, 28 + i % 4) for i in range(10)], inst=33)     # every note under A1
    out_tk = merge(piano, low_bass, violin, drums)
    r_out, i_out = RL.reward(out_tk, two, ch(pen_of(out_tk, two)))
    assert i_out["range_parts"][1]["partial"] == 0.0 and r_miss < r_out < r2          # playing it wrong still beats leaving it out
    assert abs(RL.reward(no_bass, one(own[1]), ch(pen_of(no_bass, one(own[1]))))[0]) < 1e-12     # alone: as bad as a gated sample
    few = merge(piano, tokens([(0.1, 0.4, 28), (0.6, 0.9, 40)], inst=33), violin, drums)          # two bass notes: under 8
    q = pen_of(few, two)
    assert q["count"] == 2 and q["parts"][1]["n"] == 2 and q["parts"][1]["out"] == 1 and not q["parts"][1]["plays"]
    assert q["parts"][1]["partial"] == 0.0 and q["parts"][1]["fit"] == 0.0 and q["pen"].sum() == 2    # its notes are still judged
    assert abs(R.score(few, two)["checks"]["range"][1] - q["partial"]) < 1e-12

    # advantages: each instrument is centred on its own, so one that breaks its range more is not pushed out as a whole
    in_tk = merge(tokens([(i * 0.5, i * 0.5 + 0.4, 50 + i) for i in range(12)]), bass, violin, drums)    # piano all in range
    pens = [C.penalties(t, two, chance_cap=1.0) for t in (tk, in_tk, out_tk)]
    adv, st = C.advantages(pens, [two], 3, [False] * 3, clip=None, scale={"range": 1.0})
    for j in (0, 1):
        vals = np.concatenate([x[q["range"]["part"] == j] for x, q in zip(adv, pens)])
        assert abs(vals.mean()) < 1e-6 and vals.std() > 0.01
    assert all(not x[q["range"]["part"] < 0].any() for x, q in zip(adv, pens)) and st["tok_range_blamed"] > 0
    a0 = adv[0].reshape(-1, 3)[:, 2]
    assert a0[(prog == 0) & (pit == 84)][0] < a0[(prog == 0) & (pit != 84)].min()        # the note above the window
    total = [np.zeros(len(t)) for t in (tk, in_tk)]                                     # zero over the generator's ranges
    for alt, pr in alts("piano"):
        ad, _ = C.advantages([C.penalties(t, one(alt), chance_cap=1.0) for t in (tk, in_tk)], [one(alt)], 2, [False, False],
                             clip=None, scale={"range": 0.3})
        for k in range(2):
            total[k] += pr * ad[k]
    assert max(np.abs(t).max() for t in total) < 1e-5

    # a guard per instrument part: a narrow piano part is docked and charged, the bass next to it is not
    narrow = merge(tokens([(i * 0.5, i * 0.5 + 0.4, 60 + i % 3) for i in range(12)]), bass, violin, drums)
    old = (G.GUARD_CREDIT, G.NARROW_CHARGE, G.NARROW_FROM)
    try:
        G.GUARD_CREDIT, G.NARROW_CHARGE, G.NARROW_FROM = False, 0.0, 1.0
        _, i0, p0 = G._score_one(narrow, two, None, "pair", 0.75, 1.0)
        g = i0["part_guard"][0]
        assert abs(g - i0["range_parts"][0]["span"] / RL.part_span_floor("piano")) < 1e-12 and 0 < g < 0.5
        assert i0["part_guard"][1] == 1.0 and abs(i0["guard"]["range"] - (g + 1) / 2) < 1e-12
        assert RL.part_span_floor("piano", 10) < RL.part_span_floor("piano", 30) <= RL.part_span_floor("piano")
        G.GUARD_CREDIT = True
        _, _, p1 = G._score_one(narrow, two, None, "pair", 0.75, 1.0)
        a, b = p0["range"], p1["range"]
        pm, bm = a["part"] == 0, a["part"] == 1
        assert np.allclose(b["chance"][pm], a["chance"][pm] * g) and np.allclose(b["chance"][bm], a["chance"][bm])
        G.NARROW_CHARGE, G.NARROW_FROM = 0.5, 0.5
        _, _, p2 = G._score_one(narrow, two, None, "pair", 0.75, 1.0)
        c = p2["range"]
        assert np.allclose(c["chance"][pm], b["chance"][pm] - 0.5 * (1 - g / 0.5)) and np.allclose(c["chance"][bm], b["chance"][bm])
        assert not c["chance"][c["cls"] < 0].any()
    finally:
        G.GUARD_CREDIT, G.NARROW_CHARGE, G.NARROW_FROM = old

    # the trainer's scoring with stop times, its step metrics and advantages on v3 prompts mixed with others
    its = [two, item({"key": {"tonic": "C", "mode": "major"}})]
    toks = [tk, in_tk, out_tk, no_bass, few, narrow, tk, in_tk] + [tk] * 8
    only = G.credit_fams("key+range")
    scored = [G._score((t, its[k // 8], None, "pair", 0.75, 1.0, only, (10.0, 20.0, 30.0))) for k, t in enumerate(toks)]
    assert all("range_parts" in s[1]["stops"]["10"] and len(s[2]) == 3 for s in scored[:8])
    summ = G.summarize(its, [s[0] for s in scored], [s[1] for s in scored], 8, only)
    assert abs(summ["range_play"] - 14 / 16) < 1e-12 and 0 < summ["range_guard_low"] < 1 and summ["range_span"] > 5
    assert all(k in summ for k in ("range_part_pass", "range_part_pass_chance@10", "range_in@20", "range_in_chance@30",
                                   "range_play@10", "range_pass_chance@20", "range_guard"))
    args = Namespace(group=8, credit="pair", w_seq=0.25, w_tok=1.0, adv_clip=20.0, scale_ema=0.9, credit_fams="key+range",
                     stops="10/20/30")
    adv, live, st = G.step_advantages([s[0] for s in scored], [s[2] for s in scored], its, [s[1] for s in scored], args, {})
    assert live and len(adv) == 16 and all(np.isfinite(x).all() for x in adv) and "tok_range_std" in st
    json_ok = __import__("json").dumps([s[1] for s in scored])                      # the rollout files store the info
    assert "range_parts" in json_ok


def test_range_dense():
    """--range_dense, the exact range loss: it judges the notes the sampled credit judges, with the same cost for
    every pitch; a model that ignores the request gains nothing on average; its gradient is the sampled credit's
    on average and touches no other token; one prompt per sample (--group 1) goes through the trainer's scoring;
    and a training step lowers the probability of pitches outside the requested range."""
    import numpy as np
    import torch
    import credit as C
    import grpo as G
    P3 = C.P3
    part = lambda g, lo, hi, kind="window": {"instrument": g, "programs": list(P3.INSTRUMENTS[g]["programs"]),  # noqa: E731
                                             "kind": kind, "low": lo, "high": hi}
    two = item({"range": {"parts": [part("piano", "C3", "C5"), part("bass", "A1", None, "floor")]}})
    v = two["params"]["range"]

    # the cost of every pitch of every program of the instrument
    rows = C.range_dense_parts(v, 1.0)
    x = np.arange(128)
    progs = list(P3.INSTRUMENTS["piano"]["programs"])
    assert len(progs) > 1 and rows[0]["cols"].tolist() == [11000 + 128 * g + p for g in progs for p in range(128)]
    assert all(np.array_equal(rows[0]["out"][128 * k:128 * k + 128], ((x < 48) | (x > 72)).astype(np.float32))
               for k in range(len(progs)))
    assert np.allclose(rows[0]["chance"][:128], C.Q_INST["piano"]) and np.array_equal(rows[1]["out"][:128], x < 33)
    assert np.allclose(C.range_dense_parts(v, 0.5)[0]["chance"], np.minimum(rows[0]["chance"], 0.5))
    # it is the sampled credit's penalty and chance, pitch by pitch
    for pitch in (40, 48, 60, 72, 73, 90):
        tk1 = tokens([(i * 0.5, i * 0.5 + 0.4, pitch) for i in range(20)])
        q = C.penalties(tk1, item({"range": {"parts": [v["parts"][0]]}}), chance_cap=1.0)["range"]
        assert q["pen"][2] == rows[0]["out"][pitch] and abs(q["chance"][2] - rows[0]["chance"][pitch]) < 1e-6
    # zero over the ranges the generator draws, for every pitch: ignoring the request gains nothing
    for g in P3.INSTRUMENTS:
        mean = np.zeros(128)
        for lo, hi, pr in C.INST_RANGES[g]:
            alt = part(g, None if lo == 0 else P3.pitch_name(lo), None if hi == 127 else P3.pitch_name(hi))
            d = C.range_dense_parts({"parts": [alt]}, 1.0)[0]
            mean += pr * (d["out"] - d["chance"])[:128]
        assert np.abs(mean).max() < 1e-6, g

    # which tokens, and how much each counts: the judged notes of the longest cut, by the stops that contain them
    piano = tokens([(i, i + 0.8, 48 + (5 * i) % 30) for i in range(32)])                 # one note a second for 32 s
    bass = tokens([(i + 0.25, i + 0.9, 28 + (3 * i) % 16) for i in range(32)], inst=33)
    violin = tokens([(i + 0.5, i + 0.9, 88 + i % 5) for i in range(32)], inst=40)
    tk = merge(piano, bass, violin)
    few = merge(piano[:15], bass[:15])                                                     # 10 notes: under the gate
    stops = (10.0, 20.0, 30.0)
    only = G.credit_fams("key+range")
    its = [two, item({"key": {"tonic": "C", "mode": "major"}}), two]
    toks = [tk, tk, few]
    scored = [G._score((t, it, None, "pair", 0.75, 1.0, only, stops)) for t, it in zip(toks, its)]
    rewards, infos, pens = ([s[k] for s in scored] for k in range(3))
    args = Namespace(group=1, chance_cap=1.0, credit="pair", w_seq=0.0, w_tok=0.0, adv_clip=20.0, scale_ema=0.9,
                     credit_fams="key+range", stops="10/20/30")
    d = G.dense_range(its, pens, infos, args, stops)
    assert d[1] is None and d[2] is None and len(d[0]) == 2       # no range asked; gated at every stop
    cuts = infos[0]["cuts"]
    assert all("gate_why" not in infos[0]["stops"][lab] for lab in ("10", "20", "30")) and cuts[0] < cuts[1] < cuts[2]
    arr = np.array(tk)
    for j, prog in enumerate((0, 33)):
        pos, w, cols, out, ch = d[0][j]
        assert pos.tolist() == [i for i in range(cuts[-1]) if i % 3 == 2 and (arr[i] - 11000) // 128 == prog]
        assert np.allclose(w, [sum(i < c for c in cuts) / 3 for i in pos]) and {round(float(z), 3) for z in w} == {0.333, 0.667, 1.0}
        assert np.array_equal(cols, rows[j]["cols"]) and np.array_equal(out, rows[j]["out"])
        sel = pens[0][-1]["range"]["part"] == j                   # the same notes the sampled credit judges
        assert sorted(pos.tolist()) == np.nonzero(sel & (pens[0][-1]["range"]["cls"] == C.NOTE))[0].tolist()
    whole = [G._score((t, it, None, "pair", 0.75, 1.0, only)) for t, it in zip(toks, its)]     # without stop times
    dw = G.dense_range(its, [s[2] for s in whole], [s[1] for s in whole], args, ())
    assert dw[1] is None and dw[2] is None and all((g[1] == 1).all() for g in dw[0]) and len(dw[0][0][0]) == 32
    # one prompt per sample: the step's advantages and metrics still work, and with both weights 0 nothing is sampled credit
    adv, live, st = G.step_advantages(rewards, pens, its, infos, args, {})
    assert not live and all(not np.asarray(a).any() for a in adv)
    summ = G.summarize(its, rewards, infos, 1, only)
    assert 0 < summ["range_play"] <= 1 and "range_pass@20" in summ and summ["groups_no_spread"] == 1.0

    # the loss: expectation of the sampled credit over the pitch, and nothing for any other token
    torch.manual_seed(0)
    V = G.MIDI_HI - G.MIDI_LO
    logits = torch.zeros(4, V)
    cols = torch.as_tensor(rows[0]["cols"])
    logits[:, cols] = torch.randn(4, len(cols)) * 2
    logits.requires_grad_(True)
    grp = [(np.array([1, 3]), np.array([1.0, 0.5], dtype=np.float32), rows[0]["cols"], rows[0]["out"], rows[0]["chance"])]
    loss, s_out, s_ch, s_w = G.range_dense_loss(logits, grp)
    loss.backward()
    p = torch.softmax(logits.detach()[:, cols], -1)
    cost = torch.as_tensor(rows[0]["out"] - rows[0]["chance"])
    want = 1.0 * (p[1] * cost).sum() + 0.5 * (p[3] * cost).sum()
    assert abs(float(loss.detach()) - float(want)) < 1e-6 and abs(s_w - 1.5) < 1e-9
    assert abs(s_out - float((p[1] * torch.as_tensor(rows[0]["out"])).sum() + 0.5 * (p[3] * torch.as_tensor(rows[0]["out"])).sum())) < 1e-5
    assert abs((s_out - s_ch) - float(want)) < 1e-5
    g = logits.grad
    other = torch.ones(V, dtype=torch.bool)
    other[cols] = False
    assert not g[0].any() and not g[2].any() and not g[:, other].any()          # other positions, other tokens: untouched
    # REINFORCE with the same cost: draw the pitch, credit the drawn token with -(cost), average the gradients
    draws = torch.multinomial(p[1], 400000, replacement=True)
    cost_mean = torch.zeros(len(cols)).index_add_(0, draws, cost[draws]) / len(draws)        # E[cost(a) e_a]
    sampled = cost_mean - p[1] * float(cost[draws].mean())                                  # E[cost(a) (e_a - p)]
    assert (g[1, cols] - sampled).abs().max() < 2e-3 and g[1, cols].abs().max() > 0.01
    assert torch.allclose(g[3, cols], 0.5 * p[3] * (cost - (p[3] * cost).sum()), atol=1e-6)

    # a training step with the loss alone: the out-of-range probability at the marked positions falls
    model = tiny_model()
    G.add_lora(model, 4, 8)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    seqs = seqs_for_test()
    dev = torch.device("cpu")
    dense = [[(np.array([2, 5]), np.array([1.0, 1.0], dtype=np.float32), rows[0]["cols"], rows[0]["out"], rows[0]["chance"])],
             None, [(np.array([7]), np.array([1.0], dtype=np.float32), rows[1]["cols"], rows[1]["out"], rows[1]["chance"])]]
    targs = Namespace(micro_bs=2, beta=0.0, max_grad_norm=1.0, range_dense=1.0)
    zero = [np.zeros(12, dtype=np.float32) for _ in seqs]

    def out_mass():
        model.eval()
        ids, mask, start, comp = G.collate(seqs, range(3), dev)
        with torch.no_grad():
            lg = G.midi_logprobs(model, ids, mask, start, comp.size(1), with_logits=True)[2]
            return [float(G.range_dense_loss(lg[r], dense[r])[1]) for r in (0, 2)]

    m0 = out_mass()
    opt = torch.optim.AdamW(G.lora_params(model), lr=1e-2)
    first = G.train_step(model, opt, seqs, zero, targs, dev, dense)
    for _ in range(5):
        last = G.train_step(model, opt, seqs, zero, targs, dev, dense)
    m1 = out_mass()
    assert m1[0] < m0[0] and m1[1] < m0[1], (m0, m1)
    assert abs(first["dense_n"] - 3) < 1e-9 and abs(first["dense_out"] - (m0[0] + m0[1]) / 3) < 1e-4
    assert abs(first["dense_gap"] - (first["dense_out"] - first["dense_chance"])) < 1e-9 and last["dense_gap"] < first["dense_gap"]
    assert first["pg_loss"] == 0.0 and first["grad_norm"] > 0
    plain = G.train_step(model, opt, seqs, zero, Namespace(micro_bs=2, beta=0.0, max_grad_norm=1.0), dev)   # no dense: as before
    assert "dense_gap" not in plain


def test_range_target():
    """--range_target: the loss is the KL from the starting model's in-range pitches (renormalised) to the model's;
    zero with zero gradient at that target; narrowing inside the range or playing outside raises it; it touches
    no other token; and a training step moves mass into the range without narrowing what is played there."""
    import numpy as np
    import torch
    import credit as C
    import grpo as G
    P3 = C.P3
    part = {"instrument": "piano", "programs": list(P3.INSTRUMENTS["piano"]["programs"]), "kind": "window",
            "low": "C3", "high": "C5"}
    row = C.range_dense_parts({"parts": [part]}, 1.0)[0]
    cols = torch.as_tensor(row["cols"])
    inside = 1.0 - torch.as_tensor(row["out"])
    torch.manual_seed(0)
    V = G.MIDI_HI - G.MIDI_LO
    ref = torch.zeros(4, V)
    ref[:, cols] = torch.randn(4, len(cols)) * 2
    grp = [(np.array([1, 3]), np.array([1.0, 0.5], dtype=np.float32), row["cols"], row["out"], row["chance"])]
    ref_p = torch.softmax(ref[:, cols], -1)
    target = ref_p * inside / (ref_p * inside).sum(-1, keepdim=True)

    def loss_of(logits):
        logits = logits.clone().requires_grad_(True)
        loss, s = G.range_target_loss(logits, ref, grp)
        loss.backward()
        return float(loss.detach()), s, logits.grad

    # the starting model itself: the loss is -log of its mass in range, per position and weight
    l0, s0, g0 = loss_of(ref)
    m = (ref_p * inside).sum(-1)
    assert abs(l0 - float(-torch.log(m[1]) - 0.5 * torch.log(m[3]))) < 1e-4 and abs(s0["w"] - 1.5) < 1e-9
    assert abs(s0["ref_in"] - float(m[1] + 0.5 * m[3])) < 1e-5 and abs(s0["out"] - float(1 - m[1] + 0.5 * (1 - m[3]))) < 1e-5
    assert abs(s0["ent_target"] - s0["ent_model"]) < 1e-4                  # same preferences among the pitches in range
    other = torch.ones(V, dtype=torch.bool)
    other[cols] = False
    assert not g0[0].any() and not g0[2].any() and not g0[:, other].any() and g0[1, cols].abs().max() > 1e-3
    # at the target: zero loss, zero gradient
    at = torch.zeros(4, V)
    at[:, cols] = torch.log(target + 1e-30).clamp_min(-60.0)
    l1, s1, g1 = loss_of(at)
    assert abs(l1) < 1e-4 and g1.abs().max() < 1e-4 and s1["out"] < 1e-6
    # narrowing inside the range (the collapse of rl_v3_dense_w10) costs, though no mass is out of range
    sharp = torch.zeros(4, V)
    sharp[:, cols] = (3.0 * torch.log(target + 1e-30)).clamp_min(-60.0)
    l2, s2, _ = loss_of(sharp)
    assert l2 > 0.05 and s2["out"] < 1e-6 and s2["ent_model"] < s1["ent_model"] - 0.05
    # all mass on the in-range pitch farthest from where the starting model plays: worse than the starting model
    far = torch.full((4, V), 0.0)
    worst = (target + (1 - inside) * 9).argmin(-1)
    far[:, cols] = -60.0
    for r in range(4):
        far[r, cols[worst[r]]] = 0.0
    l3, _, _ = loss_of(far)
    assert l3 > l0 and l3 > l2
    # a range the starting model gives nothing: the target is uniform over the range, not undefined
    none = torch.full((4, V), 0.0)
    none[:, cols] = torch.where(inside > 0, torch.tensor(-200.0), torch.tensor(0.0))
    lz, sz = G.range_target_loss(ref.clone(), none, grp)
    assert torch.isfinite(lz) and abs(sz["ent_target"] - 1.5 * float(torch.log(inside.sum()))) < 1e-2

    # training steps with the loss alone: mass moves into the range, the in-range entropy follows the target's
    model = tiny_model()
    G.add_lora(model, 4, 8)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    seqs = seqs_for_test()
    dev = torch.device("cpu")
    dense = [[(np.array([2, 5]), np.array([1.0, 1.0], dtype=np.float32), row["cols"], row["out"], row["chance"])], None, None]
    targs = Namespace(micro_bs=2, beta=0.0, max_grad_norm=1.0, range_target=1.0)
    zero = [np.zeros(12, dtype=np.float32) for _ in seqs]
    opt = torch.optim.AdamW(G.lora_params(model), lr=1e-2)
    first = G.train_step(model, opt, seqs, zero, targs, dev, dense)
    for _ in range(8):
        last = G.train_step(model, opt, seqs, zero, targs, dev, dense)
    assert abs(first["dense_n"] - 2) < 1e-9 and abs(first["target_kl"] + np.log(first["target_ref_in"])) < 0.05
    assert abs(first["dense_out"] - (1 - first["target_ref_in"])) < 1e-4            # before any step the model is the start
    assert last["dense_out"] < first["dense_out"] and last["target_kl"] < first["target_kl"]
    assert abs(last["target_ent"] - first["target_ent"]) < 1e-4                    # the target does not move
    assert last["target_ent_model"] > first["target_ent"] - 0.3                    # no narrowing
    assert first["pg_loss"] == 0.0 and first["grad_norm"] > 0 and "target_loss" in first
    both = Namespace(micro_bs=2, beta=0.04, max_grad_norm=1.0, range_target=1.0)    # with the KL anchor on
    assert G.train_step(model, opt, seqs, zero, both, dev, dense)["kl"] >= 0


def test_environment_v3():
    """--bench v3: the trainer draws benchmark v3's prompts from the training captions."""
    import credit as C
    import grpo as G
    path = HERE.parent / "oscar" / "captions" / "midicaps_train10k_stripped_qwen38_27b.jsonl"
    args = Namespace(seed=0, prompts_per_step=16, bench="v3", captions=str(path))
    caps = G.load_caps(args)
    groups = {c["caption_id"]: c["range_groups"] for c in caps}
    solo = {c["caption_id"] for c in caps if c["n_pitched"] <= 1}
    a = G.draw_items(caps, 3, args)
    assert a == G.draw_items(caps, 3, args) and a != G.draw_items(caps, 4, args) and len({it["id"] for it in a}) == 16
    kinds, sizes, limits = set(), set(), set()
    for step in range(40):
        for it in G.draw_items(caps, step, args):
            assert max(it["templates"].values()) <= 2                   # the held-out wording never trains
            if "range" in it["params"]:
                parts = it["params"]["range"]["parts"]
                assert 1 <= len(parts) <= len(groups[it["caption_id"]])
                assert {p["instrument"] for p in parts} <= set(groups[it["caption_id"]])
                for p in parts:
                    assert p["instrument"] in it["prompt"]
                    assert C.P3.bounds(p) in {(lo, hi) for lo, hi, _ in C.INST_RANGES[p["instrument"]]}
                    kinds.add(p["kind"])
                sizes.add(len(parts))
            if "polyphony" in it["params"]:
                lp = it["limit_probs"]
                assert abs(sum(lp.values()) - 1) < 1e-12 and it["params"]["polyphony"]["max"] in lp
                assert (1 in lp) == (it["caption_id"] in solo and "intervals" not in it["params"])
                limits.add(it["params"]["polyphony"]["max"])
    assert kinds == {"window", "floor", "ceiling"} and {1, 2, 3} <= sizes and limits == {1, 4, 8}
    plain = Namespace(seed=0, prompts_per_step=16, combos="key/key+polyphony/intervals")     # no range: v0's own draw
    assert G.draw_items(caps, 5, plain) == G.draw_items(caps, 5, Namespace(**vars(plain), bench="v3"))


def test_range_pairs():
    """--range_pairs (pairs.py): range prompts come as twins that differ in the range sentences alone and give each
    restricted instrument disjoint ranges; the chance baseline is taken over the pair, so every pitch in home has
    chance 0.5, penalty minus chance sums to zero over the twins, and a sample's reward averages 0.5 over them."""
    import numpy as np
    import credit as C
    import grpo as G
    import pairs as PR
    P3 = C.P3
    for g, (a, b) in PR.SPLITS.items():                       # at least an octave of home on each side
        h0, h1 = P3.INSTRUMENTS[g]["home"]
        assert a - h0 >= 12 and h1 - b + 1 >= 12, g
    path = HERE.parent / "oscar" / "captions" / "midicaps_train10k_stripped_qwen38_27b.jsonl"
    args = Namespace(seed=0, prompts_per_step=16, bench="v3", captions=str(path), range_pairs=True,
                     combos="range/key+range/polyphony+range/key+polyphony+range/key")
    caps = G.load_caps(args)
    assert G.draw_items(caps, 3, args) == G.draw_items(caps, 3, args)
    kinds, n_pairs, sizes = set(), 0, set()
    shapes = {"window": 0, "inner": 0, "split": 0}            # counted from both twins
    for step in range(60):
        items = G.draw_items(caps, step, args)
        by_id = {it["id"]: it for it in items}
        assert len(items) == 16 == len(by_id)
        for it in items:
            assert max(it["templates"].values()) <= 2
            if "range" not in it["params"]:
                assert "pair" not in it
                continue
            parts = it["params"]["range"]["parts"]
            for p in parts:
                h0, h1 = P3.INSTRUMENTS[p["instrument"]]["home"]
                q = C.part_q(p)
                assert list(P3.bounds(p)) in p["alts"] and len(p["alts"]) == 2
                inside = np.zeros(128, bool)                  # chance 0.5 in either range of the pair, 1 elsewhere
                for lo, hi in p["alts"]:
                    assert not inside[lo:hi + 1].any()
                    inside[lo:hi + 1] = True
                assert np.allclose(q, np.where(inside, 0.5, 1.0))
                kinds.add((p["instrument"] == "bass", p["kind"]))
            if it["pair"] not in by_id:                       # the last slot of a step can hold half a pair
                assert it["id"].endswith("_15") and it["pair_side"] == 0
                continue
            tw = by_id[it["pair"]]
            assert tw["pair"] == it["id"] and tw["pair_side"] != it["pair_side"]
            assert all(tw[k] == it[k] for k in ("caption_id", "caption", "templates", "combo", "families"))
            assert {f: v for f, v in tw["params"].items() if f != "range"} == \
                   {f: v for f, v in it["params"].items() if f != "range"}
            assert tw.get("limit_probs") == it.get("limit_probs")
            rest = []
            for x in (it, tw):                                # without their range sentences the prompts are the same
                s = x["prompt"]
                for sent in P3.range_sentences(x["params"]["range"], x["templates"]["range"]):
                    assert s.count(sent) == 1
                    s = s.replace(sent, "<R>")
                rest.append(s)
            assert rest[0] == rest[1] and it["prompt"] != tw["prompt"]
            for p, q in zip(parts, tw["params"]["range"]["parts"]):
                (lo, hi), (lo2, hi2) = P3.bounds(p), P3.bounds(q)
                h0, h1 = P3.INSTRUMENTS[p["instrument"]]["home"]
                assert p["instrument"] == q["instrument"] and p["alts"] == q["alts"]
                assert hi < lo2 or hi2 < lo                   # no pitch in both
                cover = all((lo <= x <= hi) != (lo2 <= x <= hi2) for x in range(h0, h1 + 1))
                assert p["shape"] == q["shape"]
                if p["shape"] == "window":                    # a window pair: anywhere in home
                    assert p["kind"] == q["kind"] == "window"
                    for a, b in ((lo, hi), (lo2, hi2)):
                        assert h0 <= a and b <= h1 and PR.MIN_WIDTH <= b - a <= P3.INSTRUMENTS[p["instrument"]]["widths"][1]
                    shapes["window"] += 1
                    shapes["inner"] += min(lo, lo2) > h0 and max(hi, hi2) < h1 and abs(max(lo, lo2) - min(hi, hi2)) > 1
                else:                                         # a split pair: home, exactly one of the two
                    assert cover
                    s = max(lo, lo2)
                    assert PR.SPLITS[p["instrument"]][0] <= s <= PR.SPLITS[p["instrument"]][1]
                    shapes["split"] += 1
            n_pairs += it["pair_side"] == 0
            sizes.add(len(parts))
    assert kinds == {(False, "window"), (False, "floor"), (False, "ceiling"), (True, "window"), (True, "floor")}
    assert n_pairs > 200 and {1, 2} <= sizes
    tot = shapes["window"] + shapes["split"]                  # about half window pairs, many with room on every side
    assert 0.4 < shapes["window"] / tot < 0.6 and shapes["inner"] > 0.2 * shapes["window"], shapes

    # one sample under both twins: the penalties add up to twice the chance, and the reward averages 0.5
    part = lambda g, lo, hi, kind: {"instrument": g, "programs": list(P3.INSTRUMENTS[g]["programs"]),  # noqa: E731
                                    "kind": kind, "low": lo, "high": hi}
    lo_p, hi_p = part("piano", None, "B3", "ceiling"), part("piano", "C4", "C#6", "window")
    lo_b, hi_b = part("bass", "E1", "D#2", "window"), part("bass", "E2", None, "floor")
    for a, b in ((lo_p, hi_p), (lo_b, hi_b)):
        a["alts"] = b["alts"] = [list(P3.bounds(a)), list(P3.bounds(b))]
    piano = tokens([(i * 0.5, i * 0.5 + 0.4, p) for i, p in enumerate((48, 50, 52, 55, 57, 60, 62, 64, 67, 69, 72, 84))])
    bass = tokens([(i * 0.5 + 0.1, i * 0.5 + 0.4, p) for i, p in enumerate((28, 31, 33, 35, 36, 38, 40, 43, 45, 47))], inst=33)
    drums = tokens([(i * 0.5 + 0.3, i * 0.5 + 0.4, 36) for i in range(8)], inst=128)
    tk = merge(piano, bass, drums)
    ch = lambda q: {"range": {"pass": q["chance_pass"], "partial": q["chance_partial"], "weight": 1.0, "parts": q["parts"]}}  # noqa: E731
    twins = [item({"range": {"parts": [lo_p, hi_b]}}), item({"range": {"parts": [hi_p, lo_b]}})]
    pens = [C.penalties(tk, t, chance_cap=1.0)["range"] for t in twins]
    judged = pens[0]["cls"] == C.NOTE
    assert judged.sum() == 22 and np.allclose(pens[0]["chance"], pens[1]["chance"])
    assert np.allclose(pens[0]["chance"][judged], 0.5)
    assert np.allclose((pens[0]["pen"] + pens[1]["pen"])[judged], 1.0)        # out of range under exactly one twin
    assert all(r["fit"] == 0.0 for q in pens for r in q["parts"])             # each part crosses its split
    assert abs(np.mean([RL.reward(tk, t, ch(q))[0] for t, q in zip(twins, pens)]) - 0.5) < 1e-9
    high_only = merge(tokens([(i * 0.5, i * 0.5 + 0.4, 60 + i) for i in range(12)]), bass, drums)     # piano from C4 up
    one = [item({"range": {"parts": [v]}}) for v in (lo_p, hi_p)]
    q = [C.penalties(high_only, t, chance_cap=1.0)["range"] for t in one]
    r = [RL.reward(high_only, t, ch(x))[0] for t, x in zip(one, q)]
    assert q[0]["parts"][0]["fit"] == 0.5 == q[1]["parts"][0]["fit"] and abs(sum(r) / 2 - 0.5) < 1e-9 and r[1] > 0.5 > r[0]
    rows = C.range_dense_parts(twins[0]["params"]["range"], 1.0)              # the exact loss sees the same baseline
    x = np.arange(128)
    assert np.allclose(rows[0]["chance"][:128][36:86], 0.5) and np.array_equal(rows[0]["out"][:128], (x > 59).astype(np.float32))
    assert np.allclose(rows[1]["chance"][:128], np.where((x >= 28), 0.5, 1.0))
    # benchmark parts (no "alts") keep the benchmark's baseline
    plain = part("piano", "C3", "C5", "window")
    assert C.part_q(plain) is C.Q_INST["piano"] and C.part_fit(plain, 63, 63) == C.fit_chance("piano", 63, 63)


if __name__ == "__main__":
    test_range_pairs()
    test_reward()
    test_credit()
    test_credit_fams()
    test_stops()
    test_environment()
    test_v3_range()
    test_range_dense()
    test_range_target()
    test_environment_v3()
    test_trainer()
    print("all rl tests passed")
