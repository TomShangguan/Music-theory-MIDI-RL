"""scripts/28_bench_v0_report.py: the gate causes, the example notes and the paired file behind the report (no bench or
run files needed)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("bench_v0_report", ROOT / "scripts" / "28_bench_v0_report.py")
F = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(F)


def test_crowd_seconds_finds_the_most_crowded_onset(tmp_path):
    # two notes at 1.00 s, three at 99.99 s (one of them REST), and a stray token that is skipped
    toks = [100, 10050, 11060, 100, 10050, 11062, 9999, 10010, 11060, 9999, 10010, 27512, 5, 9999, 10010, 11064]
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({"id": "a", "tokens": toks}) + "\n" + json.dumps({"id": "b", "tokens": []}) + "\n")
    assert F.crowd_seconds(out, [{"id": "a"}, {"id": "b"}]) == [99.99, 0.0]


def test_notes_of_reads_one_output(tmp_path):
    # a piano C4 at 1.00 s, a REST (padding, not a note), a drum hit (instrument 128) at 2.00 s, and a stray token
    toks = [100, 10050, 11060, 150, 10000, 27512, 5, 200, 10010, 11000 + 128 * 128 + 36]
    out = tmp_path / "out.jsonl"
    out.write_text(json.dumps({"id": "x", "tokens": []}) + "\n" + json.dumps({"id": "a", "tokens": toks}) + "\n")
    assert F.notes_of(out, "a") == [(1.0, 60, False), (2.0, 36, True)]
    assert F.middle([3, 1, 2], key=lambda v: v) == 2


def test_cause_follows_analyze_mains_order():
    row = {"gate": False, "n_notes": 300, "max_onset_events": 65}
    assert F.cause(row, 99.5) == "ceiling" and F.cause(row, 40.0) == "crowd"
    assert F.cause(dict(row, n_notes=15), 99.5) == "few"            # too few notes counts first
    assert F.cause(dict(row, max_onset_events=64), 40.0) == "reach"  # windowed view: ended before 12 s
    assert F.cause(dict(row, gate=True), 99.5) is None


def test_paired_reads_the_benchmarks_comparison(tmp_path):
    p = tmp_path / "paired.txt"
    p.write_text("paired items 3000 (A 3000, B 3000)\n\n"
                 "pass@1 (all constraints)           A 0.059  B 0.062  B-A +0.003 [-0.007, +0.013]  n=3000\n"
                 "pass@1, 4 constraint(s)            A 0.000  B 0.000  B-A +0.000 [+0.000, +0.000]  n=200\n"
                 "per type, items where both samples pass the gate (strict pass / partial / shuffled pass):\n")
    got = F.paired(p)
    assert list(got) == ["pass@1 (all constraints)", "pass@1, 4 constraint(s)"]
    assert [round(x, 6) for x in got["pass@1 (all constraints)"]] == [0.3, -0.7, 1.3]


def test_combo_labels():
    assert F.combo_label("key+range") == "调 + 音域"
    assert F.combo_label("key+range+polyphony+intervals") == "四条都有"
    assert F.sg(-0.4) == "−0.4" and F.sg(0.3) == "+0.3" and F.sg(0.01) == "0.0"
    assert F.pct([True, False]) == 50.0 and F.pct([0.25, 0.75, 1.0, 0.0]) == 50.0  # truth values or shares


def test_spread_keeps_end_labels_apart():
    assert F.spread([10, 50], 5, 0, 100) == [10, 50]              # already apart: unchanged
    assert F.spread([20, 21, 19], 4, 0, 100) == [23, 27, 19]      # pushed up from the lowest, order kept
    assert F.spread([98, 99], 4, 0, 100) == [96, 100]             # past the top: the stack moves down


def test_passk_stats_on_two_items():
    # 8 samples per item; item a (key alone) and item b (range alone); chance from two swap sets each
    def rows(name, ca, cb):
        return [{"name": name, "view": v, "id": i, "k": 1, "combo": combo, "n": 8, "gate": 8, "c": c, "c_chance": ch,
                 "c_types": {combo: c}, "c_chance_types": [{combo: x} for x in ch]}
                for v in ("", "_w15") for i, combo, c, ch in (("a", "key", ca, [0, 8]), ("b", "range", cb, [0, 0]))]
    P = F.passk_stats(rows(F.RUNS["base"], 4, 0) + rows(F.RUNS["sft"], 8, 2))
    assert P["n"] == 8 and P["ks"] == [1, 2, 4, 8] and P["items"] == 2
    assert P["curve"]["base", ""][0] == 25.0 and P["curve"]["base", ""][-1] == 50.0
    assert abs(P["curve"]["base", ""][1] - 100 * (1 - 6 / 28) / 2) < 1e-9   # pass@2 of a: 1 - C(4,2)/C(8,2)
    assert P["chance"]["base", ""] == [25.0] * 4                            # a meets one of its two swap sets, always
    assert P["zero"]["base", ""] == 50.0 and P["zero"]["sft", ""] == 0.0
    assert P["curve"]["sft", ""][0] == 62.5 and P["diff"]["", 1][0] == 37.5
    assert P["mixed"]["base", ""] == 50.0                                   # a's group of 8 has 4 passes and 4 fails
    g = {x["k"]: x for x in P["groups"][""]}                                # all items, then each number of constraints
    assert list(g) == [None, 1] and g[None]["n"] == 2 and g[1]["base"] == 50.0 and g[1]["sft"] == 100.0
    t = {x["fam"]: x for x in P["types"][""]}                               # one constraint type alone
    assert list(t) == ["key", "range"] and (t["key"]["base"], t["key"]["cb"], t["range"]["n"]) == (100.0, 50.0, 1)
    assert list(P["combos"][""]) == ["key", "range"] and P["combos"]["_w15"]["range"]["sft"] == 100.0
    assert F.combo_order(["key+range+polyphony", "intervals", "key+range"]) == ["intervals", "key+range",
                                                                                "key+range+polyphony"]
    with pytest.raises(SystemExit):                                         # fewer samples than one RL group
        F.passk_stats([dict(r, n=4) for r in rows(F.RUNS["base"], 2, 0) + rows(F.RUNS["sft"], 4, 1)])
