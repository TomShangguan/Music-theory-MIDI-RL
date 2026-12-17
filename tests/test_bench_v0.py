"""scripts/27_bench_v0.py: the benchmark's time stop applied to finished samples (no bench files needed)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("bench_v0", ROOT / "scripts" / "27_bench_v0.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

# (time, duration, note) triplets with onsets 0, 14.99 s, 15.00 s, 15.01 s, 16.00 s (AMT ticks of 10 ms)
T = [0, 10050, 11060, 1499, 10050, 11062, 1500, 10050, 11064, 1501, 10050, 11065, 1600, 10050, 11067]


def test_cut_at_stop_matches_the_generators_stop_rule():
    assert B.cut_at_stop(T, 15) == (T[:9], True)         # stops at the first onset after 15 s (15.00 s is kept)
    assert B.cut_at_stop(T[:9], 15) == (T[:9], False)    # never passes 15 s: the whole sample
    assert B.cut_at_stop(T, 0.5) == (T[:3], True)
    bad = [0, 10050, 11060, 1499, 2000, 11062]           # a late time token in a duration slot also stops it,
    assert B.cut_at_stop(bad, 15) == (bad[:3], True)     # and only whole triplets are kept


def test_first_per_combo_keeps_file_order():
    rows = [{"id": i, "meta": {"combo": c}} for i, c in enumerate("aabab" "bcab")]
    assert [r["id"] for r in B.first_per_combo(rows, 2)] == [0, 1, 2, 4, 6]


def test_pass_at_k_and_mixed_groups():
    assert B.pass_at_k(16, 0, 8) == 0.0 and B.pass_at_k(16, 9, 8) == 1.0   # fewer than 8 fails: some pass is certain
    assert abs(B.pass_at_k(16, 1, 8) - 0.5) < 1e-12                          # the one pass is in half the groups of 8
    assert abs(B.pass_at_k(16, 4, 1) - 0.25) < 1e-12
    assert B.mixed(16, 0, 8) == 0.0 and B.mixed(16, 16, 8) == 0.0             # all fail / all pass: no GRPO signal
    assert abs(B.mixed(16, 1, 8) - 0.5) < 1e-12
    assert abs(B.mixed(16, 8, 16) - 1.0) < 1e-12


def test_swap_sets_take_whole_sets_from_the_same_combination():
    items = {f"{c}{j}": {"combo": c, "params": {"x": f"{c}{j}"}} for c in "ab" for j in range(5)}
    sets = B.swap_sets(items, list(items), m=3)
    assert sorted(sets) == sorted(items)
    for i, ss in sets.items():
        assert len({s["x"] for s in ss}) == 3                                  # 3 different other items
        assert all(s["x"][0] == i[0] and s["x"] != i for s in ss)              # same combination, never its own
    fewer = B.swap_sets(items, ["a0", "a1", "a2", "b0", "b1"], m=3)
    assert len(fewer["a0"]) == 2 and len(fewer["b0"]) == 1                     # all the others when fewer than m
    assert B.swap_sets(items, [f"a{j}" for j in range(5)], m=3)["a0"] == sets["a0"]  # fixed per item
    with pytest.raises(SystemExit):
        B.swap_sets(items, ["a0", "b0", "b1"], m=3)                            # a0 has nothing to swap with


class FakeReward:
    """Stands in for bench/v0/reward.py: the gate needs 2 notes; a constraint {type: v} is met when v is a note."""

    @staticmethod
    def score(tokens, item):
        return {"gate": len(tokens) >= 2, "all": all(v in tokens for v in item["params"].values())}

    @staticmethod
    def parsed(tokens, item):
        return tokens, None, 0.0, False

    @staticmethod
    def run_check(fam, v, notes, parts):
        return v in notes, 0.0, ""

    @staticmethod
    def per_instrument(params):
        return False


class FakeFullReward(FakeReward):
    """FakeReward with the whole result of reward.score, for the by-length rows."""

    @staticmethod
    def score(tokens, item):
        gate = len(tokens) >= 2
        checks = {f: (gate and v in tokens, 0.0, "") for f, v in item["params"].items()}
        return {"gate": gate, "all": all(c[0] for c in checks.values()), "checks": checks, "n_notes": len(tokens),
                "max_onset_events": 1, "last_onset_s": 0.0}


class FakePartsReward(FakeReward):
    """A set with "poly" needs the per-instrument parts, which parsed leaves out when the item has no "poly"."""
    WINDOW_S = None

    @staticmethod
    def per_instrument(params):
        return "poly" in params

    @staticmethod
    def parse_parts(tokens):
        return {0: list(tokens)}

    @staticmethod
    def window(notes, w):
        return notes

    @staticmethod
    def run_check(fam, v, notes, parts):
        if fam == "poly":
            return len(parts[0]) <= v, 0.0, ""  # a TypeError if parts were not built
        return v in notes, 0.0, ""


def test_cut_notes_is_the_first_3n_tokens():
    assert B.cut_notes(T, 2) == T[:6]                                         # 2 notes = 2 triplets = 6 tokens
    assert B.cut_notes(T, 5) == T and B.cut_notes(T, 682) == T                # a shorter sample comes back whole
    whole = list(range(B.N_NEW))
    assert len(B.cut_notes(whole, 32)) == 96 and B.cut_notes(whole, 682) == whole
    assert B.NOTES[-1] * 3 == B.N_NEW and list(B.NOTES) == sorted(B.NOTES)   # the last length is the whole sample
    with pytest.raises(ValueError):
        B.cut_notes(T, 0)


def test_swap_sets_any_take_whole_sets_from_any_other_item():
    items = {f"{c}{j}": {"combo": c, "params": {"x": f"{c}{j}"}} for c in "ab" for j in range(5)}
    sets = B.swap_sets_any(items, list(items), m=4)
    assert sorted(sets) == sorted(items)
    for i, ss in sets.items():
        xs = [s["x"] for s in ss]
        assert len(set(xs)) == 4 and i not in xs                               # 4 different other items
    assert B.swap_sets_any(items, list(reversed(items)), m=4) == sets          # fixed per item, whatever the order
    every = B.swap_sets_any(items, list(items), m=20)
    assert all(sorted(s["x"] for s in ss) == sorted(set(items) - {i}) for i, ss in every.items())  # any combination
    with pytest.raises(SystemExit):
        B.swap_sets_any(items, ["a0"], m=3)


def test_swap_hits_builds_parts_for_sets_of_another_combination():
    r, hits = B.swap_hits(FakePartsReward, [1, 2, 3], {"params": {"key": 1}}, [{"key": 2}, {"poly": 3, "key": 3},
                                                                               {"poly": 2}])
    assert r["gate"] and hits == [{"key": True}, {"poly": True, "key": True}, {"poly": False}]


def test_length_rows_score_every_prefix(monkeypatch):
    monkeypatch.setitem(B._REWARDS, "fake", FakeFullReward)
    same, anyp = [{"key": 2}, {"key": 6}], [{"key": 4, "range": 1}, {"range": 9}]
    rows = B.length_rows(("fake", [1, 2, 3, 4, 5, 6], {"params": {"key": 5}}, same, anyp, [1, 2, 3]))
    got = {r["notes"]: r for r in rows}
    assert [got[n]["have"] for n in (1, 2, 3)] == [1, 2, 2]                  # the sample has 2 notes
    assert [got[n]["all"] for n in (1, 2, 3)] == [False, True, True]          # its own key (5) is in note 2
    assert [got[n]["chance"] for n in (1, 2)] == [0.5, 1.0]                   # same combination: 2 at once, 6 later
    assert [got[n]["chance_any"] for n in (1, 2)] == [0.0, 0.5]               # any prompt: {4, 1} needs note 2
    assert got[1]["types"] == {"key": False} and got[1]["chance_types"] == {"key": 0.5}


def test_passk_length_rows_count_passes_per_prefix(monkeypatch):
    monkeypatch.setitem(B._REWARDS, "fake", FakeFullReward)
    rows = B.passk_length_rows(("fake", [[1, 2, 3, 4, 5, 6], [5, 9, 9]], {"params": {"key": 5}},
                                [{"key": 2}, {"key": 9}], [1, 2]))
    assert rows == [{"notes": 1, "gate": 2, "c": 1, "c_chance": [1, 1]},
                    {"notes": 2, "gate": 2, "c": 2, "c_chance": [1, 1]}]


def test_bylen_summary_means_and_paired_differences():
    def row(name, i, ok, chance, chance_any):
        x = {"notes": 2, "have": 2, "gate": True, "all": ok, "pitched": 20, "crowd": 1, "drums": 0, "rests": 0,
             "last_s": 1.0, "types": {"key": ok}, "chance": chance, "chance_types": {"key": chance},
             "chance_any": chance_any}
        return {"name": name, "id": i, "by_n": [x]}
    rows = [row("base", "a", True, 0.5, 0.25), row("base", "b", False, 0.0, 0.0),
            row("sftv0r10-ep3", "a", True, 0.5, 0.5), row("sftv0r10-ep3", "b", True, 0.25, 0.0)]
    s = B.bylen_summary(rows, B.order_names(["sftv0r10-ep3", "base"]), [2])
    b, f = (s["models"][nm]["by_length"][0] for nm in ("base", "sftv0r10-ep3"))
    assert b["all_met"][0] == 0.5 and f["all_met"][0] == 1.0 and b["chance"][0] == 0.25
    assert f["chance_any_prompt"][0] == 0.25 and f["above_chance"][0] == 0.625
    assert b["all_met"][1] <= b["all_met"][0] <= b["all_met"][2]
    assert (s["models"]["sftv0r10-ep3"]["key"], s["models"]["base"]["label"]) == ("abc_sft", "Base MIDI-LLM")
    p = s["paired"][0]
    assert (p["a"], p["b"], p["prompts"]) == ("base", "abc_sft", 2)
    assert p["b_minus_a"][0]["all_met"][0] == 0.5                             # 1.0 - 0.5
    assert abs(p["b_minus_a"][0]["above_chance"][0] - (0.625 - 0.25)) < 1e-12  # margins over chance
    assert B.order_names(["x", "original", "base", "sftv0r10-ep3"]) == ["base", "sftv0r10-ep3", "original", "x"]


def test_chance_files(tmp_path):
    items = {"a": {"combo": "k", "params": {"key": 1}}, "b": {"combo": "k", "params": {"key": 2}},
             "c": {"combo": "k", "params": {"key": 3}}, "d": {"combo": "k+r", "params": {"key": 1, "range": 5}},
             "e": {"combo": "k+r", "params": {"key": 2, "range": 6}}}
    (tmp_path / "out_x.jsonl").write_text("".join(json.dumps({"id": i, "sample": 0, "tokens": t}) + "\n" for i, t in
                                                  [("a", [2, 3]), ("b", [9]), ("c", [1, 9]), ("d", [2, 5]), ("e", [1, 5])]))
    assert B.chance_files(FakeReward, tmp_path, ["x"], items) == {"x": 0.5}
    got = {r["id"]: r for r in map(json.loads, (tmp_path / "chance_x.jsonl").read_text().splitlines())}
    assert got["a"]["all"] == 1.0                     # its music meets b's key (2) and c's key (3)
    assert got["b"]["all"] == 0.0                     # one note: fails the gate, so it meets nothing
    assert got["c"]["all"] == 0.5                     # meets a's key (1), not b's (2)
    assert got["d"]["all"] == 0.0 and got["d"]["types"] == {"key": 1.0, "range": 0.0}  # e's set: key 2 yes, range 6 no
    assert got["e"]["all"] == 1.0                     # d's whole set: key 1 and range 5


def test_window_files(tmp_path):
    items, outs = tmp_path / "main.jsonl", tmp_path / "out.jsonl"
    items.write_text("".join(json.dumps({"id": i, "window_s": None, "params": {}}) + "\n" for i in ("a", "b")))
    outs.write_text(json.dumps({"id": "a", "sample": 0, "tokens": T, "n_tokens": 15, "finish_reason": "length"}) + "\n"
                    + json.dumps({"id": "b", "sample": 0, "tokens": T[:6], "n_tokens": 6, "finish_reason": "stop"}) + "\n")
    n = B.window_files(outs, items, 15.0, tmp_path / "out_w15.jsonl", tmp_path / "items_w15.jsonl")
    got = [json.loads(line) for line in (tmp_path / "out_w15.jsonl").read_text().splitlines()]
    assert n == 1 and [g["finish_reason"] for g in got] == ["stop", "stop"] and [g["n_tokens"] for g in got] == [9, 6]
    assert all(json.loads(line)["window_s"] == 15.0 for line in (tmp_path / "items_w15.jsonl").read_text().splitlines())
