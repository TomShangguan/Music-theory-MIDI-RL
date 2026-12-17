"""Benchmark v2 (every sample cut at a stop time): scripts/27_bench_v0.py captions and bytime."""
import importlib.util
import json
import random
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = _load("bench_v0_bytime", "27_bench_v0.py")


def test_caption_rows_rebuild_the_caption_file(tmp_path):
    midicaps = tmp_path / "train.json"
    midicaps.write_text("\n".join(json.dumps(r) for r in [
        {"location": "lmd_full/a/aaa.mid", "caption": "x", "instrument_summary": ["Piano", "Drums"], "test_set": True},
        {"location": "lmd_full/b/bbb.mid", "caption": "y", "test_set": True},                  # no instrument list
        {"location": "lmd_full/c/ccc.mid", "caption": "z", "instrument_summary": ["Violin"]},  # no item has it
        {"caption": "w", "location": "lmd_full/d/ddd.mid", "instrument_summary": None, "test_set": False}]) + "\n")
    items = [{"caption_id": "bbb", "caption": "A solo violin."}, {"caption_id": "aaa", "caption": "Piano and drums."},
             {"caption_id": "aaa", "caption": "Piano and drums."}, {"caption_id": "ddd", "caption": "Strings."}]
    rows, n = B.caption_rows(items, midicaps)
    assert rows == [{"caption_id": "aaa", "stripped": "Piano and drums.", "instruments": ["Piano", "Drums"]},
                    {"caption_id": "bbb", "stripped": "A solo violin.", "instruments": []},
                    {"caption_id": "ddd", "stripped": "Strings.", "instruments": []}]
    assert n == {"captions": 3, "no_instruments": 2, "test_set": 2}
    with pytest.raises(SystemExit, match="not in"):
        B.caption_rows(items + [{"caption_id": "eee", "caption": "?"}], midicaps)
    with pytest.raises(SystemExit, match="two different captions"):
        B.caption_rows(items + [{"caption_id": "aaa", "caption": "Other."}], midicaps)


def test_time_draws_follow_by_time_main():
    items = {"a": {"params": {"key": "Ka"}}, "b": {"params": {"key": "Kb", "range": "Rb"}}, "c": {"params": {"range": "Rc"}}}
    outs = [{"id": "b"}, {"id": "a"}]
    rng = random.Random(3)  # by_time.py's main: one generator, the outputs in order, each item's types in its order
    want = [{"key": rng.choice(["Ka", "Kb"]), "range": rng.choice(["Rb", "Rc"])}, {"key": rng.choice(["Ka", "Kb"])}]
    assert B.time_draws(items, outs, seed=3) == want


class FakeByTime:
    @staticmethod
    def work(job):
        tokens, item, shuf, stops = job
        return [("res", s) for s in stops], [("extra", s) for s in stops]

    @staticmethod
    def cut(tokens, stop):
        return min(len(tokens), 3 * int(stop)), 0


def test_time_rows_keep_by_time_work_and_count_drums(monkeypatch):
    monkeypatch.setitem(B._BY_TIME, "fake", FakeByTime)
    drum = B.DRUM_IDS[0]
    tokens = [0, 10001, drum, 5, 10001, 11060, 9, 10001, drum]  # a drum hit, a pitched note, a drum hit
    res, extra, kept, drums = B.time_rows(("fake", tokens, {}, {}, [1, 2, None]))
    assert res == [("res", 1), ("res", 2), ("res", None)] and extra[2] == ("extra", None)
    assert kept == [3, 6, 9] and drums == [1, 1, 2]


@pytest.mark.skipif(not (BENCH / "v0" / "by_time.py").exists(), reason="needs bench/v0")
def test_time_rows_with_the_teammates_code():
    item = json.loads((BENCH / "v0" / "main.jsonl").open(encoding="utf-8").readline())
    tokens = [0, 10050, 11060, 1499, 10050, 11062, 1500, 10050, 11064, 1600, 10050, 11067]  # onsets 0, 14.99, 15, 16 s
    res, extra, kept, _ = B.time_rows((str(BENCH), tokens, item, dict(item["params"]), [15, None]))
    R = B.by_time_module(str(BENCH)).R
    assert kept == [R.stop_index(tokens, 15)[0], len(tokens)] == [6, 12]
    assert [r[0] for r in res] == [R.score(tokens[:6], item)["gate"], R.score(tokens, item)["gate"]] == [False, False]
    assert [e[0] for e in extra] == [True, False]  # ended by the stop; the whole sample


def _row(name, i, met, other, gate=True, pitched=40, drums=0):
    """bytime_items.jsonl's row of one output at stops 10 s and full, from by_length.work-like results."""
    r = (gate, pitched, 9.5, met, other, {"polyphony": (met, 0.5, other)}, None)
    item = {"k": 1, "combo": "polyphony", "params": {"polyphony": {"max": 1, "scope": "instrument"}}}
    both = ([r, r], [(True, 0, met), (False, 0, met)], [30, 60], [drums, drums])
    return B.time_item(name, i, item, True, ["10", "full"], both)


def test_time_item_and_summary():
    rows = [_row("base", "a", True, False), _row("base", "b", False, False, gate=False, pitched=3, drums=9),
            _row("sftv0r10-ep3", "a", True, True), _row("sftv0r10-ep3", "b", True, False)]
    x = rows[1]["by_stop"][0]
    assert (x["gate"], x["pitched"], x["drums"], x["types"], x["cut"], x["line"]) == (
        False, 3, 9, {"polyphony": [False, False]}, True, False)
    assert (rows[0]["limit"], rows[0]["solo"], rows[0]["by_stop"][1]["cut"]) == (1, True, False)
    s = B.time_summary(rows, B.order_names(["sftv0r10-ep3", "base"]), ["10", "full"])
    b, f = (s["models"][nm]["by_stop"][0] for nm in ("base", "sftv0r10-ep3"))
    assert (b["all_met"][0], b["chance"][0], f["all_met"][0], f["above_chance"][0]) == (0.5, 0.0, 1.0, 0.5)
    assert (b["gate_pass"], b["gate_few_pitched"], b["few_pitched_more_drums"], b["gate_crowded"]) == (0.5, 0.5, 0.5, 0.0)
    assert (b["limit1_kept"][0], b["limit1_items"]) == (0.5, 2)
    assert b["per_type"]["polyphony"] == {"items": 2, "met": 0.5, "chance": 0.0}
    p = s["paired"][0]
    assert (p["a"], p["b"], p["prompts"]) == ("base", "abc_sft", 2)
    d = p["b_minus_a"][0]
    assert (d["all_met"][0], d["above_chance"][0], d["gate_pass"][0]) == (0.5, 0.0, 0.5)
    assert (d["per_type"]["polyphony"]["met"][0], d["limit1_kept"][0]) == (0.5, 0.5)


def test_check_full_time_compares_with_scored(tmp_path):
    rows = [{"name": "base", "id": "a", "by_stop": [{"stop": "full", "gate": True, "all": True}]},
            {"name": "base", "id": "b", "by_stop": [{"stop": "full", "gate": False, "all": False}]}]
    (tmp_path / "scored_base.jsonl").write_text(json.dumps({"id": "a", "gate": True, "all": True}) + "\n"
                                                + json.dumps({"id": "b", "gate": True, "all": False}) + "\n")
    (line,) = B.check_full_time(tmp_path, rows, ["base"])
    assert "gate 1/2 and all met 2/2 equal" in line
