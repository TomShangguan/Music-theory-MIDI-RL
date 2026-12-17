"""Repetition measures of scripts/35_bench_repeat.py (benchmark outputs, no given opening bar)."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bench_repeat", ROOT / "scripts" / "35_bench_repeat.py")
BR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(BR)

BAR = [(0.0, 60), (0.25, 64), (0.5, 67), (0.75, 72), (1.0, 62), (1.25, 65), (1.5, 69), (1.75, 74)]   # a 2 s bar


def _loop(bars: int, jitter: bool = False):
    rng = np.random.default_rng(1)
    return [(k * 2.0 + o + (rng.integers(-1, 2) / 100 if jitter else 0), p) for k in range(bars) for o, p in BAR]


def test_a_strict_loop_repeats_fully_at_its_period():
    assert BR.repeat_share(_loop(15)) == (1.0, 2.0)
    share, period = BR.repeat_share(_loop(15, jitter=True))   # onsets 10 ms off still count
    assert share == 1.0 and period == 2.0


def test_random_notes_hardly_repeat():
    rng = np.random.default_rng(0)
    notes = list(zip(rng.uniform(0, 30, 300).round(2), rng.integers(40, 84, 300)))
    share, _ = BR.repeat_share(notes)
    assert share < 0.3


def test_a_loop_that_changes_halfway():
    other = [(o, p + 2) for o, p in BAR]
    notes = _loop(7) + [(14.0 + k * 2.0 + o, p) for k in range(8) for o, p in other]
    share, period = BR.repeat_share(notes)
    assert period == pytest.approx(2.0, abs=0.02)   # within the 20 ms tolerance
    assert share == pytest.approx(13 * 8 / (14 * 8))   # only the first bar of the new loop misses


def test_too_few_notes_and_notes_after_30_s():
    assert BR.repeat_share(BAR) == (None, None)
    assert BR.repeat_share([(30.0 + o, p) for o, p in _loop(3)]) == (None, None)


def test_note_measures_count_a_unison_once():
    m = BR.note_measures(_loop(15) + [(0.0, 60)])
    assert (m["notes"], m["pitches"], m["pc"], m["span"]) == (120, 8, 6, 14)   # 60 / 72 and 62 / 74 share pitch classes
    assert m["repeat"] == 1.0 and m["ngram4"] == pytest.approx(1 - 8 / 117)


def test_drum_share_walks_tokens_like_the_benchmark():
    piano, drums = 11000 + 60, 11000 + 128 * 128 + 36
    toks = [0, 10050, piano, 50, 10050, drums, 7,        # a stray token, skipped
            100, 10000, 27512,                          # REST: not a note
            3100, 10050, drums]                         # after 30 s
    assert BR.drum_share(toks) == 0.5
    assert BR.drum_share([]) == 0.0
