"""Benchmark v3: the range constraint by number of restricted instruments, and by instrument and kind.

  python bench/v3/range_report.py --outputs "bench/oscar/outputs/RUN/out_*.jsonl" [--items bench/v3/main.jsonl]
                                  [--stops 10 20 30] [--tag NAME]
  python bench/v3/range_report.py --blind --outputs "bench/oscar/outputs/V0_RUN/out_*.jsonl" --tag NAME

A v3 range restricts one or more named instruments, each with its own range. Two tables, at each stop time:
  by number of restricted instruments   all play (each at least 8 notes) / all met (the constraint) / other
  by instrument and kind                plays / its range met / other, one row per restricted instrument
"Other" is chance: the same sample checked against ranges that other items ask of the same instruments.
Shares are of all samples of the row; a sample that fails the gate, or in which an instrument does not play,
fails.

--blind is for outputs generated before v3 existed (v0 / v2 runs): every output whose caption names one of the
four instruments is paired with a range value drawn for that caption by v3's generator. The model never saw it,
so "met" is the chance level v3 starts from for that model, and "play" shows how often the instruments are
there at all. No new generation.
"""

import argparse
import glob
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "v0"))
import prompts_v3 as P3  # noqa: E402
import reward as R  # noqa: E402

CAPTIONS = HERE.parent / "oscar" / "captions" / "midicaps_test_stripped_qwen38_27b.jsonl"
KINDS = ("window", "floor", "ceiling", "all")


def one(tokens, v, other, stop):
    """(gate, [(plays, met, other met) per restricted instrument]) for a sample cut at `stop` seconds."""
    tk = tokens[:R.stop_index(tokens, stop)[0]]
    if not R.score(tk, {"params": {"range": v}, "window_s": None})["gate"]:
        return False, [(False, False, False)] * len(v["parts"])
    parts = R.parse_parts(tk)
    res = []
    for p, q in zip(v["parts"], other["parts"]):
        plays = sum(len(parts.get(prog, ())) for prog in p["programs"]) >= R.MIN_INSTRUMENT_NOTES
        res.append((plays, bool(R.check_range_instrument(parts, p)[0]), bool(R.check_range_instrument(parts, q)[0])))
    return True, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", required=True)
    ap.add_argument("--items", default=str(HERE / "main.jsonl"))
    ap.add_argument("--v0-items", default=str(HERE.parent / "v0" / "main.jsonl"))
    ap.add_argument("--captions", default=str(CAPTIONS))
    ap.add_argument("--stops", type=float, nargs="+", default=[10, 20, 30])
    ap.add_argument("--blind", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag")
    a = ap.parse_args()
    outputs = [o for pat in a.outputs for p in sorted(glob.glob(pat)) for o in R.load_jsonl(p)]
    rng = random.Random(a.seed)
    rows = []                                               # (tokens, range value)
    if a.blind:
        caps = {str(c["caption_id"]): c for c in P3.load_captions(a.captions)}
        cap_of = {it["id"]: str(it["caption_id"]) for it in R.load_jsonl(a.v0_items)}
        for o in outputs:
            groups = caps[cap_of[o["id"]]]["range_groups"]
            if groups:
                rows.append((o["tokens"], P3.sample_ranges(groups, rng)))
    else:
        items = {it["id"]: it for it in R.load_jsonl(a.items)}
        rows = [(o["tokens"], items[o["id"]]["params"]["range"]) for o in outputs
                if o["id"] in items and "parts" in items[o["id"]]["params"].get("range", {})]
    pool = defaultdict(list)
    for _, v in rows:
        for p in v["parts"]:
            pool[p["instrument"]].append(p)
    by_n = defaultdict(lambda: defaultdict(list))           # number of instruments -> stop -> [(all play, all met, all other)]
    by_part = defaultdict(lambda: defaultdict(list))        # (instrument, kind) -> stop -> [(plays, met, other)]
    for tk, v in rows:
        other = {"parts": [rng.choice(pool[p["instrument"]]) for p in v["parts"]]}
        n = len(v["parts"])
        for s in a.stops:
            gate, res = one(tk, v, other, s)
            whole = tuple(gate and all(r[j] for r in res) for j in range(3))
            for key in (str(n), "3 or more" if n >= 3 else None, "any"):
                if key:
                    by_n[key][s].append(whole)
            for p, r in zip(v["parts"], res):
                for key in ((p["instrument"], p["kind"]), (p["instrument"], "all"), ("all", p["kind"]), ("all", "all")):
                    by_part[key][s].append(r)

    def cells(d):
        out = []
        for s in a.stops:
            x = np.array(d[s], dtype=float)
            out.append(f"{100 * x[:, 0].mean():10.1f}% / {100 * x[:, 1].mean():5.1f}% / {100 * x[:, 2].mean():5.1f}%")
        return "   ".join(out)

    lines = [f"{a.tag or a.outputs[0]}: {len(rows)} samples with a v3 range"
             + (" drawn for their caption after generation (--blind: the model never saw it)" if a.blind else ""),
             "", "By number of restricted instruments: all play / all met / other",
             f"{'instruments':16s} {'samples':>8s}   " + "   ".join(f"{s:g} s: play / met / other".rjust(30) for s in a.stops)]
    for key in ("1", "2", "3", "4", "3 or more", "any"):
        if key in by_n:
            lines.append(f"{key:16s} {len(by_n[key][a.stops[0]]):8d}   " + cells(by_n[key]))
    lines += ["", "By restricted instrument and kind (one row entry per instrument of a prompt): plays / its range met / other",
              f"{'instrument':16s} {'kind':8s} {'parts':>8s}   " + "   ".join(f"{s:g} s: play / met / other".rjust(30) for s in a.stops)]
    for key in [(g, k) for g in list(P3.INSTRUMENTS) + ["all"] for k in KINDS]:
        if key in by_part:
            lines.append(f"{key[0]:16s} {key[1]:8s} {len(by_part[key][a.stops[0]]):8d}   " + cells(by_part[key]))
    text = "\n".join(lines)
    print(text)
    if a.tag:
        out = HERE / "results"
        out.mkdir(exist_ok=True)
        (out / f"{a.tag}_range.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
