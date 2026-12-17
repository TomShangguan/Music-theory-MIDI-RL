"""Pass rate with a time stop: score every sample as if generation had stopped at T seconds.

  python bench/v0/by_time.py --outputs bench/oscar/outputs/RUN/out_*.jsonl --tag RUN [--stops 10 20 30]
      [--items bench/v0/main.jsonl] [--captions bench/oscar/captions/midicaps_test_stripped_qwen38_27b.jsonl]

The rule: generation ends at the first event that starts at or after T seconds, or at 2,046 tokens, whichever
comes first. MIDI-LLM has no stop token and writes its events in time order, so the tokens before that event
are what a time stop would have produced: one 2,046-token run gives every stop time and nothing is generated
again. The cut sample is then scored like a whole one (reward.score: at least 16 pitched notes, no onset with
more than 64 events, the same checks). The 12 s reach rule of an item's window_s is not used: a sample that
ends before T has used all its tokens. The row "full" is the whole sample, the benchmark's rule so far.

Shares are of all samples; a sample that fails the gate fails. "Other" is the chance level: the same output
checked against a value of the same type drawn once per sample from another item (as in by_length.py, same seed).
"Single line" checks every sample against a limit of 1 note at a time per instrument, whatever its prompt asked
(as in limit1_check.py), by caption (solo = at most one pitched instrument) and polyphony sentence.

Writes bench/v0/results/<tag>_by_time.json and .txt.
"""

import argparse
import glob
import json
import random
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import by_length as BL  # noqa: E402
import prompts as P  # noqa: E402
import reward as R  # noqa: E402
from prompts import FAMILIES  # noqa: E402

LIMIT1 = {"max": 1, "scope": "instrument"}
LINE_GROUPS = [("solo caption", "limit 1 asked"), ("solo caption", "limit 4 or 8 asked"),
               ("solo caption", "no polyphony sentence"), ("other caption", "limit 4 or 8 asked"),
               ("other caption", "no polyphony sentence")]


def chance_pools(items):
    """Values to draw a chance value from: {type: [values]} over all items, and for benchmark v3's range
    ({"parts": [...]}, one range per named instrument) {"range|<instrument>": [that instrument's ranges]}."""
    pool = defaultdict(list)
    for it in items:
        for f, v in it["params"].items():
            if f == "range" and "parts" in v:
                for p in v["parts"]:
                    pool[f"range|{p['instrument']}"].append(p)
            else:
                pool[f].append(v)
    return pool


def chance_value(fam, v, pool, rng):
    """Another item's value of the same type. A v3 range keeps its instruments: each one gets a range drawn
    from the ranges other items ask of that instrument."""
    if fam == "range" and "parts" in v:
        return {"parts": [rng.choice(pool[f"range|{p['instrument']}"]) for p in v["parts"]]}
    return rng.choice(pool[fam])


def cut(tokens, stop):
    """(index of the first token of the first event starting at or after `stop` seconds, or len(tokens);
    events after that index that start before `stop`: what a time stop loses to steps back in time)."""
    return R.stop_index(tokens, stop)


def work(job):
    """One sample at every stop (None = whole sample): by_length's result for the cut tokens, plus
    (cut by the stop?, events lost after the cut, single line per instrument?)."""
    tokens, item, shuf, stops = job
    cuts = [(len(tokens), 0) if s is None else cut(tokens, s) for s in stops]
    res = BL.work((tokens, item, shuf, [n for n, _ in cuts]))
    extra = []
    for (n, late), r in zip(cuts, res):
        line = False
        if r[0]:
            notes, parts, _, _ = R.parsed(tokens[:n], {**item, "params": {"polyphony": LIMIT1}})
            line = bool(R.run_check("polyphony", LIMIT1, notes, parts)[0])
        extra.append((n < len(tokens), late, line))
    return res, extra


def line_group(item, solo):
    m = item["params"].get("polyphony", {}).get("max")
    asked = "limit 1 asked" if m == 1 else "limit 4 or 8 asked" if m else "no polyphony sentence"
    return ("solo caption" if solo else "other caption"), asked


def report(d, labels, tag, n_samples, file=sys.stdout):
    p = lambda *a: print(*a, file=file)
    pct = BL.pct
    p(f"{tag}: {n_samples} samples, each cut at the first event starting at or after the stop time (or at its last "
      f"token). Shares are of all samples; a sample that fails the gate fails.")
    p("\nSamples")
    p(f"{'stop':>6s} {'gate':>7s} {'cut':>7s} {'pitched':>8s} {'last_s':>7s} {'lost':>7s}")
    for lab in labels:
        s = d[lab]
        p(f"{lab:>6s} {pct(s['gate'])} {pct(s['cut'])} {s['pitched_median']:8.0f} {s['last_onset_s_median']:7.1f} {s['lost_mean']:7.2f}")
    p("cut: share ended by the stop (the rest ran out of tokens first). pitched: median pitched notes scored. "
      "last_s: median last onset. lost: mean events per sample that start before the stop but come after it in the tokens.")
    p("\nAll constraints of the prompt met, by number of constraints; 'other' = checked against another item's values")
    p(f"{'stop':>6s} {'all':>7s} {'other':>7s}   " + "   ".join(f"{k} con. {'other':>6s}" for k in (1, 2, 3, 4)))
    for lab in labels:
        s = d[lab]
        p(f"{lab:>6s} {pct(s['pass'])} {pct(s['pass_shuffled'])}   "
          + "   ".join(f"{pct(s['by_k'][str(k)])} {pct(s['by_k_shuffled'][str(k)])}" for k in (1, 2, 3, 4)))
    p("\nBy constraint type: requested value / another item's value")
    p(f"{'stop':>6s}   " + "   ".join(f"{f:^15s}" for f in FAMILIES))
    for lab in labels:
        s = d[lab]["type"]
        p(f"{lab:>6s}   " + "   ".join(f"{pct(s[f]['pass'])} / {pct(s[f]['shuffled'])}" for f in FAMILIES))
    p("\nPolyphony by requested limit")
    p(f"{'stop':>6s}   " + "   ".join(f"{'limit ' + str(m):>8s}" for m in (1, 4, 8)) + "   4 on 8")
    for lab in labels:
        s = d[lab]["polyphony_max"]
        p(f"{lab:>6s}   " + "   ".join(f"{pct(s[str(m)]):>8s}" for m in (1, 4, 8)) + f"   {pct(d[lab]['limit4_on_limit8_samples'])}")
    p("4 on 8: samples asked for limit 8, checked against limit 4.")
    p("\nSingle line (at most 1 note at a time per instrument), whatever the prompt asked")
    p(f"{'caption':<14s} {'prompt':<22s} {'samples':>8s}" + "".join(f"{lab:>8s}" for lab in labels))
    for g in LINE_GROUPS:
        key = " / ".join(g)
        if d[labels[0]]["line"].get(key) is not None:
            p(f"{g[0]:<14s} {g[1]:<22s} {d[labels[0]]['line_n'][key]:8d}" + "".join(f"{pct(d[lab]['line'][key]):>8s}" for lab in labels))
    p("\nMean partial score by type (gate failures count 0)")
    p(f"{'stop':>6s} " + " ".join(f"{f:>10s}" for f in FAMILIES))
    for lab in labels:
        vals = [d[lab]["type"][f]["partial"] for f in FAMILIES]
        p(f"{lab:>6s} " + " ".join(f"{'-':>10s}" if v is None else f"{v:10.3f}" for v in vals))
    p("\nAll constraints met, by combination")
    combos = list(d[labels[0]]["by_combo"])
    p(f"{'combination':<34s}" + "".join(f"{lab:>8s}" for lab in labels))
    for c in combos:
        p(f"{c:<34s}" + "".join(f"{pct(d[lab]['by_combo'][c]):>8s}" for lab in labels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", required=True)
    ap.add_argument("--items", default=str(HERE / "main.jsonl"))
    ap.add_argument("--captions", default=str(HERE.parent / "oscar" / "captions" / "midicaps_test_stripped_qwen38_27b.jsonl"))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--stops", type=float, nargs="+", default=[5, 10, 15, 20, 30, 45, 60, 90])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    items = {it["id"]: it for it in R.load_jsonl(a.items)}
    solo = {str(c["caption_id"]): c["n_pitched"] <= 1 for c in P.load_captions(a.captions)}
    paths = [p for pat in a.outputs for p in sorted(glob.glob(pat))]
    outputs = [o for p in paths for o in R.load_jsonl(p) if o["id"] in items][:a.limit]   # v3 reuses v0 runs in part
    rng = random.Random(a.seed)                                # the same draws as by_length.py
    pool = chance_pools(items.values())
    stops = list(a.stops) + [None]
    labels = [f"{s:g}" for s in a.stops] + ["full"]
    jobs = [(o["tokens"], items[o["id"]], {f: chance_value(f, v, pool, rng) for f, v in items[o["id"]]["params"].items()}, stops)
            for o in outputs]
    its = [j[1] for j in jobs]
    with Pool(a.workers) as pl:
        both = pl.map(work, jobs, chunksize=50)

    d = BL.summarize(its, [b[0] for b in both], labels)
    groups = [" / ".join(line_group(it, solo[str(it["caption_id"])])) for it in its]
    for j, lab in enumerate(labels):
        ex = [b[1][j] for b in both]
        d[lab]["cut"] = float(np.mean([e[0] for e in ex]))
        d[lab]["lost_mean"] = float(np.mean([e[1] for e in ex]))
        d[lab]["line"] = {g: float(np.mean([e[2] for e, gg in zip(ex, groups) if gg == g])) for g in sorted(set(groups))}
        d[lab]["line_n"] = {g: groups.count(g) for g in sorted(set(groups))}
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    report(d, labels, a.tag, len(outputs))
    with open(out / f"{a.tag}_by_time.txt", "w", encoding="utf-8") as fh:
        report(d, labels, a.tag, len(outputs), file=fh)
    (out / f"{a.tag}_by_time.json").write_text(json.dumps({"tag": a.tag, "samples": len(outputs), "outputs": paths, "items": a.items,
                                                           "seed": a.seed, "stops": d}, indent=1))


if __name__ == "__main__":
    main()
