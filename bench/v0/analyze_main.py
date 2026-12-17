"""Score the v0 main set once and break the results down.

  python bench/v0/analyze_main.py --outputs bench/oscar/outputs/v0_main_p148/merged.jsonl --tag v0_main_p148
  (v0_main_pi, per-instrument limits 1-8: add --items bench/v0/main_poly1to8.jsonl;
   v0_main_full, polyphony across all instruments: add --items bench/v0/main_poly_global.jsonl;
   runs scored with the old 15 s window: add --items bench/v0/main_q38_w15.jsonl)

Writes bench/v0/results/<tag>_scored.jsonl (one row per sample, no check details) and
<tag>_summary.json, and prints the standard report plus:
  - gate failures by cause, and pass rates for samples that hit max_tokens vs not;
  - per constraint type: strict pass rate, partial-score quantiles;
  - pass rate by parameter value (key mode, polyphony max, range width, banned interval, wording);
  - a shuffled-constraint baseline: each output is checked against the same type of
    constraint taken from a different random item. If the model ignored the specific
    value in its prompt, real and shuffled pass rates would be equal.
"""

import argparse
import glob
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import reward as R  # noqa: E402
from prompts import FAMILIES  # noqa: E402


def quant(xs):
    xs = np.asarray(xs, float)
    return f"p10 {np.quantile(xs, .1):.2f}  median {np.median(xs):.2f}  >=0.95 {np.mean(xs >= .95):.2f}  >=0.9 {np.mean(xs >= .9):.2f}"


def rate(rows):
    return f"{np.mean(rows):.3f} (n={len(rows)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", nargs="+", required=True)
    ap.add_argument("--items", default=str(HERE / "main.jsonl"))
    ap.add_argument("--tag", default="v0_main")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    items = {it["id"]: it for it in R.load_jsonl(a.items)}
    paths = [p for pat in a.outputs for p in sorted(glob.glob(pat))]
    outputs = [o for p in paths for o in R.load_jsonl(p)]
    rng = random.Random(a.seed)
    pool = defaultdict(list)                       # constraint values per type, for the shuffled baseline
    for it in items.values():
        for f, v in it["params"].items():
            pool[f].append(v)

    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    scored, rows = [], []
    for o in outputs:
        it = items[o["id"]]
        r = R.score(o["tokens"], it)
        notes, parts, _, _ = R.parsed(o["tokens"], it)
        shuf = {}
        if r["gate"]:
            for f in it["params"]:
                ok, g, _ = R.run_check(f, rng.choice(pool[f]), notes, parts)
                shuf[f] = (bool(ok), float(g))
        trunc = o.get("finish_reason") == "length"
        s = {"id": it["id"], "combo": it["combo"], "k": it["k"], "caption_id": it["caption_id"],
             "params": it["params"], "templates": it["templates"], "trunc": trunc,
             "gate": r["gate"], "n_notes": r["n_notes"], "last_onset_s": r["last_onset_s"],
             "max_onset_events": r["max_onset_events"], "window_s": it.get("window_s", R.WINDOW_S),
             "malformed": r["malformed"], "all": r["all"], "partial": r["partial"],
             "checks": {f: c[:2] for f, c in r["checks"].items()}, "shuffled": shuf}
        scored.append(s)
        rows.append({"id": s["id"], "combo": s["combo"], "k": s["k"], "n": 1, "c": int(s["all"]),
                     "gate": float(s["gate"]), "trunc": float(trunc), "partial": s["partial"],
                     "fam": {f: float(c[0]) for f, c in s["checks"].items()}})
    with open(out_dir / f"{a.tag}_scored.jsonl", "w", encoding="utf-8") as fh:
        for s in scored:
            fh.write(json.dumps(s) + "\n")

    summary, ks = R.summarize(rows)
    (out_dir / f"{a.tag}_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(outputs)} samples from {len(paths)} files, {len(items)} items\n")
    R.print_summary(summary, ks)

    g = [s for s in scored if s["gate"]]
    print("\n== gate ==")
    fail = [s for s in scored if not s["gate"]]
    few = sum(s["n_notes"] < R.MIN_NOTES for s in fail)
    crowd = sum(s["n_notes"] >= R.MIN_NOTES and s["max_onset_events"] > R.MAX_ONSET_EVENTS for s in fail)
    print(f"gated {len(fail)} / {len(scored)}: <{R.MIN_NOTES} pitched notes {few}, "
          f">{R.MAX_ONSET_EVENTS} events at one onset {crowd}, "
          f"last onset < {R.MIN_REACH_S}s (window only) {len(fail) - few - crowd}; "
          f"of the gated, hit max_tokens {sum(s['trunc'] for s in fail)}")
    print(f"hit max_tokens {sum(s['trunc'] for s in scored)}: passed gate {sum(s['trunc'] and s['gate'] for s in scored)}")
    dur = np.array([s["last_onset_s"] for s in scored])
    print(f"last onset (s): p10 {np.quantile(dur, .1):.1f}  median {np.median(dur):.1f}  p90 {np.quantile(dur, .9):.1f}  "
          f"max {dur.max():.1f};  >= 99 s (AMT time tokens end at 99.99 s): {int(np.sum(dur >= 99))}")
    print(f"malformed tokens: {sum(s['malformed'] for s in scored)} in {sum(s['malformed'] > 0 for s in scored)} samples")
    print(f"pitched notes scored (gated-in): median {np.median([s['n_notes'] for s in g]):.0f}")
    mixed = 0 < np.mean([s["trunc"] for s in scored]) < 1

    print("\n== per type, gate-passing samples: real vs shuffled constraint ==")
    for f in FAMILIES:
        xs = [s for s in g if f in s["checks"]]
        real = [s["checks"][f][0] for s in xs]
        sh = [s["shuffled"][f][0] for s in xs]
        print(f"{f:10s} pass real {np.mean(real):.3f}  shuffled {np.mean(sh):.3f}   (n={len(xs)})")
        print(f"{'':10s} partial real    {quant([s['checks'][f][1] for s in xs])}")
        print(f"{'':10s} partial shuffled {quant([s['shuffled'][f][1] for s in xs])}")
        if mixed:
            tr = [s["checks"][f][0] for s in xs if s["trunc"]]
            nt = [s["checks"][f][0] for s in xs if not s["trunc"]]
            print(f"{'':10s} pass if hit max_tokens {rate(tr)}   else {rate(nt)}")

    print("\n== pass rate by value (gate-passing, items with that type) ==")
    by = defaultdict(lambda: defaultdict(list))
    for s in g:
        p = s["params"]
        for f, (ok, part) in s["checks"].items():
            by[f"{f} wording"][s["templates"][f]].append(ok)
        if "key" in p:
            by["key mode"][p["key"]["mode"]].append(s["checks"]["key"][0])
            by["key tonic"][p["key"]["tonic"] + " " + p["key"]["mode"]].append(s["checks"]["key"][1])
        if "polyphony" in p:
            by["polyphony max"][p["polyphony"]["max"]].append(s["checks"]["polyphony"][0])
        if "range" in p:
            lo, hi = R.v1.parse_pitch(p["range"]["low"]), R.v1.parse_pitch(p["range"]["high"])
            by["range width"][(hi - lo) // 5 * 5].append(s["checks"]["range"][0])
            by["range low"][lo // 3 * 3].append(s["checks"]["range"][0])
        if "intervals" in p:
            for d in p["intervals"]["semitones"]:
                by["banned interval"][d].append(s["checks"]["intervals"][0])
    for name, d in by.items():
        if name == "key tonic":
            vals = sorted(d.items(), key=lambda kv: -np.mean(kv[1]))
            print(f"{name} (mean in-scale share): best " + ", ".join(f"{k} {np.mean(v):.2f}" for k, v in vals[:4])
                  + " | worst " + ", ".join(f"{k} {np.mean(v):.2f}" for k, v in vals[-4:]))
            continue
        print(f"{name}: " + ", ".join(f"{k}: {np.mean(v):.2f}" for k, v in sorted(d.items())))


if __name__ == "__main__":
    main()
