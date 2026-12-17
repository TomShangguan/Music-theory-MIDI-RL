"""Seed test scoring (2026-12-04): for every model x prompt kind (A: prompt only, B: + bar 1 as text, C: + bar 1
as MIDI tokens; scripts/32_seed_test_items.py), pass rates by stop time next to chance, paired differences, and
how faithfully the model plays the bar it was given as text.

  python scripts/33_seed_test_score.py --items data/seedtest/items.jsonl --captions data/seedtest/captions.jsonl \\
      --bench ~/midi_rl_oscar/rl_code/bench/v0 --outputs base=OUT/base/out_0of1.jsonl sftv0=OUT/sftv0/out_0of1.jsonl \\
      --out runs/seedtest [--workers 8]

Scoring is the teammate's benchmark scorer, imported from --bench (bench/v0/by_time.py: each sample cut at the
first event starting at or after T s, the gate of at least 16 pitched notes, the v3 checks; "other" = the same
sample checked against another item's values). The draws for "other" use one seed and the item order, so every run
gets the same draws and runs can be compared item by item. Two views of each sample:
  whole  what a listener gets: for C the given bar 1 plus what follows, cut to 2,046 tokens like A and B
  after  only events starting at or after the end of bar 1 (absolute times kept), for A and B too: what the model
         wrote after the opening, compared over the same span for the three kinds
Bar 1 (A and B): the notes the model plays in [0, bar end), on the 1/16 grid at the bar's tempo
(relabel.sfteval.ids_to_notes), matched to the given notes (relabel.sfteval.match: F1 by onset, pitch and
instrument; f1_dur also needs the length; exact = all notes right). A had no notes to follow: its numbers are the
level a model reaches without them.
Paired differences: mean over items, 95% interval from 1,000 bootstrap resamples of the items.

Writes OUT/summary.md, OUT/summary.json, OUT/bar1.json and OUT/by_time/<model>_<kind>_<view>.{txt,json}
(by_time.py's report for each run). Nothing is written next to the scorer.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

KINDS = ("A", "B", "C")
VIEWS = ("whole", "after")
STOPS = [5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 60.0, 90.0]
LABELS = [f"{s:g}" for s in STOPS] + ["full"]
MAIN = ("10", "20", "30")
FAMS = ("key", "range", "polyphony", "intervals")
MAX_TOKENS = 2046
N_BOOT = 1000
KIND_NAME = {"A": "prompt only", "B": "+ bar 1 as text", "C": "+ bar 1 as MIDI tokens"}

BT = None  # the teammate's by_time module, set by _init (in workers too)


def _init(bench: str) -> None:
    global BT
    if bench not in sys.path:
        sys.path.insert(0, bench)
    import by_time  # noqa: E402

    BT = by_time


def _work(job):
    return BT.work(job)


def trim(tokens: list[int]) -> list[int]:
    t = tokens[:MAX_TOKENS]
    return t[: len(t) - len(t) % 3]


def after_bar(tokens: list[int], bar_end_s: float, time_offset: int = 0, dur_offset: int = 10000) -> list[int]:
    """Triples whose onset is at or after bar_end_s; a triple that does not start with a time token is kept."""
    lim = int(round(bar_end_s * 100))  # 10 ms ticks
    out = []
    for i in range(0, len(tokens) - len(tokens) % 3, 3):
        t = tokens[i]
        if time_offset <= t < dur_offset and t - time_offset < lim:
            continue
        out += tokens[i: i + 3]
    return out


def load_outputs(path: str, items: dict) -> dict[tuple[str, str], list[int]]:
    """{(item id, kind): tokens}; every item must have all three kinds."""
    got = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            base, kind = o["id"].rsplit("#", 1)
            if base in items and kind in KINDS:
                got[(base, kind)] = o["tokens"]
    missing = [(i, k) for i in items for k in KINDS if (i, k) not in got]
    if missing:
        raise SystemExit(f"{path}: {len(missing)} of {3 * len(items)} samples missing, e.g. {missing[:3]}")
    return got


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run_one(pool, BL, P, items: list[dict], toks: list[list[int]], captions: str, tag: str, out_dir: Path):
    """by_time.py on one run: its report files, and per-sample results at every stop."""
    rng = random.Random(0)  # by_time.py's seed; same item order in every run -> the same draws
    cpool = BT.chance_pools(items)
    stops = list(STOPS) + [None]
    jobs = [(t, it, {f: BT.chance_value(f, v, cpool, rng) for f, v in it["params"].items()}, stops)
            for t, it in zip(toks, items)]
    both = pool.map(_work, jobs, chunksize=25)
    d = BL.summarize(items, [b[0] for b in both], LABELS)
    solo = {str(c["caption_id"]): c["n_pitched"] <= 1 for c in P.load_captions(captions)}
    groups = [" / ".join(BT.line_group(it, solo[str(it["caption_id"])])) for it in items]
    for j, lab in enumerate(LABELS):
        ex = [b[1][j] for b in both]
        d[lab]["cut"] = float(np.mean([e[0] for e in ex]))
        d[lab]["lost_mean"] = float(np.mean([e[1] for e in ex]))
        d[lab]["line"] = {g: float(np.mean([e[2] for e, gg in zip(ex, groups) if gg == g])) for g in sorted(set(groups))}
        d[lab]["line_n"] = {g: groups.count(g) for g in sorted(set(groups))}
    with open(out_dir / f"{tag}.txt", "w", encoding="utf-8") as fh:
        BT.report(d, LABELS, tag, len(items), file=fh)
    (out_dir / f"{tag}.json").write_text(json.dumps({"tag": tag, "samples": len(items), "stops": d}, indent=1))
    # per sample: {label: (gate, all, all other, {fam: (pass, other)}, pitched notes)}
    per = []
    for b in both:
        row = {}
        for lab, r in zip(LABELS, b[0]):
            row[lab] = (bool(r[0]), bool(r[3]), bool(r[4]), {f: (bool(v[0]), bool(v[2])) for f, v in r[5].items()}, r[1])
        per.append(row)
    return d, per


def boot_diff(a: np.ndarray, b: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """Mean of a - b (paired, items) and its 95% bootstrap interval, in percentage points."""
    diff = a.astype(float) - b.astype(float)
    if not len(diff):
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    m = diff[idx].mean(axis=1)
    return 100 * diff.mean(), 100 * float(np.quantile(m, 0.025)), 100 * float(np.quantile(m, 0.975))


def bar1_scores(items: list[dict], outs: dict, kind: str) -> list[dict]:
    from relabel import sfteval
    from relabel.sftfmt import LLAMA_VOCAB_SIZE

    rows = []
    for it in items:
        gold = sfteval.ids_to_notes([x + LLAMA_VOCAB_SIZE for x in it["seed_tokens"]], it["bpm"], 1, require_eos=False)
        pred = sfteval.ids_to_notes([x + LLAMA_VOCAB_SIZE for x in trim(outs[(it["id"], kind)])], it["bpm"], 1,
                                    require_eos=False, keep_outside=False)
        m = sfteval.match(pred, gold, it["bar_format"])
        rows.append({"id": it["id"], "format": it["bar_format"], "f1": m["f1"], "f1_dur": m["f1_dur"],
                     "exact": bool(m["exact"]), "n_pred": m["n_pred"], "n_gold": m["n_gold"]})
    return rows


def pct(x) -> str:
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.1f}"


def ci(t) -> str:
    m, lo, hi = t
    return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", default=str(ROOT / "data" / "seedtest" / "items.jsonl"))
    ap.add_argument("--captions", default=str(ROOT / "data" / "seedtest" / "captions.jsonl"))
    ap.add_argument("--bench", required=True, help="the teammate's bench/v0 folder (by_time.py and what it imports)")
    ap.add_argument("--outputs", nargs="+", required=True, help="name=path of a gen_vllm.py output, per model")
    ap.add_argument("--out", default=str(ROOT / "runs" / "seedtest"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="first N items only (a quick check)")
    a = ap.parse_args()
    t0 = time.time()
    out = Path(a.out)
    (out / "by_time").mkdir(parents=True, exist_ok=True)

    _init(str(Path(a.bench).expanduser().resolve()))
    import by_length as BL  # noqa: E402  (from --bench, on sys.path now)
    import prompts as P  # noqa: E402

    items = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()][: a.limit]
    by_id = {it["id"]: it for it in items}
    models = dict(s.split("=", 1) for s in a.outputs)
    outs = {m: load_outputs(p, by_id) for m, p in models.items()}
    print(f"{len(items)} items x {len(KINDS)} kinds x {len(models)} models; scorer {a.bench}", flush=True)

    res, per = {}, {}
    with Pool(a.workers, initializer=_init, initargs=(str(Path(a.bench).expanduser().resolve()),)) as pool:
        for m in models:
            for k in KINDS:
                for v in VIEWS:
                    toks = [trim(outs[m][(it["id"], k)]) for it in items]
                    if v == "after":
                        toks = [after_bar(t, it["bar_end_s"]) for t, it in zip(toks, items)]
                    tag = f"{m}_{k}_{v}"
                    res[tag], per[tag] = run_one(pool, BL, P, items, toks, a.captions, tag, out / "by_time")
                    print(f"  {tag}: all met at 10/20/30 s {pct(res[tag]['10']['pass'])} / {pct(res[tag]['20']['pass'])}"
                          f" / {pct(res[tag]['30']['pass'])} ({(time.time() - t0) / 60:.1f} min)", flush=True)

    # paired differences on "all met" and per constraint type
    def arr(tag, lab, fam=None, other=False):
        rows = per[tag]
        if fam is None:
            return np.array([r[lab][2 if other else 1] for r in rows]), np.ones(len(rows), bool)
        has = np.array([fam in it["params"] for it in items])
        return np.array([r[lab][3][fam][1 if other else 0] if fam in r[lab][3] else False for r in rows]), has

    comps = []
    for v in VIEWS:
        for m in models:
            for x, y in (("C", "A"), ("B", "A"), ("B", "C")):
                comps.append((v, f"{m}: {x} - {y}", f"{m}_{x}_{v}", f"{m}_{y}_{v}"))
        ms = list(models)
        for i in range(len(ms)):
            for j in range(i + 1, len(ms)):
                for k in KINDS:
                    comps.append((v, f"{ms[j]} - {ms[i]}, {k}", f"{ms[j]}_{k}_{v}", f"{ms[i]}_{k}_{v}"))
    diffs = []
    for v, name, ta, tb in comps:
        row = {"view": v, "comparison": name, "all": {}, "fam20": {}}
        for lab in MAIN:
            xa, _ = arr(ta, lab)
            xb, _ = arr(tb, lab)
            row["all"][lab] = boot_diff(xa, xb)
        for f in FAMS:
            xa, has = arr(ta, "20", f)
            xb, _ = arr(tb, "20", f)
            row["fam20"][f] = boot_diff(xa[has], xb[has]) if has.any() else (float("nan"),) * 3
        diffs.append(row)

    bar1 = {}
    for m in models:
        for k in ("A", "B"):
            rows = bar1_scores(items, outs[m], k)
            agg = {"n": len(rows)}
            for fmt in ("all", "MT", "L1"):
                rs = [r for r in rows if fmt == "all" or r["format"] == fmt]
                agg[fmt] = {"n": len(rs), "f1": float(np.mean([r["f1"] for r in rs])) if rs else None,
                            "f1_dur": float(np.mean([r["f1_dur"] for r in rs])) if rs else None,
                            "exact": float(np.mean([r["exact"] for r in rs])) if rs else None}
            bar1[f"{m}_{k}"] = {"summary": agg, "rows": rows}
    (out / "bar1.json").write_text(json.dumps(bar1, indent=1))

    # summary
    fmt = Counter(it["bar_format"] for it in items)
    L = [f"# Seed test: does a real opening help? ({time.strftime('%Y-%m-%d')})", "",
         f"{len(items)} items ({fmt['MT']} with bar 1 as a multi-part text, {fmt['L1']} as a one-part text), "
         f"{len(KINDS)} prompt kinds, models: {', '.join(models)}. Kinds: "
         + "; ".join(f"{k} = {KIND_NAME[k]}" for k in KINDS) + ".",
         "Pass rates in %, 'other' = the same samples against another item's values (chance). "
         "whole = the whole sample (C includes the given bar); after = only what starts after bar 1.", ""]
    for v in VIEWS:
        L += [f"## {v}: all constraints met at 10 / 20 / 30 s, and each type at 20 s", "",
              "| model | kind | gate 10 s | all met 10 / 20 / 30 s (other) | " + " | ".join(f"{f} 20 s (other)" for f in FAMS)
              + " | pitched notes 10 s |", "|---|---|---|---|" + "---|" * len(FAMS) + "---|"]
        for m in models:
            for k in KINDS:
                d = res[f"{m}_{k}_{v}"]
                allm = " / ".join(pct(d[l]["pass"]) for l in MAIN) + " (" + " / ".join(pct(d[l]["pass_shuffled"]) for l in MAIN) + ")"
                fams = " | ".join(f"{pct(d['20']['type'][f]['pass'])} ({pct(d['20']['type'][f]['shuffled'])})" for f in FAMS)
                L.append(f"| {m} | {k} | {pct(d['10']['gate'])} | {allm} | {fams} | {d['10']['pitched_median']:.0f} |")
        L.append("")
    L += ["## Paired differences (percentage points, 95% bootstrap interval over items)", "",
          "| view | comparison | all met 10 s | 20 s | 30 s | " + " | ".join(f"{f} 20 s" for f in FAMS) + " |",
          "|---|---|---|---|---|" + "---|" * len(FAMS)]
    for r in diffs:
        L.append(f"| {r['view']} | {r['comparison']} | " + " | ".join(ci(r["all"][l]) for l in MAIN) + " | "
                 + " | ".join(ci(r["fam20"][f]) for f in FAMS) + " |")
    L += ["", "## Bar 1 played as given (A had no notes to follow)", "",
          "| model | kind | F1 | F1 with length | exact | MT F1 / exact | L1 F1 / exact |", "|---|---|---|---|---|---|---|"]
    for key, b in bar1.items():
        s = b["summary"]
        m, k = key.rsplit("_", 1)
        L.append(f"| {m} | {k} | {pct(s['all']['f1'])} | {pct(s['all']['f1_dur'])} | {pct(s['all']['exact'])} | "
                 f"{pct(s['MT']['f1'])} / {pct(s['MT']['exact'])} | {pct(s['L1']['f1'])} / {pct(s['L1']['exact'])} |")
    L += ["", "Per-run reports (every stop, by combination, polyphony by limit): `by_time/<model>_<kind>_<view>.txt`."]
    (out / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    summary = {"items": a.items, "items_sha256": sha256(a.items), "outputs": models,
               "outputs_sha256": {m: sha256(p) for m, p in models.items()}, "bench": a.bench, "n_items": len(items),
               "runs": {t: {lab: {"gate": d[lab]["gate"], "pass": d[lab]["pass"], "other": d[lab]["pass_shuffled"],
                                  "type": {f: d[lab]["type"][f] for f in FAMS}, "pitched_median": d[lab]["pitched_median"]}
                            for lab in LABELS} for t, d in res.items()},
               "diffs": diffs, "bar1": {k: v["summary"] for k, v in bar1.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}/summary.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
