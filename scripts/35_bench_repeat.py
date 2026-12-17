#!/usr/bin/env python
"""Repetition check on benchmark outputs, where no opening bar is given (scripts/34 needs one to know the bar).

Does a model write loops? Each output's first 30 s of pitched notes (the benchmark's own parser: drums left out,
one note per onset and pitch) is compared with itself shifted by every period from 1 to 10 s, in 10 ms steps.
The repeat share is the share of notes whose pitch also starts exactly one period earlier (within 20 ms), at
the period where that share is highest. A strict loop scores 1.0. Real music repeats too, so the same measure is
reported for the opening-bar test's 2,010 real clips (`data/seedtest/real_bars.jsonl`, from scripts/34 real).

  python -B scripts/35_bench_repeat.py --bench bench/v0 --items bench/v3/main.jsonl \
      --outputs original=runs/bench_v3/v3_main_original/out_0of1.jsonl sftv0=... --out runs/bench_v3/repeat

Per output, also: pitches, pitch classes, pitch span and pitched notes in 30 s, repeated pitch 4-grams, the share
of drum notes, and whether all constraints are met at 20 s (as by_time counts it: reward.score on the tokens
before the 20 s stop). Writes <out>/repeat.md, repeat.json and rows.jsonl (one row per output).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True        # --bench is the teammate's folder: leave no __pycache__ in it
ROOT = Path(__file__).resolve().parents[1]
HORIZON_S = 30.0
TICKS = int(HORIZON_S * 100)          # AMT onsets are in 10 ms ticks
P_MIN, P_MAX = 100, 1000              # periods tried: 1 to 10 s
TOL = 2                               # onsets within 20 ms count as the same
MIN_NOTES = 16                        # fewer pitched notes in 30 s: no repeat share (the benchmark's gate is 16 too)
MIN_COMPARED = 8                      # a period counts only when this many notes have a full period before them
HIGH, STRICT = 0.8, 0.95
STOP_S = 20.0
FAMILIES = ("key", "range", "polyphony", "intervals")
TIME_END, DUR_OFFSET, NOTE_OFFSET, REST, DRUMS = 10000, 10000, 11000, 27512, 128   # anticipation.vocab


# --------------------------------------------------------------------------- measures

def repeat_share(notes) -> tuple[float | None, float | None]:
    """(share of notes whose pitch also starts one period earlier, at the best period from 1 to 10 s; that period
    in s) over the first 30 s of [(onset s, pitch)], or (None, None) with fewer than MIN_NOTES notes."""
    tp = sorted({(int(round(o * 100)), int(p)) for o, p in notes if o < HORIZON_S})
    if len(tp) < MIN_NOTES:
        return None, None
    t = np.array([x[0] for x in tp])
    p = np.array([x[1] for x in tp])
    occ = np.zeros((TICKS + TOL + 1, 128), bool)
    for d in range(-TOL, TOL + 1):
        ok = t + d >= 0
        occ[t[ok] + d, p[ok]] = True
    periods = np.arange(P_MIN, P_MAX + 1)
    before = t[None, :] - periods[:, None]
    has = before >= 0
    hit = occ[np.where(has, before, 0), p[None, :]] & has
    n = has.sum(1)
    share = np.where(n >= MIN_COMPARED, hit.sum(1) / np.maximum(n, 1), -1.0)
    k = j = int(np.argmax(share))
    while j + 1 < len(share) and share[j + 1] == share[k]:   # the tolerance makes neighbouring periods tie: take
        j += 1                                                # the middle of the first run of best ones
    k = (k + j) // 2
    return (float(share[k]), float(periods[k]) / 100) if share[k] >= 0 else (None, None)


def note_measures(notes) -> dict:
    """Repeat share and pitch measures of the first 30 s of [(onset s, pitch)]."""
    notes = sorted({(round(o, 2), int(p)) for o, p in notes if o < HORIZON_S})
    seq = [p for _, p in notes]
    grams = [tuple(seq[i: i + 4]) for i in range(len(seq) - 3)]
    share, period = repeat_share(notes)
    return {"repeat": share, "period": period, "pitches": len(set(seq)), "pc": len({p % 12 for p in seq}),
            "notes": len(seq), "span": max(seq) - min(seq) if seq else 0,
            "ngram4": 1 - len(set(grams)) / len(grams) if grams else 0.0}


def drum_share(tokens: list[int]) -> float:
    """Share of the notes starting in the first 30 s that are drums (walks by token class like the benchmark)."""
    drums = total = i = 0
    while i + 3 <= len(tokens):
        t, d, n = tokens[i: i + 3]
        if not (0 <= t < TIME_END and DUR_OFFSET <= d < NOTE_OFFSET and NOTE_OFFSET <= n <= REST):
            i += 1
            continue
        i += 3
        if n != REST and t < TICKS:
            total += 1
            drums += (n - NOTE_OFFSET) // 128 == DRUMS
    return drums / total if total else 0.0


# --------------------------------------------------------------------------- outputs (one process per worker)

R = ITEMS = None


def _init(bench: str, items: str) -> None:
    global R, ITEMS
    if bench not in sys.path:
        sys.path.insert(0, bench)
    import reward  # noqa: E402

    R = reward
    ITEMS = {j["id"]: j for j in map(json.loads, open(items, encoding="utf-8"))}


def one(task) -> dict:
    model, line = task
    o = json.loads(line)
    tokens, it = o["tokens"], ITEMS[o["id"]]
    notes, _, _ = R.parse_tokens(tokens)
    m = note_measures([(x.start, x.pitch) for x in notes])
    n, _ = R.stop_index(tokens, STOP_S)
    r = R.score(tokens[:n], it)
    m.update(model=model, id=o["id"], drums=drum_share(tokens), gate20=bool(r["gate"]), pass20=bool(r["all"]))
    return m


def lines(path: str, model: str, limit: int):
    with open(path, encoding="utf-8") as f:
        k = 0
        for line in f:
            if line.strip():
                yield model, line
                k += 1
                if limit and k >= limit:
                    return


# --------------------------------------------------------------------------- real clips

def _load_script(stem: str):
    spec = importlib.util.spec_from_file_location(f"_script_{stem}", ROOT / "scripts" / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def real_rows(real: str, seed_items: str) -> list[dict]:
    """The real clips of the opening-bar test: the same measures, and whether they loop their opening bar there
    (half the bars or more repeat bar 1, scripts/34)."""
    rp = _load_script("34_seed_test_repeat")
    bar_s = {j["id"]: j["bar_end_s"] for j in map(json.loads, open(seed_items, encoding="utf-8"))}
    rows = []
    for r in map(json.loads, open(real, encoding="utf-8")):
        if not r["bars"]:
            continue
        bs = bar_s[r["id"]]
        m = note_measures([(k * bs + s * bs / rp.STEPS, p) for k, b in enumerate(r["bars"]) for s, p, _ in b])
        m.update(model="real clip", id=r["id"], drums=None,
                 bar_loop=rp.measures([{(s, p) for s, p, _ in b} for b in r["bars"]])["rep1"] >= rp.LOOP_SHARE)
        rows.append(m)
    return rows


# --------------------------------------------------------------------------- report

def high(r: dict, th: float = HIGH) -> bool:
    return r["repeat"] is not None and r["repeat"] >= th


def mean(xs) -> float | None:
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def summarize(rows: list[dict]) -> dict:
    shares = [r["repeat"] for r in rows if r["repeat"] is not None]
    s = {"n": len(rows), "few_notes": sum(r["repeat"] is None for r in rows),
         "repeat_median": float(np.median(shares)) if shares else None,
         "high": mean(high(r) for r in rows), "strict": mean(high(r, STRICT) for r in rows),
         "period_high": float(np.median([r["period"] for r in rows if high(r)])) if any(map(high, rows)) else None,
         "ngram4": mean(r["ngram4"] for r in rows)}
    s.update({k: float(np.median([r[k] for r in rows])) for k in ("pitches", "pc", "span", "notes")})
    if rows and rows[0].get("pass20") is not None:
        s.update(drums=mean(r["drums"] for r in rows), pass20=mean(r["pass20"] for r in rows),
                 gate20=mean(r["gate20"] for r in rows),
                 pass20_high=mean(r["pass20"] for r in rows if high(r)),
                 pass20_rest=mean(r["pass20"] for r in rows if not high(r)), n_high=sum(map(high, rows)))
        s["by_family"] = {f: mean(high(r) for r in rows if f in r["families"]) for f in FAMILIES}
    return s


def paired(a: list[dict], b: list[dict], key, draws: int = 1000) -> tuple[float, float, float]:
    """Mean of key(b) - key(a) over the items both have, with a 95% bootstrap interval over items."""
    by = {r["id"]: r for r in a}
    d = np.array([float(key(r)) - float(key(by[r["id"]])) for r in b if r["id"] in by])
    rng = np.random.default_rng(0)
    boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(draws)]
    return float(d.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def num(x) -> str:
    return "-" if x is None else f"{x:.2f}"


def pp(t) -> str:
    return f"{100 * t[0]:+.1f} [{100 * t[1]:+.1f}, {100 * t[2]:+.1f}]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench", required=True, help="the benchmark folder with reward.py (bench/v0)")
    ap.add_argument("--items", required=True, help="the items the outputs answer (bench/v3/main.jsonl)")
    ap.add_argument("--outputs", nargs="+", required=True, help="NAME=out.jsonl, in the order to report")
    ap.add_argument("--real", default=str(ROOT / "data" / "seedtest" / "real_bars.jsonl"))
    ap.add_argument("--seed-items", default=str(ROOT / "data" / "seedtest" / "items.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N lines of every output (a dry run)")
    a = ap.parse_args()
    t0 = time.time()
    bench = str(Path(a.bench).expanduser().resolve())
    models = dict(s.split("=", 1) for s in a.outputs)
    fams = {j["id"]: j["families"] for j in map(json.loads, open(a.items, encoding="utf-8"))}

    rows = {"real clip": real_rows(a.real, a.seed_items)}
    with Pool(a.workers, initializer=_init, initargs=(bench, a.items)) as pool:
        for m, path in models.items():
            rows[m] = list(pool.imap(one, lines(path, m, a.limit), chunksize=32))
            for r in rows[m]:
                r["families"] = fams[r["id"]]
            print(f"  {m}: {len(rows[m])} outputs ({(time.time() - t0) / 60:.1f} min)", flush=True)
    summ = {name: summarize(rs) for name, rs in rows.items()}
    names = list(models)
    pairs = [(x, y) for i, x in enumerate(names) for y in names[i + 1:]]
    diffs = {f"{y} - {x}": {"high": paired(rows[x], rows[y], high),
                            "strict": paired(rows[x], rows[y], lambda r: high(r, STRICT)),
                            "pass20": paired(rows[x], rows[y], lambda r: r["pass20"])} for x, y in pairs}
    real = rows["real clip"]
    bar_loops = [r for r in real if r["bar_loop"]]
    others = [r for r in real if not r["bar_loop"]]

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    L = [f"# Repetition in benchmark outputs ({time.strftime('%Y-%m-%d')})", "",
         f"Items: `{a.items}`; outputs: " + ", ".join(f"{m} `{p}`" for m, p in models.items()) +
         (f" (first {a.limit} lines each)" if a.limit else "") + ".", "",
         f"Repeat share: the first {HORIZON_S:g} s of pitched notes compared with themselves shifted by every period "
         f"from {P_MIN / 100:g} to {P_MAX / 100:g} s; the share of notes whose pitch also starts one period earlier "
         f"(within {TOL * 10} ms), at the best period. 1.0 is a strict loop. Samples with fewer than {MIN_NOTES} "
         f"pitched notes in {HORIZON_S:g} s get none (counted as not repetitive). Real clip = the opening-bar test's "
         f"real clips from their opening bar on. Of the {len(bar_loops)} real clips that loop their opening bar there, "
         f"{pct(mean(high(r) for r in bar_loops))}% have a repeat share of {HIGH:g} or more ({pct(mean(high(r, STRICT) for r in bar_loops))}% "
         f"{STRICT:g} or more); of the other {len(others)}, {pct(mean(high(r) for r in others))}% "
         f"({pct(mean(high(r, STRICT) for r in others))}%).", "",
         f"| | repeat share (median) | >= {HIGH:g} | >= {STRICT:g} | period of those >= {HIGH:g} (median s) | pitches | "
         f"pitch classes | span (semitones) | notes | repeated pitch 4-grams | drum notes | all met at 20 s | "
         f"of those >= {HIGH:g} | of the rest |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in summ.items():
        L.append(f"| {name} | {num(s['repeat_median'])} | {pct(s['high'])} | {pct(s['strict'])} | "
                 f"{num(s['period_high'])} | {s['pitches']:.0f} | {s['pc']:.0f} | {s['span']:.0f} | {s['notes']:.0f} | "
                 f"{pct(s['ngram4'])} | {pct(s.get('drums'))} | {pct(s.get('pass20'))} | {pct(s.get('pass20_high'))} | "
                 f"{pct(s.get('pass20_rest'))} |")
    L += ["", "Shares in %, means over samples; pitches, pitch classes, span and notes are medians. Samples with too "
              "few notes: " + ", ".join(f"{n} {s['few_notes']}" for n, s in summ.items()) + ".", "",
          "## Paired differences (percentage points, 95% bootstrap interval over items)", "",
          f"| | repeat share >= {HIGH:g} | >= {STRICT:g} | all met at 20 s |", "|---|---|---|---|"]
    for k, d in diffs.items():
        L.append(f"| {k} | {pp(d['high'])} | {pp(d['strict'])} | {pp(d['pass20'])} |")
    L += ["", f"## Repeat share >= {HIGH:g} by constraint type in the prompt (% of the items with that type)", "",
          "| | " + " | ".join(FAMILIES) + " |", "|---" * (len(FAMILIES) + 1) + "|"]
    for m in names:
        L.append(f"| {m} | " + " | ".join(pct(summ[m]["by_family"][f]) for f in FAMILIES) + " |")
    (out / "repeat.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "repeat.json").write_text(json.dumps({"summary": summ, "paired": diffs, "outputs": models, "items": a.items,
                                                 "limit": a.limit, "horizon_s": HORIZON_S, "periods_s": [P_MIN / 100, P_MAX / 100],
                                                 "tol_s": TOL / 100, "high": HIGH, "strict": STRICT}, indent=1))
    with open(out / "rows.jsonl", "w", encoding="utf-8") as f:
        for name, rs in rows.items():
            for r in rs:
                f.write(json.dumps({k: v for k, v in r.items() if k != "families"}) + "\n")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}/repeat.md", flush=True)
    for name, s in summ.items():
        print(f"  {name:10s} share {num(s['repeat_median'])}  >={HIGH:g} {pct(s['high']):>5s}  >={STRICT:g} "
              f"{pct(s['strict']):>5s}  pitches {s['pitches']:.0f}  pc {s['pc']:.0f}  met@20 {pct(s.get('pass20')):>5s} "
              f"(high {pct(s.get('pass20_high'))}, rest {pct(s.get('pass20_rest'))})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
