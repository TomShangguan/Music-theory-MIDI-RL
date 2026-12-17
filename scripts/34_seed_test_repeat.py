"""Seed test, repetition check (2026-12-05): does a model loop the opening bar instead of writing on?
(Items: scripts/32_seed_test_items.py; pass rates: scripts/33_seed_test_score.py.)

  python scripts/34_seed_test_repeat.py real                       # Mac: the real clips' bars (reads the MIDI files)
  python scripts/34_seed_test_repeat.py score --bench DIR --outputs base=OUT/base/out_0of1.jsonl \\
      sftv0=OUT/sftv0/out_0of1.jsonl [--examples 6] [--workers 8]   # OSCAR: train/jobs/seed_test_repeat.sbatch

real   data/seedtest/real_bars.jsonl: per item, the real clip's bars from the opening bar on, as many as fit in 30 s
       at the opening bar's tempo (fewer if the 4/4 stretch or the file ends), each quantized like the opening bar
       (non-drum parts, 1/16 steps; the MT window rules of scripts/12_make_windows_mt.py), as [step, pitch, program].
score  runs/seedtest/repeat.md and repeat.json; with --examples N also examples/<item>/<model>_<kind>.mid and
       prompts.txt for N items drawn at random (seed 0), to listen to. Per sample, the first 30 s, on a grid of
       bars as long as the opening bar (bar_end_s) with onsets rounded to 1/16 (pitched notes only, drums left out):
         rep1        share of bars 2.. that repeat bar 1 (F1 >= 0.8 on (step, pitch) against the sample's own bar 1)
         rep1_exact  share of bars 2.. identical to bar 1 on (step, pitch)
         self_rep    share of non-empty bars 2.. identical to an earlier bar
         empty       share of bars 2.. without a pitched note
         pc, pitches, notes   distinct pitch classes, distinct pitches, pitched notes
         ngram4      share of repeated pitch 4-grams (notes ordered by onset, then pitch)
         pass20      all constraints met at 20 s (the benchmark's check: reward.stop_index + reward.score)
       and the same for the real clips (bars in ticks, so a tempo change does not move them; no pass20).
       A sample "loops" when rep1 >= 0.5. Kind A had no bar given: its grid is the item's, not the model's own
       tempo, so its repeats are a lower bound.
"""

from __future__ import annotations

import argparse
import importlib.util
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

SEED_DIR = ROOT / "data" / "seedtest"
HORIZON_S = 30.0
STEPS = 16                     # 1/16 steps per 4/4 bar
LOOP_F1 = 0.8
LOOP_SHARE = 0.5
KINDS = ("A", "B", "C")
TIME_END, DUR_OFFSET, NOTE_OFFSET, REST = 10000, 10000, 11000, 27512   # anticipation.vocab (TIME_OFFSET = 0)
DRUMS = 128
METRICS = ("rep1", "rep1_exact", "self_rep", "empty", "pc", "pitches", "notes", "ngram4")


# --------------------------------------------------------------------------- shared measures

def n_bars_in(bar_s: float) -> int:
    return max(int(HORIZON_S / bar_s + 1e-9), 1)


def pitched_notes(tokens: list[int]) -> list[tuple[float, int]]:
    """(onset s, pitch) of the well-formed pitched-note triples; drums and REST left out."""
    out = []
    for i in range(0, len(tokens) - 2, 3):
        t, d, n = tokens[i: i + 3]
        if 0 <= t < TIME_END and DUR_OFFSET <= d < NOTE_OFFSET and NOTE_OFFSET <= n < REST:
            prog, pitch = divmod(n - NOTE_OFFSET, 128)
            if prog != DRUMS:
                out.append((t / 100.0, pitch))
    return out


def bars_of(notes: list[tuple[float, int]], bar_s: float, n_bars: int) -> list[set]:
    """{(step, pitch)} per bar on a grid of bars bar_s long from time 0; onsets rounded to 1/16."""
    bars = [set() for _ in range(n_bars)]
    step_s = bar_s / STEPS
    for o, p in notes:
        k = int(o // bar_s)
        s = int(round((o - k * bar_s) / step_s))
        if s >= STEPS:
            k, s = k + 1, 0
        if k < n_bars:
            bars[k].add((s, p))
    return bars


def f1(a: set, b: set) -> float:
    return 2 * len(a & b) / (len(a) + len(b)) if a and b else 0.0


def measures(bars: list[set]) -> dict:
    """The repetition measures of one sample from its bars (sets of (step, pitch)), bar 1 first."""
    later = bars[1:]
    rep = [f1(b, bars[0]) for b in later]
    nonempty = [k for k in range(1, len(bars)) if bars[k]]
    seq = [p for k, b in enumerate(bars) for _, p in sorted(b)]
    grams = [tuple(seq[i: i + 4]) for i in range(len(seq) - 3)]
    return {
        "rep1": float(np.mean([r >= LOOP_F1 for r in rep])) if rep else 0.0,
        "rep1_exact": float(np.mean([bool(b) and b == bars[0] for b in later])) if later else 0.0,
        "self_rep": float(np.mean([any(bars[k] == bars[j] for j in range(k)) for k in nonempty])) if nonempty else 0.0,
        "empty": float(np.mean([not b for b in later])) if later else 0.0,
        "pc": len({p % 12 for p in seq}), "pitches": len(set(seq)), "notes": len(seq),
        "ngram4": 1 - len(set(grams)) / len(grams) if grams else 0.0,
    }


# --------------------------------------------------------------------------- real clips (Mac)

def _load_script(stem: str):
    spec = importlib.util.spec_from_file_location(f"_script_{stem}", ROOT / "scripts" / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_W = None


def _windows():
    """scripts/12_make_windows_mt.py, loaded once per process."""
    global _W
    if _W is None:
        _W = _load_script("12_make_windows_mt")
    return _W


def real_bars(task):
    """The real clip's bars from the opening bar on: (item id, [[step, pitch, program], ...] per bar, why it stopped)."""
    it, raw_dir = task
    W = _windows()
    score, tpq, parts, end_tick, _ = W.load_source(Path(raw_dir) / it["location"])
    stretch_of = {b: se for b, _, se in W.meter_bar_starts(score, end_tick)}  # 4/4 bar start -> its stretch's end
    bar_ticks, step_ticks = 4 * tpq, W.OUT_TPQ // 4
    b0 = (it["start_bar"] - 1) * bar_ticks
    out, why = [], "30 s"
    for k in range(n_bars_in(it["bar_end_s"])):
        b, e = b0 + k * bar_ticks, b0 + (k + 1) * bar_ticks
        if b not in stretch_of or e > stretch_of[b] or b >= end_tick:
            why = "4/4 bars or file ended"
            break
        raw, _ = W.raw_window_parts(parts, b, e, tpq // 4)
        try:
            q = W.quantize_parts(raw, tpq, 1, W.OUT_TPQ)
        except ValueError:
            why = "quantize error"
            break
        out.append(sorted([s // step_ticks, int(p), int(prog)] for prog, ns in q.items() for p, s, _ in ns))
    return it["id"], out, why


def cmd_real(a) -> int:
    items = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    with Pool(a.workers) as pool:
        res = pool.map(real_bars, [(it, str(ROOT / "data" / "raw" / "midicaps")) for it in items], chunksize=8)
    by_id = {it["id"]: it for it in items}
    bad, whys = 0, Counter()
    with open(a.real, "w", encoding="utf-8") as f:
        for iid, bars, why in res:
            whys[why] += 1
            seed = sorted((s, p) for s, p in bars_of(pitched_from_seed(by_id[iid]), by_id[iid]["bar_end_s"], 1)[0])
            if not bars or sorted({(s, p) for s, p, _ in bars[0]}) != seed:
                bad += 1
            f.write(json.dumps({"id": iid, "bars": bars, "stopped": why}) + "\n")
    print(f"{len(items)} real clips -> {a.real}; bar 1 differs from the given bar in {bad}; stopped: {dict(whys)}")
    return 0


def pitched_from_seed(it: dict) -> list[tuple[float, int]]:
    return pitched_notes(it["seed_tokens"])


# --------------------------------------------------------------------------- model outputs (OSCAR)

R = None


def _init(bench: str) -> None:
    global R
    if bench not in sys.path:
        sys.path.insert(0, bench)
    import reward  # noqa: E402

    R = reward


def sample_measures(task):
    tokens, it = task
    tokens = tokens[:2046]
    tokens = tokens[: len(tokens) - len(tokens) % 3]
    m = measures(bars_of(pitched_notes(tokens), it["bar_end_s"], n_bars_in(it["bar_end_s"])))
    n, _ = R.stop_index(tokens, 20.0)
    m["pass20"] = bool(R.score(tokens[:n], it)["all"])
    return m


def summarize(rows: list[dict], with_pass: bool) -> dict:
    s = {k: float(np.mean([r[k] for r in rows])) for k in ("rep1", "rep1_exact", "self_rep", "empty", "ngram4")}
    s.update({k: float(np.median([r[k] for r in rows])) for k in ("pc", "pitches", "notes")})
    loop = [r["rep1"] >= LOOP_SHARE for r in rows]
    s["loops"] = float(np.mean(loop))
    s["n"] = len(rows)
    if with_pass:
        s["pass20"] = float(np.mean([r["pass20"] for r in rows]))
        lp = [r["pass20"] for r, x in zip(rows, loop) if x]
        nl = [r["pass20"] for r, x in zip(rows, loop) if not x]
        s["pass20_loops"] = float(np.mean(lp)) if lp else None
        s["pass20_rest"] = float(np.mean(nl)) if nl else None
        s["n_loops"] = len(lp)
    return s


def write_examples(out: Path, items: list[dict], outs: dict, n: int) -> list[str]:
    from anticipation.convert import events_to_midi

    picked = random.Random(0).sample(items, min(n, len(items)))
    for it in picked:
        d = out / "examples" / it["id"]
        d.mkdir(parents=True, exist_ok=True)
        for m, by in outs.items():
            for k in KINDS:
                toks = by[(it["id"], k)][:2046]
                try:
                    events_to_midi(toks[: len(toks) - len(toks) % 3]).save(str(d / f"{m}_{k}.mid"))
                except Exception as ex:  # noqa: BLE001  (a malformed sample: note it, keep going)
                    (d / f"{m}_{k}.error.txt").write_text(f"{type(ex).__name__}: {ex}\n")
        (d / "prompts.txt").write_text(
            f"combo: {it['combo']}\nparams: {json.dumps(it['params'])}\nfile: {it['location']} (bar {it['start_bar']})\n\n"
            f"A / C prompt:\n{it['prompt']}\n\nB prompt:\n{it['prompt']} {it['bar_text']}\n", encoding="utf-8")
    return [it["id"] for it in picked]


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def cmd_score(a) -> int:
    t0 = time.time()
    bench = str(Path(a.bench).expanduser().resolve())
    _init(bench)
    items = [json.loads(l) for l in open(a.items, encoding="utf-8") if l.strip()]
    by_id = {it["id"]: it for it in items}
    real = {r["id"]: r for r in map(json.loads, open(a.real, encoding="utf-8"))}
    models = dict(s.split("=", 1) for s in a.outputs)
    outs = {}
    for m, p in models.items():
        got = {}
        for line in open(p, encoding="utf-8"):
            o = json.loads(line)
            base, kind = o["id"].rsplit("#", 1)
            if base in by_id:
                got[(base, kind)] = o["tokens"]
        missing = [(i, k) for i in by_id for k in KINDS if (i, k) not in got]
        if missing:
            raise SystemExit(f"{p}: {len(missing)} samples missing, e.g. {missing[:3]}")
        outs[m] = got

    rows = {"real clip": [measures([{(s, p) for s, p, _ in b} for b in real[it["id"]]["bars"]])
                          for it in items if real[it["id"]]["bars"]]}
    with Pool(a.workers, initializer=_init, initargs=(bench,)) as pool:
        for m in models:
            for k in KINDS:
                rows[f"{m} {k}"] = pool.map(sample_measures, [(outs[m][(it["id"], k)], it) for it in items], chunksize=25)
                print(f"  {m} {k}: done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    summ = {name: summarize(r, name != "real clip") for name, r in rows.items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ex = write_examples(out, items, outs, a.examples) if a.examples else []

    n_real = len(rows["real clip"])
    L = [f"# Seed test: does a model loop the opening bar? ({time.strftime('%Y-%m-%d')})", "",
         f"{len(items)} items; first {HORIZON_S:g} s of every sample on a grid of bars as long as the opening bar, onsets "
         f"to 1/16, pitched notes only. Kinds: A prompt only, B + opening bar as text, C + opening bar as MIDI tokens. "
         f"Real clip = the clip itself from its opening bar on ({n_real} clips; bars in ticks).", "",
         f"| | bars 2.. repeating bar 1 (F1 >= {LOOP_F1:g}) | identical to bar 1 | samples looping (>= {LOOP_SHARE:.0%} "
         "of bars) | bars repeating an earlier bar | empty bars | pitch classes | pitches | notes | repeated pitch "
         "4-grams | all met at 20 s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, s in summ.items():
        L.append(f"| {name} | {pct(s['rep1'])} | {pct(s['rep1_exact'])} | {pct(s['loops'])} | {pct(s['self_rep'])} | "
                 f"{pct(s['empty'])} | {s['pc']:.0f} | {s['pitches']:.0f} | {s['notes']:.0f} | {pct(s['ngram4'])} | "
                 f"{pct(s.get('pass20'))} |")
    L += ["", "Shares are means over samples (in %); pitch classes, pitches and notes are medians.", "",
          "## All constraints met at 20 s, looping samples against the rest", "",
          "| | looping samples | met (looping) | met (rest) |", "|---|---|---|---|"]
    for name, s in summ.items():
        if name != "real clip":
            L.append(f"| {name} | {s['n_loops']} | {pct(s['pass20_loops'])} | {pct(s['pass20_rest'])} |")
    if ex:
        L += ["", f"Examples to listen to (`examples/<item>/<model>_<kind>.mid`, prompts in `prompts.txt`; the given bar "
                  f"is `data/seedtest/bar1/<item>.mid` on the Mac): {', '.join(ex)}."]
    (out / "repeat.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    (out / "repeat.json").write_text(json.dumps({"summary": summ, "examples": ex, "outputs": models, "items": a.items,
                                                 "horizon_s": HORIZON_S, "loop_f1": LOOP_F1, "loop_share": LOOP_SHARE},
                                                indent=1))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}/repeat.md", flush=True)
    for name, s in summ.items():
        print(f"  {name:10s} loops {pct(s['loops']):>5s}  rep1 {pct(s['rep1']):>5s}  pc {s['pc']:.0f}  "
              f"met@20 {pct(s.get('pass20')):>5s} (looping {pct(s.get('pass20_loops'))}, rest {pct(s.get('pass20_rest'))})")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("real", "score"):
        p = sub.add_parser(name)
        p.add_argument("--items", default=str(SEED_DIR / "items.jsonl"))
        p.add_argument("--real", default=str(SEED_DIR / "real_bars.jsonl"))
        p.add_argument("--workers", type=int, default=4 if name == "real" else 8)
    sc = sub.choices["score"]
    sc.add_argument("--bench", required=True, help="the teammate's bench/v0 folder (reward.py)")
    sc.add_argument("--outputs", nargs="+", required=True, help="name=path of a gen_vllm.py output, per model")
    sc.add_argument("--out", default=str(ROOT / "runs" / "seedtest"))
    sc.add_argument("--examples", type=int, default=6)
    a = ap.parse_args()
    return cmd_real(a) if a.cmd == "real" else cmd_score(a)


if __name__ == "__main__":
    sys.exit(main())
