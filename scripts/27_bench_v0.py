#!/usr/bin/env python
"""The teammate's constraint benchmark v0 and v2 (bench/v0 and bench/v2) on our models.

Kept because scripts/28_bench_v0_report.py and 39_sft_slide.py load it (and 41_rl_slide.py loads 39). The jobs
and figure scripts of benchmark v0 and v2 that the text below names (train/jobs/bench_v0.sbatch, bench_bylen.sbatch,
scripts/29-31) are not in this repository.

The benchmark asks for music from a stripped MidiCaps caption plus 1-4 constraint sentences (key, range, notes
sounding at once per instrument, banned intervals) and scores the output with its own checker (bench/v0/reward.py).
Its prompts use MIDI-LLM's original prompt, exactly like our caption rows (sftfmt.prompt_ids), so our generator can
sample them for the original model and for our LoRA checkpoints. The bench code is read from --bench (default: bench/
in the repository) and never changed: its reports are written there and moved into runs/.

  build  (Mac)  bench/v0/main.jsonl -> data/sft/bench_v0_s<N>.jsonl: level CAP, split "eval" rows for
                train/generate.py; N items per constraint combination (15 combinations), drawn with seed 0 per
                combination in sorted order (N = 1000: all 15,000 items in file order).
  score  (Mac)  runs/bench_v0/gen_<name>_<tag>_sample.jsonl (train/jobs/bench_v0.sbatch) -> the benchmark's output
                format (AMT ids, finish_reason "length") -> its analyze_main.py (report, gate causes, shuffled-
                constraint baseline) -> runs/bench_v0/{report,scored,summary}_<name>.*; for every pair of names its
                cmp_runs.py (paired bootstrap) -> runs/bench_v0/paired_<a>_vs_<b>.txt. --original also scores the
                caption's own MIDI file (its opening, cut to the same 2,046 tokens) under the name "original".
                --window S also scores every output as if generated with the benchmark's old time stop
                (gen_vllm.py --stop_s S: cut before the first time token after S seconds) on the items with
                window_s S (only notes starting before S count), under the names <name>_w<S>. Then chance (below)
                for every name.
  chance (Mac)  the chance level of every out_<name>.jsonl of a scored run: each output checked against the whole
                constraint sets of --swaps (16) other items of its combination -> chance_<name>.jsonl (the share met
                in full, and per constraint type). analyze_main.py's shuffled baseline draws each value from all
                items' values of its type instead, which misplaces single combinations: intervals never go with
                polyphony 1, so polyphony alone asks for 1 more often than that pool has it.
  build --from  (Mac)  a subset of a built file: its first N rows of every combination (file order, which is random
                within a combination) -> data/sft/bench_v0_pk<N>.jsonl, for generating several samples per item.
  passk  (Mac)  generations with several samples per item (bench_v0.sbatch with SAMPLES=16) -> pass@k for k = 1, 2,
                4, 8, 16 with the benchmark's estimator (reward.pass_at_k), whole sample and with --window S; its
                chance level, every sample of an item checked against the same swap sets as in chance (a new draw
                per sample would inflate a chance pass@k); and the share of items whose group of G samples has both a
                pass and a fail (GRPO gets a signal only from those under an all-or-nothing reward; the benchmark's
                RL uses groups of 8). Paired bootstrap over items for every pair of names, and for each name against
                its chance level. -> <run>/passk_report.txt, passk_items.jsonl
  bylen  (OSCAR)  the teammate's by-length curve (plan of 2026-11-27): every scored output (out_<name>.jsonl of score,
                window_s left null) cut to its first N notes for each N of --notes, a note being one (time, duration,
                note) triplet, so the first 3N tokens (682 notes = the whole 2,046-token sample; drum hits and REST
                padding count as notes). Per length: the share meeting every constraint (gate failures fail), and two
                chance levels: whole constraint sets of --swaps other items of the same combination (as chance), and
                of any other item ("the constraints of another prompt", whatever its combination). 95% bootstrap
                intervals over items; paired bootstrap for every pair of names, of the pass rate and of the margin
                over chance. Checks itself against score at 682 notes. -> <run>/by_length.{tsv,json},
                bylen_items.jsonl. With --passk, the pass@k run instead (pass@1/8/16, mixed@8 and chance per length)
                -> <run>/passk_by_length.{tsv,json}, checked against passk_items.jsonl at 682 notes.
                Both run in train/jobs/bench_bylen.sbatch (8 cores, about 7 minutes; too heavy for the Mac).
  captions  (Mac)  data/sft/bench_v0_captions.jsonl: the caption file the teammate's bench/v0/by_time.py reads (its
                bench/oscar/captions/midicaps_test_stripped_qwen38_27b.jsonl is in neither the branch nor our copy),
                rebuilt from data/raw/midicaps/train.json: per caption_id of main.jsonl its caption text and the MIDI
                file's instrument_summary ([] where MidiCaps has none). by_time.py uses it only to tell solo captions
                from the others; checked against the groups of the teammate's base run (bench/v2/results).
  bytime  (Mac)  benchmark v2 (bench/v2/SPEC.md, 2026-12-01): every scored output (out_<name>.jsonl of score) cut
                at each stop time (5 to 90 s, and the whole sample) and scored by the teammate's by_time.py, imported:
                its per-sample work, chance draw, summary and report (the same report as its own main, checked on 300
                samples) -> <run>/<name>_by_time.{txt,json} in its format; by_time.{tsv,json} with 95% intervals and
                paired differences (all met, margin over chance, gate, per type, limit of 1 kept); bytime_items.jsonl.
                Checks itself: full = score's whole-sample result, and the base model against the teammate's base
                run on all 15,000 items. About 1.5 minutes with --jobs 4; scripts/30_bench_v2_by_time.py draws it.

  python scripts/27_bench_v0.py build                      # data/sft/bench_v0_s200.jsonl (3,000 items)
  python scripts/27_bench_v0.py score --original --window 15   # after train/sync.sh pull
  python scripts/27_bench_v0.py chance                         # chance_<name>.jsonl for a run scored before it existed
  python scripts/27_bench_v0.py build --from data/sft/bench_v0_s200.jsonl --per-combo 20   # bench_v0_pk20.jsonl
  python scripts/27_bench_v0.py passk --run runs/bench_v0_passk --window 15                 # after the pull
  python scripts/27_bench_v0.py bylen --jobs 8            # by_length.{tsv,json} (after score; in bench_bylen.sbatch)
  python scripts/27_bench_v0.py bylen --passk --jobs 8    # passk_by_length.{tsv,json} (after passk; same job)
  python scripts/27_bench_v0.py captions                  # data/sft/bench_v0_captions.jsonl (by_time.py's captions)
  python scripts/27_bench_v0.py bytime --jobs 4           # by_time.{tsv,json} (after score and captions; Mac, nice)
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relabel import capeval, sftdata  # noqa: E402
from relabel.sftfmt import LLAMA_VOCAB_SIZE, load_tokenizer, prompt_ids  # noqa: E402

BENCH = ROOT / "bench"
N_NEW = 2046  # the benchmark's generation length: 682 whole (time, duration, note) triplets, no time stop
N_TIME = 10_000  # AMT time tokens 0..9999 (10 ms ticks, absolute onsets)
GEN_RE = re.compile(r"^gen_(?P<name>[^_]+)_(?P<tag>[^_]+)_sample\.jsonl$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pick(items: list[dict], per_combo: int, seed: int) -> list[dict]:
    """``per_combo`` items of every combination: random.Random(seed).sample per combination, combinations in sorted
    order (the same draw as the real-music check of 2026-11-22); all items in file order when it is 1000 or more."""
    by_combo = defaultdict(list)
    for it in items:
        by_combo[it["combo"]].append(it)
    if per_combo >= max(map(len, by_combo.values())):
        return items
    rng = random.Random(seed)
    return [it for c in sorted(by_combo) for it in rng.sample(by_combo[c], per_combo)]


def first_per_combo(rows: list[dict], per_combo: int) -> list[dict]:
    """The first ``per_combo`` rows of every combination, in file order. A built file is in random order within each
    combination (``pick``), so this is a random subset of it."""
    seen, out = defaultdict(int), []
    for r in rows:
        c = r["meta"]["combo"]
        if seen[c] < per_combo:
            out.append(r)
            seen[c] += 1
    return out


def cmd_build(a: argparse.Namespace) -> int:
    if a.from_:
        src = ROOT / a.from_
        rows = [json.loads(line) for line in src.open(encoding="utf-8") if line.strip()]
        sub = [dict(r, pick=dict(r["pick"], subset_of=a.from_, first_per_combo=a.per_combo))
               for r in first_per_combo(rows, a.per_combo)]
        out = ROOT / (a.out or f"data/sft/bench_v0_pk{a.per_combo}.jsonl")
        sftdata.write_jsonl(out, sub)
        combos = len({r["meta"]["combo"] for r in sub})
        print(f"[27] wrote {out.relative_to(ROOT)}: {len(sub):,} items ({combos} combinations), the first "
              f"{a.per_combo} of each in {a.from_}")
        return 0
    main = Path(a.bench) / "v0" / "main.jsonl"
    items = [json.loads(line) for line in main.open(encoding="utf-8")]
    chosen = pick(items, a.per_combo, a.seed)
    tok = load_tokenizer(a.tokenizer)
    out = ROOT / (a.out or f"data/sft/bench_v0_s{a.per_combo}.jsonl")
    src = {"file": "bench/v0/main.jsonl", "sha256": sha256(main), "per_combo": a.per_combo, "seed": a.seed}
    rows = []
    for it in chosen:
        ids = prompt_ids(it["prompt"], tok)
        rows.append({"id": it["id"], "lakh_id": it["caption_id"], "split": capeval.CAP_SPLIT, "level": capeval.CAP_LEVEL,
                     "format": "caption", "n_bars": None, "bpm": None, "win_quant": None, "n_notes": None,
                     "programs": None, "text": it["prompt"], "location": None,
                     "meta": {k: it[k] for k in ("combo", "k", "families", "params", "templates")},
                     "pick": src, "input_ids": ids, "n_prompt": len(ids)})
    sftdata.write_jsonl(out, rows)
    lens = sorted(r["n_prompt"] for r in rows)
    combos = len({r["meta"]["combo"] for r in rows})
    print(f"[27] wrote {out.relative_to(ROOT)}: {len(rows):,} items ({combos} combinations), prompts {lens[0]}-{lens[-1]} "
          f"ids (median {lens[len(lens) // 2]}); source {src['file']} sha256 {src['sha256'][:12]}")
    return 0


def to_outputs(gen_path: Path, out_path: Path) -> int:
    """train/generate.py lines -> the benchmark's output lines (gen_vllm.py): AMT ids without the Llama offset, whole
    triplets only, finish_reason "length" (no EOS is allowed, so every sample runs to the token cap)."""
    rows = []
    for line in gen_path.open(encoding="utf-8"):
        g = json.loads(line)
        if g["eos"]:
            raise SystemExit(f"[27] {gen_path.name}: {g['id']} ended with EOS; generate with --no-eos")
        toks = [x - LLAMA_VOCAB_SIZE for x in g["gen_ids"]]
        toks = toks[:len(toks) - len(toks) % 3]
        rows.append({"id": g["id"], "sample": g["sample"], "tokens": toks, "n_tokens": len(toks),
                     "finish_reason": "length" if len(g["gen_ids"]) >= N_NEW else "stop"})
    sftdata.write_jsonl(out_path, rows)
    return len(rows)


def original_outputs(data: Path, out_path: Path) -> int:
    """The caption's own MIDI file (MidiCaps, data/raw) as an output: its opening with AMT's REST padding, cut to the
    same 2,046 tokens (capeval.reference_ids, as the replay rows and the degradation check's reference)."""
    rows, missing = [], 0
    for r in sftdata.load_rows(data, split=capeval.CAP_SPLIT):
        path = ROOT / "data/raw/midicaps/lmd_full" / r["lakh_id"][0] / f"{r['lakh_id']}.mid"
        try:
            ids = capeval.reference_ids(path, N_NEW)
        except Exception:  # missing or unreadable file: left out
            missing += 1
            continue
        rows.append({"id": r["id"], "sample": 0, "tokens": [x - LLAMA_VOCAB_SIZE for x in ids], "n_tokens": len(ids),
                     "finish_reason": "length" if len(ids) >= N_NEW else "stop"})
    sftdata.write_jsonl(out_path, rows)
    if missing:
        print(f"[27] original: {missing} caption files missing or unreadable, left out")
    return len(rows)


def cut_at_stop(tokens: list[int], stop_s: float) -> tuple[list[int], bool]:
    """What the benchmark's generator returns with --stop_s (bench/oscar/gen_vllm.py stop_ids + clean): generation
    ends at the first time token after stop_s, wherever it falls; that token is dropped and whole triplets are kept.
    Sampling runs left to right, so the cut prefix of a longer sample is exactly that stopped generation.
    Returns (tokens, stopped)."""
    first = int(round(stop_s * 100)) + 1
    k = next((i for i, x in enumerate(tokens) if first <= x < N_TIME), None)
    if k is None:
        return tokens, False
    return tokens[:k - k % 3], True


def window_files(outputs: Path, items: Path, stop_s: float, out_path: Path, items_out: Path) -> int:
    """outputs cut at stop_s (finish_reason "stop" where cut) and the items with window_s = stop_s; returns the
    number of samples cut."""
    if not items_out.exists():
        rows = [dict(json.loads(line), window_s=stop_s) for line in items.open(encoding="utf-8") if line.strip()]
        sftdata.write_jsonl(items_out, rows)
    rows, n_cut = [], 0
    for line in outputs.open(encoding="utf-8"):
        o = json.loads(line)
        toks, stopped = cut_at_stop(o["tokens"], stop_s)
        n_cut += stopped
        rows.append(dict(o, tokens=toks, n_tokens=len(toks), finish_reason="stop" if stopped else o["finish_reason"]))
    sftdata.write_jsonl(out_path, rows)
    return n_cut


def analyze(bench: Path, outputs: Path, name: str, run: Path, items: Path | None = None) -> None:
    """The benchmark's analyze_main.py on one output file; its report and files moved into ``run``."""
    tag = f"ours_{name.replace('-', '_')}"
    p = subprocess.run([sys.executable, str(bench / "v0" / "analyze_main.py"), "--outputs", str(outputs),
                        "--items", str(items or bench / "v0" / "main.jsonl"), "--tag", tag],
                       capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"[27] analyze_main.py failed on {outputs.name}:\n{p.stdout[-2000:]}{p.stderr[-2000:]}")
    (run / f"report_{name}.txt").write_text(p.stdout)
    for kind, ext in (("scored", "jsonl"), ("summary", "json")):
        shutil.move(str(bench / "v0" / "results" / f"{tag}_{kind}.{ext}"), str(run / f"{kind}_{name}.{ext}"))


def headline(report: str) -> str:
    """pass@1, gate and the four single-constraint pass rates from the ALL / k=1 / single-type rows of a report."""
    rows = {}
    for line in report.splitlines():
        m = re.match(r"^(ALL|k=\d \(all combos\)|key|range|polyphony|intervals)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)",
                     line)
        if m and m.group(1) not in rows:
            rows[m.group(1)] = (float(m.group(3)), float(m.group(5)))
    if "ALL" not in rows:
        return "(no ALL row)"
    ks = " / ".join(f"{rows[f'k={k} (all combos)'][1]:.3f}" for k in range(1, 5) if f"k={k} (all combos)" in rows)
    one = ", ".join(f"{f} {rows[f][1]:.3f}" for f in ("key", "range", "polyphony", "intervals") if f in rows)
    return f"pass@1 {rows['ALL'][1]:.3f} (k=1-4: {ks}); gate {rows['ALL'][0]:.2f}; single: {one}"


def cmd_score(a: argparse.Namespace) -> int:
    run, bench = ROOT / a.run, Path(a.bench)
    gens = sorted(p for p in run.glob("gen_*_sample.jsonl") if GEN_RE.match(p.name)
                  and (not a.tag or GEN_RE.match(p.name)["tag"] == a.tag))
    if a.names:
        gens = [p for p in gens if GEN_RE.match(p.name)["name"] in a.names]
    names = []
    for g in gens:
        name = GEN_RE.match(g.name)["name"]
        n = to_outputs(g, run / f"out_{name}.jsonl")
        analyze(bench, run / f"out_{name}.jsonl", name, run)
        names.append(name)
        print(f"[27] {name}: {n:,} samples")
    if a.original:
        data = ROOT / a.data
        n = original_outputs(data, run / "out_original.jsonl")
        analyze(bench, run / "out_original.jsonl", "original", run)
        names.append("original")
        print(f"[27] original: {n:,} caption files")
    if not names:
        raise SystemExit(f"[27] nothing to score in {run}")
    groups = [names]
    if a.window:
        sfx, items_w = f"_w{a.window:g}", run / f"items_w{a.window:g}.jsonl"
        for name in names:
            n_cut = window_files(run / f"out_{name}.jsonl", bench / "v0" / "main.jsonl", a.window,
                                 run / f"out_{name}{sfx}.jsonl", items_w)
            analyze(bench, run / f"out_{name}{sfx}.jsonl", name + sfx, run, items_w)
            print(f"[27] {name}{sfx}: stopped at {a.window:g} s in {n_cut:,} samples")
        groups.append([name + sfx for name in names])
    for x, y in (pair for group in groups for pair in itertools.combinations(group, 2)):
        p = subprocess.run([sys.executable, str(bench / "v0" / "cmp_runs.py"), str(run / f"scored_{x}.jsonl"),
                            str(run / f"scored_{y}.jsonl")], capture_output=True, text=True)
        if p.returncode:
            raise SystemExit(f"[27] cmp_runs.py {x} vs {y} failed:\n{p.stderr[-2000:]}")
        (run / f"paired_{x}_vs_{y}.txt").write_text(p.stdout)
    every = [name for group in groups for name in group]
    chance = chance_files(load_reward(bench), run, every, load_items(bench), a.swaps)
    for name in every:
        print(f"[27] {name:18s} {headline((run / f'report_{name}.txt').read_text())}; chance {chance[name]:.3f}")
    shown = run.relative_to(ROOT) if run.is_relative_to(ROOT) else run
    print(f"[27] reports: {shown}/report_<name>.txt, paired_<a>_vs_<b>.txt, chance_<name>.jsonl")
    return 0


KS, GROUPS_OF = (1, 2, 4, 8, 16), (8, 16)  # pass@k; GRPO group sizes for the mixed share
SWAPS = 16  # the chance level: constraint sets of this many other items of the same combination


def pass_at_k(n: int, c: int, k: int) -> float:
    """At least one of k samples passes, from c passes in n samples (unbiased; as the benchmark's reward.pass_at_k)."""
    return 1.0 if n - c < k else 1 - comb(n - c, k) / comb(n, k)


def mixed(n: int, c: int, g: int) -> float:
    """A group of g of the n samples (drawn without replacement) has both a pass and a fail."""
    return 1 - comb(n - c, g) / comb(n, g) - comb(c, g) / comb(n, g)


def swap_sets(items: dict[str, dict], ids: list[str], m: int = SWAPS, seed: int = 0) -> dict[str, list[dict]]:
    """The chance level's constraint sets. Per item, the whole sets (params) of m other items of its combination among
    ``ids``, drawn with a seed of its own, so an item gets the same sets whatever else is scored. A value drawn per
    type from all items (analyze_main.py's shuffled baseline) would mix in values a combination never asks for:
    intervals never go with polyphony 1, so polyphony alone asks for 1 more often than the pool has it."""
    by_combo = defaultdict(list)
    for i in sorted(set(ids)):
        by_combo[items[i]["combo"]].append(i)
    out = {}
    for i in sorted(set(ids)):
        others = [j for j in by_combo[items[i]["combo"]] if j != i]
        if not others:
            raise SystemExit(f"[27] {i}: no other item of its combination to take constraints from")
        out[i] = [items[j]["params"] for j in random.Random(f"{seed}/{i}").sample(others, min(m, len(others)))]
    return out


def swap_hits(R, tokens: list[int], item: dict, sets: list[dict]) -> tuple[dict, list[dict[str, bool]]]:
    """The benchmark's score of one output, and for each swap set which of its constraints the output meets (none when
    it fails the gate, as for its own constraints)."""
    r = R.score(tokens, item)
    if not r["gate"]:
        return r, [dict.fromkeys(s, False) for s in sets]
    notes, parts, _, _ = R.parsed(tokens, item)
    if parts is None and any(R.per_instrument(s) for s in sets):  # a set of another combination (swap_sets_any)
        w = item.get("window_s", R.WINDOW_S)
        parts = {p: R.window(ns, w) for p, ns in R.parse_parts(tokens).items()}
    return r, [{f: bool(R.run_check(f, v, notes, parts)[0]) for f, v in s.items()} for s in sets]


def write_chance(R, outputs: Path, items: dict[str, dict], out_path: Path, window: float | None = None,
                 m: int = SWAPS) -> float:
    """The chance level of every output in a benchmark-format file, with the items' window if given: the share of its
    swap sets it meets in full ("all"), and per constraint type the share whose constraint of that type it meets
    ("types") -> out_path, one row per output. Returns the mean of "all"."""
    outs = [json.loads(line) for line in outputs.open(encoding="utf-8") if line.strip()]
    sets = swap_sets(items, [o["id"] for o in outs], m)
    rows = []
    for o in outs:
        it = items[o["id"]] if window is None else dict(items[o["id"]], window_s=window)
        _, hits = swap_hits(R, o["tokens"], it, sets[o["id"]])
        rows.append({"id": o["id"], "sample": o.get("sample", 0), "all": float(np.mean([all(h.values()) for h in hits])),
                     "types": {f: float(np.mean([h[f] for h in hits])) for f in it["params"]}})
    sftdata.write_jsonl(out_path, rows)
    return float(np.mean([r["all"] for r in rows]))


def chance_files(R, run: Path, names: list[str], items: dict[str, dict], m: int = SWAPS) -> dict[str, float]:
    """write_chance on out_<name>.jsonl for every name (a name ending in _w<S> with window S) -> chance_<name>.jsonl.
    Returns the mean chance level per name."""
    out = {}
    for name in names:
        w = re.search(r"_w([\d.]+)$", name)
        out[name] = write_chance(R, run / f"out_{name}.jsonl", items, run / f"chance_{name}.jsonl",
                                 float(w.group(1)) if w else None, m)
    return out


def load_reward(bench: Path):
    """The benchmark's own scorer, bench/v0/reward.py (imported, not changed)."""
    spec = importlib.util.spec_from_file_location("bench_v0_reward", bench / "v0" / "reward.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_items(bench: Path) -> dict[str, dict]:
    """The benchmark's 15,000 items (bench/v0/main.jsonl) by id."""
    with (bench / "v0" / "main.jsonl").open(encoding="utf-8") as fh:
        return {it["id"]: it for it in map(json.loads, fh)}


def cmd_chance(a: argparse.Namespace) -> int:
    run, bench = ROOT / a.run, Path(a.bench)
    names = sorted(p.stem[len("out_"):] for p in run.glob("out_*.jsonl"))
    names = [nm for nm in names if not a.names or nm in a.names]
    if not names:
        raise SystemExit(f"[27] no out_<name>.jsonl in {run}; score the run first")
    for name, x in chance_files(load_reward(bench), run, names, load_items(bench), a.swaps).items():
        print(f"[27] {name:18s} chance {x:.3f}")
    shown = run.relative_to(ROOT) if run.is_relative_to(ROOT) else run
    print(f"[27] wrote {shown}/chance_<name>.jsonl")
    return 0


def boot(per_item: dict[str, np.ndarray], x: str, y: str, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """mean(y) - mean(x) over the items, with its paired bootstrap 95% interval (as cmp_runs.py)."""
    a, b = per_item[x], per_item[y]
    idx = np.random.default_rng(seed).integers(0, len(a), (n, len(a)))
    d = b[idx].mean(1) - a[idx].mean(1)
    return float(b.mean() - a.mean()), float(np.quantile(d, .025)), float(np.quantile(d, .975))


def cmd_passk(a: argparse.Namespace) -> int:
    run, bench = ROOT / a.run, Path(a.bench)
    R, items = load_reward(bench), load_items(bench)
    samples = {}
    for g in sorted(run.glob("gen_*_sample.jsonl")):
        m = GEN_RE.match(g.name)
        if not m or (a.names and m["name"] not in a.names):
            continue
        by_id = defaultdict(list)
        for line in g.open(encoding="utf-8"):
            r = json.loads(line)
            if r["eos"]:
                raise SystemExit(f"[27] {g.name}: {r['id']} ended with EOS; generate with --no-eos")
            toks = [x - LLAMA_VOCAB_SIZE for x in r["gen_ids"]]
            by_id[r["id"]].append(toks[:len(toks) - len(toks) % 3])
        samples[m["name"]] = by_id
    if not samples:
        raise SystemExit(f"[27] no generations in {run}")
    names = sorted(samples)
    ids = sorted(set.intersection(*(set(s) for s in samples.values())))
    n = min(len(samples[nm][i]) for nm in names for i in ids)
    if n < 2 or any(len(samples[nm][i]) != n for nm in names for i in ids):
        raise SystemExit(f"[27] passk needs the same number (2 or more) of samples for every item and name; min {n}")
    chance = swap_sets(items, ids, a.swaps)
    views = [("", None)] + ([(f"_w{a.window:g}", a.window)] if a.window else [])
    rows = []
    for name in names:
        for sfx, w in views:
            for i in ids:
                it = items[i] if w is None else dict(items[i], window_s=w)
                gate, c, cc = 0, 0, [0] * len(chance[i])
                ct, cct = dict.fromkeys(it["params"], 0), [dict.fromkeys(it["params"], 0) for _ in chance[i]]
                for t in samples[name][i]:
                    t = t if w is None else cut_at_stop(t, w)[0]
                    r, hits = swap_hits(R, t, it, chance[i])
                    gate += r["gate"]
                    c += r["all"]
                    for f, (ok, _, _) in r["checks"].items():  # not met when the gate fails
                        ct[f] += ok
                    for d, h in enumerate(hits):
                        cc[d] += all(h.values())
                        for f, ok in h.items():
                            cct[d][f] += ok
                rows.append({"name": name, "view": sfx, "id": i, "k": it["k"], "combo": it["combo"], "n": n,
                             "gate": gate, "c": c, "c_chance": cc, "c_types": ct, "c_chance_types": cct})
    sftdata.write_jsonl(run / "passk_items.jsonl", rows)
    ks, gs = [k for k in KS if k <= n], [g for g in GROUPS_OF if g <= n]
    out = [f"pass@k on the constraint benchmark v0: {n} samples per item, {len(ids)} items, models {', '.join(names)}.",
           f"chance: every sample of an item checked against the whole constraint sets of {a.swaps} other items of its "
           "combination (all of them if fewer), the same sets for all its samples, averaged. mixed@G: share of items "
           "whose group of G samples has both a pass and a fail.",
           ""]
    head = (f"{'group':10s} {'name':14s} {'items':>5s} {'gate':>5s} " + " ".join(f"{'@' + str(k):>6s}" for k in ks)
            + "  chance " + " ".join(f"{'@' + str(k):>6s}" for k in ks) + "  " + " ".join(f"{'mix@' + str(g):>7s}"
                                                                                       for g in gs))
    printed = []
    for sfx, w in views:
        out += [f"== {'whole sample (the benchmark rule)' if w is None else f'first {w:g} seconds'}", head]
        for grp, keep in [("ALL", lambda r: True)] + [(f"k={k}", lambda r, k=k: r["k"] == k) for k in range(1, 5)]:
            for name in names:
                rs = [r for r in rows if r["name"] == name and r["view"] == sfx and keep(r)]
                if not rs:
                    continue
                pk = [np.mean([pass_at_k(r["n"], r["c"], k) for r in rs]) for k in ks]
                ck = [np.mean([pass_at_k(r["n"], x, k) for r in rs for x in r["c_chance"]]) for k in ks]
                mx = [np.mean([mixed(r["n"], r["c"], g) for r in rs]) for g in gs]
                gate = np.mean([r["gate"] / r["n"] for r in rs])
                out.append(f"{grp:10s} {name:14s} {len(rs):5d} {gate:5.2f} " + " ".join(f"{x:6.3f}" for x in pk)
                           + "         " + " ".join(f"{x:6.3f}" for x in ck) + "  " + " ".join(f"{x:7.3f}" for x in mx))
                if grp == "ALL":
                    printed.append(f"[27] {name + sfx:20s} pass@1 {pk[0]:.3f}, @{ks[-1]} {pk[-1]:.3f} (chance "
                                   f"{ck[0]:.3f}, {ck[-1]:.3f}); mixed@{gs[0] if gs else '-'} "
                                   f"{mx[0] if mx else float('nan'):.3f}; gate {gate:.2f}")
        for x, y in itertools.combinations(names, 2):
            per = lambda f: {nm: np.array([f(r) for r in rows if r["name"] == nm and r["view"] == sfx])  # noqa: E731
                             for nm in (x, y)}
            diffs = [f"pass@{k} {'%+.3f [%+.3f, %+.3f]' % boot(per(lambda r, k=k: pass_at_k(r['n'], r['c'], k)), x, y)}"
                     for k in (1, ks[-1])]
            diffs += [f"mixed@{g} {'%+.3f [%+.3f, %+.3f]' % boot(per(lambda r, g=g: mixed(r['n'], r['c'], g)), x, y)}"
                      for g in gs[:1]]
            out.append(f"paired {y} - {x} (bootstrap over items): " + "; ".join(diffs))
        for name in names:
            rs = [r for r in rows if r["name"] == name and r["view"] == sfx]
            diffs = []
            for k in (1, ks[-1]):
                per = {"own": np.array([pass_at_k(r["n"], r["c"], k) for r in rs]),
                       "chance": np.array([np.mean([pass_at_k(r["n"], x, k) for x in r["c_chance"]]) for r in rs])}
                diffs.append(f"pass@{k} {'%+.3f [%+.3f, %+.3f]' % boot(per, 'chance', 'own')}")
            out.append(f"{name} own constraints - chance (bootstrap over items): " + "; ".join(diffs))
        out.append(f"per type, items with it, that constraint alone (not met when the gate fails): pass@1, @{ks[-1]}; "
                   "chance the same")
        for f in sorted({f for r in rows for f in r["c_types"]}):
            for name in names:
                rs = [r for r in rows if r["name"] == name and r["view"] == sfx and f in r["c_types"]]
                own = [np.mean([pass_at_k(r["n"], r["c_types"][f], k) for r in rs]) for k in (1, ks[-1])]
                luck = [np.mean([pass_at_k(r["n"], x[f], k) for r in rs for x in r["c_chance_types"]])
                        for k in (1, ks[-1])]
                out.append(f"  {f:10s} {name:14s} {len(rs):5d}  {own[0]:.3f} {own[1]:.3f}  chance {luck[0]:.3f} "
                           f"{luck[1]:.3f}")
        out.append("")
    (run / "passk_report.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
    for line in printed:
        print(line)
    shown = run.relative_to(ROOT) if run.is_relative_to(ROOT) else run
    print(f"[27] {n} samples x {len(ids)} items; wrote {shown}/passk_report.txt, passk_items.jsonl")
    return 0


# --------------------------------------------------------------------------- by length (the teammate's curve)

NOTES = (32, 64, 128, 192, 256, 384, 512, 682)  # read off the graph in the teammate's plan of 2026-11-27 (8 points,
# ticks at 32, 128, 256, 384, 512, 682): to be confirmed with them
LABELS = {"base": ("base", "Base MIDI-LLM"), "sftv0r10-ep3": ("abc_sft", "ABC → MIDI SFT"),
          "sftv0r10-ep3-rl40": ("abc_sft_rl40", "ABC → MIDI SFT + RL (40 steps)"),
          "original": ("original", "Original music (reference)")}  # (key, label) for readers outside the project
FAMS = ("key", "range", "polyphony", "intervals")
DRUM_IDS = range(11000 + 128 * 128, 11000 + 129 * 128)  # AMT note ids of instrument 128, the drum kit
REST_ID = 27512


def cut_notes(tokens: list[int], n: int) -> list[int]:
    """The first n notes of a sample, as the teammate's by-length curve counts them: its first 3n tokens. A note is
    one (time, duration, note) triplet, drum hits and AMT's REST padding included, so 682 notes are the whole
    2,046-token sample. A shorter sample (an original file's opening can be) comes back whole."""
    if n < 1:
        raise ValueError(f"cut_notes: n must be at least 1, got {n}")
    return tokens[:3 * n]


def swap_sets_any(items: dict[str, dict], ids: list[str], m: int = SWAPS, seed: int = 0) -> dict[str, list[dict]]:
    """The chance level as the teammate's graph words it, "the constraints of another prompt": per item, the whole
    sets of m other items among ``ids`` of any combination, so a sample may be checked against more or fewer
    constraints than its own prompt has. Seeded per item, like swap_sets."""
    pool = sorted(set(ids))
    if len(pool) < 2:
        raise SystemExit("[27] swap_sets_any needs 2 or more items")
    out = {}
    for p, i in enumerate(pool):
        draw = random.Random(f"any/{seed}/{i}").sample(range(len(pool) - 1), min(m, len(pool) - 1))
        out[i] = [items[pool[d + (d >= p)]]["params"] for d in draw]
    return out


_REWARDS: dict = {}


def _reward(bench: str):
    """load_reward, once per process (run_jobs workers)."""
    if bench not in _REWARDS:
        _REWARDS[bench] = load_reward(Path(bench))
    return _REWARDS[bench]


def run_jobs(fn, jobs: list, n_proc: int) -> list:
    """fn over jobs, results in order; in n_proc spawned processes when more than 1."""
    if n_proc <= 1:
        return [fn(j) for j in jobs]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(n_proc) as pool:
        return pool.map(fn, jobs, chunksize=max(1, len(jobs) // (n_proc * 20)))


def length_rows(job: tuple) -> list[dict]:
    """One output at every length (a run_jobs task): the benchmark's score of its first n notes against the item's
    own constraints, the two chance levels, and what the gate saw (drum and REST triplets counted on the note slot of
    every triplet, so approximate after a malformed token). job = (bench, tokens, item, same-combination sets,
    any-prompt sets, lengths)."""
    bench, tokens, item, same, anyp, lengths = job
    R = _reward(bench)
    out = []
    for n in lengths:
        t = cut_notes(tokens, n)
        r, hits = swap_hits(R, t, item, same + anyp)
        hs, ha = hits[:len(same)], hits[len(same):]
        kinds = t[2::3]
        out.append({"notes": n, "have": len(t) // 3, "gate": r["gate"], "all": r["all"], "pitched": r["n_notes"],
                    "crowd": r["max_onset_events"], "drums": sum(x in DRUM_IDS for x in kinds),
                    "rests": sum(x == REST_ID for x in kinds), "last_s": r["last_onset_s"],
                    "types": {f: c[0] for f, c in r["checks"].items()},
                    "chance": float(np.mean([all(h.values()) for h in hs])),
                    "chance_types": {f: float(np.mean([h[f] for h in hs])) for f in item["params"]},
                    "chance_any": float(np.mean([all(h.values()) for h in ha]))})
    return out


def ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> list[float]:
    """[mean, 2.5%, 97.5%]: percentile bootstrap of the mean over items (as boot, unpaired)."""
    idx = np.random.default_rng(seed).integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return [float(x.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def bylen_summary(rows: list[dict], names: list[str], lengths: list[int]) -> dict:
    """Per name and length the curve's numbers with 95% intervals, then per pair of names (y - x, paired over their
    common items) the difference in the pass rate and in the margin over each chance level."""
    by = {(r["name"], r["id"]): {x["notes"]: x for x in r["by_n"]} for r in rows}
    ids = {nm: sorted(i for m, i in by if m == nm) for nm in names}

    def arr(nm, n, f, keep=None):
        return np.array([float(f(by[nm, i][n])) for i in (ids[nm] if keep is None else keep)])

    out = {"lengths": lengths, "models": {}, "paired": []}
    for nm in names:
        key, label = LABELS.get(nm, (nm, nm))
        curve = []
        for n in lengths:
            xs = [by[nm, i][n] for i in ids[nm]]
            own, ch, cha = (arr(nm, n, lambda x, f=f: x[f]) for f in ("all", "chance", "chance_any"))
            fail = [x for x in xs if not x["gate"]]
            types = {}
            for f in FAMS:
                ys = [x for x in xs if f in x["types"]]
                if ys:
                    types[f] = {"items": len(ys), "met": float(np.mean([x["types"][f] for x in ys])),
                                "chance": float(np.mean([x["chance_types"][f] for x in ys]))}
            curve.append({"notes": n, "all_met": ci(own), "chance": ci(ch), "chance_any_prompt": ci(cha),
                          "above_chance": ci(own - ch), "above_chance_any_prompt": ci(own - cha),
                          "gate_pass": float(np.mean([x["gate"] for x in xs])),
                          "reached_n": float(np.mean([x["have"] >= n for x in xs])),
                          "gate_few_pitched": len([x for x in fail if x["pitched"] < 16]) / len(xs),
                          "gate_crowded": len([x for x in fail if x["pitched"] >= 16]) / len(xs),
                          "no_pitched_note": float(np.mean([x["pitched"] == 0 for x in xs])),
                          "pitched_median": float(np.median([x["pitched"] for x in xs])),
                          "last_onset_s_median": float(np.median([x["last_s"] for x in xs])),
                          "per_type": types})
        out["models"][nm] = {"key": key, "label": label, "prompts": len(ids[nm]), "by_length": curve}
    for x, y in itertools.combinations(names, 2):
        common = sorted(set(ids[x]) & set(ids[y]))
        diffs = []
        for n in lengths:
            o = {nm: arr(nm, n, lambda r: r["all"], common) for nm in (x, y)}
            m = {nm: o[nm] - arr(nm, n, lambda r: r["chance"], common) for nm in (x, y)}
            ma = {nm: o[nm] - arr(nm, n, lambda r: r["chance_any"], common) for nm in (x, y)}
            diffs.append({"notes": n, "all_met": list(boot(o, x, y)), "above_chance": list(boot(m, x, y)),
                          "above_chance_any_prompt": list(boot(ma, x, y))})
        out["paired"].append({"a": LABELS.get(x, (x,))[0], "b": LABELS.get(y, (y,))[0], "prompts": len(common),
                              "b_minus_a": diffs})
    return out


def order_names(names) -> list[str]:
    """The names of LABELS first, in its order, then the rest sorted."""
    return [nm for nm in LABELS if nm in names] + sorted(set(names) - set(LABELS))


def check_whole(run: Path, rows: list[dict], names: list[str], n_max: int) -> list[str]:
    """The n_max-note rows (the whole sample) against score's own scored_<name> and chance_<name> files, item by
    item: lines saying how many agree."""
    out = []
    for nm in names:
        mine = {r["id"]: next(x for x in r["by_n"] if x["notes"] == n_max) for r in rows if r["name"] == nm}
        said = []
        for what, kind, mf in (("pass", "scored", "all"), ("chance", "chance", "chance")):
            p = run / f"{kind}_{nm}.jsonl"
            if not p.exists():
                said.append(f"no {p.name}")
                continue
            ref = {s["id"]: float(s["all"]) for s in map(json.loads, p.open(encoding="utf-8"))}
            same = sum(i in ref and ref[i] == float(x[mf]) for i, x in mine.items())
            said.append(f"{what} {same}/{len(mine)} equal ({np.mean([float(x[mf]) for x in mine.values()]):.4f} "
                        f"vs {np.mean([v for i, v in ref.items() if i in mine]):.4f})")
        out.append(f"[27] check {n_max} notes = whole sample, {nm}: " + "; ".join(said))
    return out


def cmd_bylen(a: argparse.Namespace) -> int:
    if a.passk:
        return passk_bylen(a)
    run, bench = ROOT / (a.run or "runs/bench_v0"), Path(a.bench)
    items, lengths = load_items(bench), sorted(set(a.notes))
    names = order_names(a.names or [p.stem[len("out_"):] for p in run.glob("out_*.jsonl")
                                    if not re.search(r"_w[\d.]+$", p.stem)])
    if not names:
        raise SystemExit(f"[27] no out_<name>.jsonl in {run}; score the run first")
    jobs, keys = [], []
    for nm in names:
        outs = [json.loads(line) for line in (run / f"out_{nm}.jsonl").open(encoding="utf-8") if line.strip()]
        ids = [o["id"] for o in outs]
        same, anyp = swap_sets(items, ids, a.swaps), swap_sets_any(items, ids, a.swaps)  # as write_chance: own ids
        for o in outs:
            jobs.append((str(bench), o["tokens"], items[o["id"]], same[o["id"]], anyp[o["id"]], lengths))
            keys.append((nm, o["id"], o.get("sample", 0)))
    res = run_jobs(length_rows, jobs, a.jobs)
    rows = [{"name": nm, "id": i, "sample": s, "k": items[i]["k"], "combo": items[i]["combo"], "by_n": r}
            for (nm, i, s), r in zip(keys, res)]
    sftdata.write_jsonl(run / "bylen_items.jsonl", rows)
    summ = bylen_summary(rows, names, lengths)
    summ["about"] = {
        "note": "one (time, duration, note) triplet; the first N notes are the first 3N tokens (drum hits and REST "
                "padding count; 682 notes = the whole 2,046-token sample); scored with bench/v0/reward.py, window_s "
                "null; a sample failing the gate (16 pitched notes, 64 events at one onset) meets nothing",
        "chance": f"share of {a.swaps} other prompts' whole constraint sets the same sample meets in full: of the same "
                  "combination (chance) or of any combination (chance_any_prompt)",
        "intervals": "95% percentile bootstrap over prompts (2,000 resamples, seed 0); paired by prompt for b - a",
        "lengths": "read off the teammate's graph of 2026-11-27; to be confirmed"}
    (run / "by_length.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    cols = ("all_met", "chance", "chance_any_prompt")
    head = ["model", "label", "notes", "prompts"] + [c + s for c in cols for s in ("", "_lo", "_hi")] + ["gate_pass",
                                                                                                         "reached_n"]
    lines = ["\t".join(head)]
    for nm in names:
        m = summ["models"][nm]
        for x in m["by_length"]:
            lines.append("\t".join([m["key"], m["label"], str(x["notes"]), str(m["prompts"])]
                                   + [f"{v:.4f}" for c in cols for v in x[c]]
                                   + [f"{x['gate_pass']:.4f}", f"{x['reached_n']:.4f}"]))
    (run / "by_length.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # the console: pass / chance per name, then the first pair (by default the SFT model minus the original model)
    pair = summ["paired"][0] if summ["paired"] else None
    counts = ", ".join(f"{nm} {summ['models'][nm]['prompts']}" for nm in names)
    print(f"[27] by length: {len(rows):,} samples ({counts}), {len(lengths)} lengths; "
          "pass / chance (same combination, any prompt) in %")
    print("notes " + " ".join(f"{LABELS.get(nm, (nm,))[0][:12]:>20s}" for nm in names)
          + (f"   {pair['b']} - {pair['a']}: pass, margin over chance" if pair else ""))
    for j, n in enumerate(lengths):
        cells = []
        for nm in names:
            x = summ["models"][nm]["by_length"][j]
            cells.append(f"{100 * x['all_met'][0]:5.1f} /{100 * x['chance'][0]:5.1f},{100 * x['chance_any_prompt'][0]:5.1f}")
        tail = ""
        if pair:
            d, mg = pair["b_minus_a"][j]["all_met"], pair["b_minus_a"][j]["above_chance"]
            tail = (f"   {100 * d[0]:+5.1f} [{100 * d[1]:+5.1f},{100 * d[2]:+5.1f}]  "
                    f"{100 * mg[0]:+5.1f} [{100 * mg[1]:+5.1f},{100 * mg[2]:+5.1f}]")
        print(f"{n:5d} " + " ".join(f"{c:>20s}" for c in cells) + tail)
    if max(lengths) == N_NEW // 3:
        for line in check_whole(run, rows, names, N_NEW // 3):
            print(line)
    shown = run.relative_to(ROOT) if run.is_relative_to(ROOT) else run
    print(f"[27] wrote {shown}/by_length.tsv, by_length.json, bylen_items.jsonl")
    return 0


def passk_length_rows(job: tuple) -> list[dict]:
    """All samples of one item at every length (a run_jobs task): gate passes, passes, and per chance set the samples
    meeting it in full (the same sets for every sample, as passk). job = (bench, samples, item, sets, lengths)."""
    bench, samples, item, sets, lengths = job
    R = _reward(bench)
    out = []
    for n in lengths:
        gate = c = 0
        cc = [0] * len(sets)
        for t in samples:
            r, hits = swap_hits(R, cut_notes(t, n), item, sets)
            gate += r["gate"]
            c += r["all"]
            for d, h in enumerate(hits):
                cc[d] += all(h.values())
        out.append({"notes": n, "gate": gate, "c": c, "c_chance": cc})
    return out


def passk_bylen(a: argparse.Namespace) -> int:
    """bylen --passk: pass@1 / @8 / @16, mixed@8 and their chance level per length on the pass@k run."""
    run, bench = ROOT / (a.run or "runs/bench_v0_passk"), Path(a.bench)
    items, lengths = load_items(bench), sorted(set(a.notes))
    samples = {}
    for g in sorted(run.glob("gen_*_sample.jsonl")):
        m = GEN_RE.match(g.name)
        if not m or (a.names and m["name"] not in a.names):
            continue
        by_id = defaultdict(list)
        for line in g.open(encoding="utf-8"):
            r = json.loads(line)
            if r["eos"]:
                raise SystemExit(f"[27] {g.name}: {r['id']} ended with EOS; generate with --no-eos")
            toks = [x - LLAMA_VOCAB_SIZE for x in r["gen_ids"]]
            by_id[r["id"]].append(toks[:len(toks) - len(toks) % 3])
        samples[m["name"]] = by_id
    if not samples:
        raise SystemExit(f"[27] no generations in {run}")
    names = order_names(samples)
    ids = sorted(set.intersection(*(set(s) for s in samples.values())))
    n = min(len(samples[nm][i]) for nm in names for i in ids)
    if any(len(samples[nm][i]) != n for nm in names for i in ids):
        raise SystemExit("[27] bylen --passk needs the same number of samples for every item and name")
    sets = swap_sets(items, ids, a.swaps)
    jobs = [(str(bench), samples[nm][i], items[i], sets[i], lengths) for nm in names for i in ids]
    res = iter(run_jobs(passk_length_rows, jobs, a.jobs))
    rows = {(nm, i): {x["notes"]: x for x in next(res)} for nm in names for i in ids}
    g = min(GROUPS_OF[0], n)  # GRPO's group size (8), the k that matters for RL
    ks = sorted({1, g, n})
    summ = {"samples_per_item": n, "items": len(ids), "lengths": lengths, "models": {}, "paired": []}
    per = {}  # (name, length) -> per-item arrays
    for nm in names:
        key, label = LABELS.get(nm, (nm, nm))
        curve = []
        for L in lengths:
            xs = [rows[nm, i][L] for i in ids]
            p = {f"pass@{k}": np.array([pass_at_k(n, x["c"], k) for x in xs]) for k in ks}
            p[f"mixed@{g}"] = np.array([mixed(n, x["c"], g) for x in xs])
            p.update({f"chance@{k}": np.array([np.mean([pass_at_k(n, c, k) for c in x["c_chance"]]) for x in xs])
                      for k in ks})
            per[nm, L] = p
            curve.append({"notes": L, "gate_pass": float(np.mean([x["gate"] / n for x in xs])),
                          **{s: ci(v) for s, v in p.items()}})
        summ["models"][nm] = {"key": key, "label": label, "by_length": curve}
    for x, y in itertools.combinations(names, 2):
        diffs = []
        for L in lengths:
            d = {s: list(boot({x: per[x, L][s], y: per[y, L][s]}, x, y)) for s in (f"pass@{ks[0]}", f"pass@{g}",
                                                                                     f"mixed@{g}")}
            d[f"above_chance@{g}"] = list(boot({nm: per[nm, L][f"pass@{g}"] - per[nm, L][f"chance@{g}"]
                                                for nm in (x, y)}, x, y))
            diffs.append({"notes": L, **d})
        summ["paired"].append({"a": LABELS.get(x, (x,))[0], "b": LABELS.get(y, (y,))[0], "b_minus_a": diffs})
    summ["about"] = {"note": "as by_length.json; every sample of an item is checked against the same "
                             f"{a.swaps} same-combination constraint sets for its chance level",
                     "pass@k": "share of items with at least one of k samples meeting every constraint (unbiased "
                               f"estimator from {n} samples); mixed@{g}: a group of {g} has both a pass and a fail"}
    (run / "passk_by_length.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    stats = [f"pass@{k}" for k in ks] + [f"chance@{k}" for k in ks] + [f"mixed@{g}"]
    lines = ["\t".join(["model", "label", "notes", "items", "samples", "gate_pass"]
                       + [s + t for s in stats for t in ("", "_lo", "_hi")])]
    for nm in names:
        m = summ["models"][nm]
        for x in m["by_length"]:
            lines.append("\t".join([m["key"], m["label"], str(x["notes"]), str(len(ids)), str(n),
                                    f"{x['gate_pass']:.4f}"] + [f"{v:.4f}" for s in stats for v in x[s]]))
    (run / "passk_by_length.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    pair = summ["paired"][0] if summ["paired"] else None
    print(f"[27] pass@k by length: {len(ids)} items x {n} samples, {', '.join(names)}; in % (chance in brackets)")
    for j, L in enumerate(lengths):
        cells = []
        for nm in names:
            x = summ["models"][nm]["by_length"][j]
            cells.append(f"{nm[:4]} @1 {100 * x[f'pass@{ks[0]}'][0]:4.1f} @{g} {100 * x[f'pass@{g}'][0]:4.1f} "
                         f"({100 * x[f'chance@{g}'][0]:4.1f}) mix {100 * x[f'mixed@{g}'][0]:4.1f}")
        tail = ""
        if pair:
            d, mx = pair["b_minus_a"][j][f"pass@{g}"], pair["b_minus_a"][j][f"mixed@{g}"]
            tail = f" | @{g} {100 * d[0]:+5.1f} [{100 * d[1]:+5.1f},{100 * d[2]:+5.1f}] mix {100 * mx[0]:+5.1f}"
        print(f"{L:4d}  " + "  ".join(cells) + tail)
    ref = run / "passk_items.jsonl"
    if max(lengths) == N_NEW // 3 and ref.exists():
        old = {(r["name"], r["id"]): r for r in map(json.loads, ref.open(encoding="utf-8")) if r["view"] == ""}
        same = [sum((nm, i) in old and all(old[nm, i][f] == rows[nm, i][N_NEW // 3][f] for f in fs)
                    for nm in names for i in ids) for fs in (("gate", "c"), ("c_chance",))]
        print(f"[27] check {N_NEW // 3} notes = passk_items.jsonl (whole sample), of {len(names) * len(ids)} item rows: "
              f"gate and passes equal {same[0]}, chance counts equal {same[1]}")
    shown = run.relative_to(ROOT) if run.is_relative_to(ROOT) else run
    print(f"[27] wrote {shown}/passk_by_length.tsv, passk_by_length.json")
    return 0


# --- benchmark v2: every sample cut at a stop time (bench/v2/SPEC.md, adopted 2026-12-01) ---------------------------

STOPS = (5, 10, 15, 20, 30, 45, 60, 90)  # seconds (bench/v2/SPEC.md); 10, 20 and 30 s are quoted first
CAPTIONS = "data/sft/bench_v0_captions.jsonl"  # by_time.py's caption file, rebuilt by the captions subcommand
MIDICAPS = "data/raw/midicaps/train.json"
LOC_RE = re.compile(r'"location":\s*"(?:[^"]*/)?([^"/]+)\.midi?"')
_BY_TIME: dict = {}


def by_time_module(bench: str):
    """The teammate's bench/v0/by_time.py, once per process (run_jobs workers); it imports by_length, prompts and
    reward from its own folder. Imported, never changed, and no bytecode is written into the bench folder."""
    if bench not in _BY_TIME:
        sys.dont_write_bytecode = True
        folder = str(Path(bench) / "v0")
        if folder not in sys.path:
            sys.path.insert(0, folder)
        _BY_TIME[bench] = importlib.import_module("by_time")
    return _BY_TIME[bench]


def caption_rows(items: list[dict], midicaps: Path) -> tuple[list[dict], dict]:
    """The caption file bench/v0/by_time.py reads, rebuilt for ``items``. Its default,
    bench/oscar/captions/midicaps_test_stripped_qwen38_27b.jsonl, is in neither the branch nor our copy; by_time.py
    reads it on start, only to tell solo captions (prompts.n_pitched_instruments: at most one pitched instrument) from
    the others. One row per caption_id, sorted: {"caption_id", "stripped": the items' caption text, "instruments": the
    MIDI file's instrument_summary in MidiCaps (caption_id = the file name without .mid), [] where it has none, so that
    the instrument words of the text are counted instead}. -> (rows, counts)."""
    text: dict[str, str] = {}
    for it in items:
        c = str(it["caption_id"])
        if text.setdefault(c, it["caption"]) != it["caption"]:
            raise SystemExit(f"[27] caption_id {c} has two different captions in the items")
    meta: dict[str, dict] = {}
    with Path(midicaps).open(encoding="utf-8") as fh:
        for line in fh:
            m = LOC_RE.search(line)  # the file name, without parsing the line
            if m and m.group(1) not in text:
                continue
            r = json.loads(line)
            stem = Path(r["location"]).stem
            if stem in text:
                meta[stem] = r
    missing = sorted(set(text) - set(meta))
    if missing:
        raise SystemExit(f"[27] {len(missing)} caption ids are not in {midicaps}, e.g. {missing[0]}")
    rows = [{"caption_id": c, "stripped": text[c], "instruments": list(meta[c].get("instrument_summary") or [])}
            for c in sorted(text)]
    return rows, {"captions": len(rows), "no_instruments": sum(not r["instruments"] for r in rows),
                  "test_set": sum(bool(meta[c].get("test_set")) for c in text)}


def cmd_captions(a: argparse.Namespace) -> int:
    bench, out = Path(a.bench), ROOT / a.out
    items = list(load_items(bench).values())
    rows, n = caption_rows(items, ROOT / a.midicaps)
    sftdata.write_jsonl(out, rows)
    BT = by_time_module(str(bench))
    solo = {str(c["caption_id"]): c["n_pitched"] <= 1 for c in BT.P.load_captions(str(out))}
    groups = Counter(" / ".join(BT.line_group(it, solo[str(it["caption_id"])])) for it in items)
    print(f"[27] {n['captions']:,} captions of {len(items):,} items, all in {a.midicaps} ({n['test_set']:,} marked "
          f"test_set); {n['no_instruments']:,} without an instrument list (counted from the caption's words)")
    print("[27] items by caption and polyphony sentence: " + "; ".join(f"{g} {k:,}" for g, k in sorted(groups.items())))
    ref = bench / "v2" / "results" / "v0_main_p148.json"  # the teammate's base run on all items has the same groups
    if ref.exists():
        theirs = json.loads(ref.read_text(encoding="utf-8"))["stops"]["full"]["line_n"]
        print(f"[27] the same groups as by_time.py's in {ref.name}: "
              + ("yes" if theirs == dict(groups) else "NO, " + json.dumps(theirs)))
    shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
    print(f"[27] wrote {shown} (sha256 {sha256(out)[:12]})")
    return 0


def time_draws(items: dict[str, dict], outputs: list[dict], seed: int = 0) -> list[dict]:
    """by_time.py's chance draw, as in its main: for each output in order, one value per constraint type of its item,
    drawn by random.Random(seed) from that type's values over all items in file order (so another item's value, or
    rarely its own)."""
    rng = random.Random(seed)
    pool = defaultdict(list)
    for it in items.values():
        for f, v in it["params"].items():
            pool[f].append(v)
    return [{f: rng.choice(pool[f]) for f in items[o["id"]]["params"]} for o in outputs]


def time_rows(job: tuple) -> tuple:
    """One output at every stop (a run_jobs task): by_time.work's result as it is (the teammate's summary is built from
    it), the tokens each stop keeps, and the drum hits among them (on the note slot of every triplet).
    job = (bench, tokens, item, drawn values, stops; None = the whole sample)."""
    bench, tokens, item, shuf, stops = job
    BT = by_time_module(bench)
    res, extra = BT.work((tokens, item, shuf, stops))
    kept = [len(tokens) if s is None else BT.cut(tokens, s)[0] for s in stops]
    return res, extra, kept, [sum(x in DRUM_IDS for x in tokens[:n][2::3]) for n in kept]


def their_summary(BT, its: list[dict], both: list[tuple], labels: list[str], solo: dict[str, bool]) -> dict:
    """by_time.py's summary of one run, line for line as its main: by_length.summarize, then per stop the share ended
    by the stop, the events lost, and the single-line shares by caption and polyphony sentence."""
    d = BT.BL.summarize(its, [b[0] for b in both], labels)
    groups = [" / ".join(BT.line_group(it, solo[str(it["caption_id"])])) for it in its]
    for j, lab in enumerate(labels):
        ex = [b[1][j] for b in both]
        d[lab]["cut"] = float(np.mean([e[0] for e in ex]))
        d[lab]["lost_mean"] = float(np.mean([e[1] for e in ex]))
        d[lab]["line"] = {g: float(np.mean([e[2] for e, gg in zip(ex, groups) if gg == g]))
                          for g in sorted(set(groups))}
        d[lab]["line_n"] = {g: groups.count(g) for g in sorted(set(groups))}
    return d


def time_item(name: str, out_id: str, item: dict, solo: bool, labels: list[str], both: tuple) -> dict:
    """One output's row of bytime_items.jsonl: per stop the gate, what it saw (pitched notes, drum hits, last onset),
    all met against the prompt's values and against the drawn ones, per type [met, met against the drawn value], and
    by_time's extras (ended by the stop, events lost, single line)."""
    res, extra, kept, drums = both
    by = []
    for lab, r, e, n, dr in zip(labels, res, extra, kept, drums):
        gate, pitched, last_s, met, met_other, fam, _ = r
        by.append({"stop": lab, "tokens": n, "gate": bool(gate), "pitched": int(pitched), "drums": dr,
                   "last_s": round(float(last_s), 2), "all": bool(met), "other": bool(met_other),
                   "types": {f: [bool(v[0]), bool(v[2])] for f, v in fam.items()},
                   "cut": bool(e[0]), "lost": int(e[1]), "line": bool(e[2])})
    return {"name": name, "id": out_id, "k": item["k"], "combo": item["combo"],
            "limit": item["params"].get("polyphony", {}).get("max"), "solo": solo, "by_stop": by}


def time_summary(rows: list[dict], names: list[str], labels: list[str]) -> dict:
    """Per name and stop the v2 numbers with 95% intervals over items; then per pair of names (y - x, paired over
    their common items) the difference in all met, in the margin over chance, in the gate, per constraint type, and in
    the limit of 1 kept (items asking for at most 1 note at a time per instrument)."""
    by = {(r["name"], r["id"]): {x["stop"]: x for x in r["by_stop"]} for r in rows}
    limit = {r["id"]: r["limit"] for r in rows}
    ids = {nm: sorted(i for m, i in by if m == nm) for nm in names}

    def arr(nm, lab, f, keep):
        return np.array([float(f(by[nm, i][lab])) for i in keep])

    def met(f, k):
        return lambda x: x["types"][f][k]

    out = {"stops": labels, "models": {}, "paired": []}
    for nm in names:
        key, label = LABELS.get(nm, (nm, nm))
        curve = []
        for lab in labels:
            xs = [by[nm, i][lab] for i in ids[nm]]
            own, oth = arr(nm, lab, lambda x: x["all"], ids[nm]), arr(nm, lab, lambda x: x["other"], ids[nm])
            few = [x for x in xs if not x["gate"] and x["pitched"] < 16]
            one = arr(nm, lab, met("polyphony", 0), [i for i in ids[nm] if limit[i] == 1])
            types = {}
            for f in FAMS:
                ys = [x["types"][f] for x in xs if f in x["types"]]
                if ys:
                    types[f] = {"items": len(ys), "met": float(np.mean([y[0] for y in ys])),
                                "chance": float(np.mean([y[1] for y in ys]))}
            curve.append({"stop": lab, "all_met": ci(own), "chance": ci(oth), "above_chance": ci(own - oth),
                          "gate_pass": float(np.mean([x["gate"] for x in xs])), "gate_few_pitched": len(few) / len(xs),
                          "gate_crowded": float(np.mean([not x["gate"] and x["pitched"] >= 16 for x in xs])),
                          "few_pitched_more_drums": len([x for x in few if x["drums"] > x["pitched"]]) / len(xs),
                          "no_pitched_note": float(np.mean([x["pitched"] == 0 for x in xs])),
                          "pitched_median": float(np.median([x["pitched"] for x in xs])),
                          "last_onset_s_median": float(np.median([x["last_s"] for x in xs])),
                          "cut_by_stop": float(np.mean([x["cut"] for x in xs])),
                          "limit1_kept": ci(one) if len(one) else None, "limit1_items": len(one), "per_type": types})
        out["models"][nm] = {"key": key, "label": label, "prompts": len(ids[nm]), "by_stop": curve}
    for x, y in itertools.combinations(names, 2):
        common = sorted(set(ids[x]) & set(ids[y]))
        diffs = []
        for lab in labels:
            o = {nm: arr(nm, lab, lambda r: r["all"], common) for nm in (x, y)}
            m = {nm: o[nm] - arr(nm, lab, lambda r: r["other"], common) for nm in (x, y)}
            g = {nm: arr(nm, lab, lambda r: r["gate"], common) for nm in (x, y)}
            d = {"stop": lab, "all_met": list(boot(o, x, y)), "above_chance": list(boot(m, x, y)),
                 "gate_pass": list(boot(g, x, y)), "per_type": {}}
            for f in FAMS:
                has = [i for i in common if f in by[x, i][lab]["types"]]
                if not has:
                    continue
                t = {nm: arr(nm, lab, met(f, 0), has) for nm in (x, y)}
                tm = {nm: t[nm] - arr(nm, lab, met(f, 1), has) for nm in (x, y)}
                d["per_type"][f] = {"items": len(has), "met": list(boot(t, x, y)), "above_chance": list(boot(tm, x, y))}
            one = [i for i in common if limit[i] == 1]
            if one:
                d["limit1_kept"] = list(boot({nm: arr(nm, lab, met("polyphony", 0), one) for nm in (x, y)}, x, y))
            diffs.append(d)
        out["paired"].append({"a": LABELS.get(x, (x,))[0], "b": LABELS.get(y, (y,))[0], "prompts": len(common),
                              "b_minus_a": diffs})
    return out


def check_full_time(run: Path, rows: list[dict], names: list[str]) -> list[str]:
    """The "full" rows (the whole sample) against score's scored_<name>.jsonl, item by item: lines saying how many
    agree. (by_time's chance draw is not score's, so only the gate and the pass are compared.)"""
    out = []
    for nm in names:
        mine = {r["id"]: next(x for x in r["by_stop"] if x["stop"] == "full") for r in rows if r["name"] == nm}
        p = run / f"scored_{nm}.jsonl"
        if not p.exists():
            out.append(f"[27] check full = whole sample, {nm}: no {p.name}")
            continue
        ref = {s["id"]: s for s in map(json.loads, p.open(encoding="utf-8"))}
        same = [sum(i in ref and bool(ref[i][f]) == x[f] for i, x in mine.items()) for f in ("gate", "all")]
        out.append(f"[27] check full = whole sample, {nm}: gate {same[0]}/{len(mine)} and all met "
                   f"{same[1]}/{len(mine)} equal ({np.mean([x['all'] for x in mine.values()]):.4f} vs "
                   f"{np.mean([bool(ref[i]['all']) for i in mine if i in ref]):.4f})")
    return out


def check_teammate_base(bench: Path, summ: dict) -> list[str]:
    """Our base model (3,000 items) against the teammate's base run on all 15,000 (bench/v2/results/v0_main_p148.json):
    is their all met and chance inside our 95% interval at 10, 20, 30 s and full?"""
    ref = bench / "v2" / "results" / "v0_main_p148.json"
    if "base" not in summ["models"] or not ref.exists():
        return []
    theirs, ours = json.loads(ref.read_text(encoding="utf-8"))["stops"], summ["models"]["base"]["by_stop"]
    out = []
    for what, k, f in (("all met", "all_met", "pass"), ("chance", "chance", "pass_shuffled")):
        cells = []
        for x in ours:
            if x["stop"] in ("10", "20", "30", "full") and x["stop"] in theirs:
                t, (_, lo, hi) = theirs[x["stop"]][f], x[k]
                cells.append(f"{x['stop']} {100 * t:.1f} in [{100 * lo:.1f},{100 * hi:.1f}] "
                             + ("yes" if lo <= t <= hi else "NO"))
        out.append(f"[27] check base, {ref.stem} {what} in our interval: " + "; ".join(cells))
    return out


def cmd_bytime(a: argparse.Namespace) -> int:
    run, bench, caps = ROOT / a.run, Path(a.bench), ROOT / a.captions
    if not caps.exists():
        raise SystemExit(f"[27] no {a.captions}: run `scripts/27_bench_v0.py captions` first")
    items = load_items(bench)
    names = order_names(a.names or [p.stem[len("out_"):] for p in run.glob("out_*.jsonl")
                                    if not re.search(r"_w[\d.]+$", p.stem)])
    if not names:
        raise SystemExit(f"[27] no out_<name>.jsonl in {run}; score the run first")
    BT = by_time_module(str(bench))
    solo = {str(c["caption_id"]): c["n_pitched"] <= 1 for c in BT.P.load_captions(str(caps))}
    stops = sorted(set(a.stops))
    labels = [f"{s:g}" for s in stops] + ["full"]
    shown = run.relative_to(ROOT) if run.is_relative_to(ROOT) else run
    rows = []
    for nm in names:
        path = run / f"out_{nm}.jsonl"
        outs = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()][:a.limit]
        its = [items[o["id"]] for o in outs]
        jobs = [(str(bench), o["tokens"], it, d, [*stops, None])
                for o, it, d in zip(outs, its, time_draws(items, outs, a.seed))]
        both = run_jobs(time_rows, jobs, a.jobs)
        d = their_summary(BT, its, both, labels, solo)  # the teammate's report and json, for their compare/chart scripts
        with (run / f"{nm}_by_time.txt").open("w", encoding="utf-8") as fh:
            BT.report(d, labels, nm, len(outs), file=fh)
        (run / f"{nm}_by_time.json").write_text(json.dumps(
            {"tag": nm, "samples": len(outs), "outputs": [str(shown / path.name)], "items": "bench/v0/main.jsonl",
             "seed": a.seed, "stops": d}, indent=1) + "\n", encoding="utf-8")
        rows += [time_item(nm, o["id"], it, solo[str(it["caption_id"])], labels, b) for o, it, b in zip(outs, its, both)]
        del outs, its, jobs, both, d  # one name's samples in memory at a time (about 1.2 GB for 15,000)
    sftdata.write_jsonl(run / "bytime_items.jsonl", rows)
    summ = time_summary(rows, names, labels)
    summ["about"] = {
        "rule": "benchmark v2 (bench/v2/SPEC.md): every 2,046-token sample cut before the first event starting at or "
                "after the stop time (reward.stop_index), or kept whole if it ends first; 'full' is the whole sample "
                "(v0's rule). The cut sample is scored as a whole one by bench/v0/reward.py (16 pitched notes, at most "
                "64 events at one onset, then the prompt's checks); a sample failing the gate meets nothing",
        "chance": "bench/v0/by_time.py's: every constraint checked against one value of its type drawn from all 15,000 "
                  f"items (random.Random({a.seed}), outputs in file order)",
        "intervals": "95% percentile bootstrap over prompts (2,000 resamples, seed 0); paired by prompt for b - a",
        "limit1_kept": "polyphony met on the items asking for at most 1 note at a time per instrument",
        "captions": a.captions}
    (run / "by_time.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    cols = ("all_met", "chance", "above_chance")
    lines = ["\t".join(["model", "label", "stop", "prompts"] + [c + s for c in cols for s in ("", "_lo", "_hi")]
                       + ["gate_pass", "limit1_kept"])]
    for nm in names:
        m = summ["models"][nm]
        for x in m["by_stop"]:
            lines.append("\t".join([m["key"], m["label"], x["stop"], str(m["prompts"])]
                                   + [f"{v:.4f}" for c in cols for v in x[c]] + [f"{x['gate_pass']:.4f}",
                                   "" if x["limit1_kept"] is None else f"{x['limit1_kept'][0]:.4f}"]))
    (run / "by_time.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # the console: all met / chance / gate per name, then the first pair (by default the SFT model minus the base model)
    pair = summ["paired"][0] if summ["paired"] else None
    counts = ", ".join(f"{nm} {summ['models'][nm]['prompts']:,}" for nm in names)
    print(f"[27] by stop time: {len(rows):,} samples ({counts}); all met / chance, gate passed, in %")
    print(" stop " + " ".join(f"{LABELS.get(nm, (nm,))[0][:12]:>19s}" for nm in names)
          + (f"   {pair['b']} - {pair['a']}: all met, margin over chance" if pair else ""))
    for j, lab in enumerate(labels):
        cells = []
        for nm in names:
            x = summ["models"][nm]["by_stop"][j]
            cells.append(f"{100 * x['all_met'][0]:4.1f} /{100 * x['chance'][0]:4.1f} {100 * x['gate_pass']:5.1f}")
        tail = ""
        if pair:
            d, mg = pair["b_minus_a"][j]["all_met"], pair["b_minus_a"][j]["above_chance"]
            tail = (f"   {100 * d[0]:+5.1f} [{100 * d[1]:+5.1f},{100 * d[2]:+5.1f}]  "
                    f"{100 * mg[0]:+5.1f} [{100 * mg[1]:+5.1f},{100 * mg[2]:+5.1f}]")
        print(f"{lab:>5s} " + " ".join(f"{c:>19s}" for c in cells) + tail)
    for line in check_full_time(run, rows, names) + ([] if a.limit else check_teammate_base(bench, summ)):
        print(line)
    print(f"[27] wrote {shown}/by_time.tsv, by_time.json, bytime_items.jsonl, <name>_by_time.txt and .json")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="benchmark items -> caption-style token rows for train/generate.py")
    b.add_argument("--per-combo", type=int, default=200, help="items per constraint combination (1000 = all)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--from", dest="from_", default=None,
                   help="a built file: take its first --per-combo rows of every combination instead (no tokenizer)")
    b.add_argument("--out", default=None, help="default data/sft/bench_v0_s<per-combo>.jsonl (bench_v0_pk<N> with --from)")
    b.add_argument("--tokenizer", default=None, help="Llama 3.2 tokenizer.json (default: the HF cache)")
    b.add_argument("--bench", default=str(BENCH), help="the teammate's bench/ folder")
    s = sub.add_parser("score", help="score generations with the benchmark's own tools")
    s.add_argument("--run", default="runs/bench_v0")
    s.add_argument("--data", default="data/sft/bench_v0_s200.jsonl", help="the item rows (for --original)")
    s.add_argument("--tag", default=None, help="only generations of this data tag (e.g. benchv0s200)")
    s.add_argument("--names", nargs="+", default=None, help="only these generation names (base, sftv0r10-ep3, ...)")
    s.add_argument("--original", action="store_true", help="also score the captions' own MIDI files")
    s.add_argument("--window", type=float, default=None,
                   help="also score the first S seconds, as generated with the benchmark's --stop_s S (e.g. 15)")
    s.add_argument("--swaps", type=int, default=SWAPS, help="chance: constraint sets of this many other items")
    s.add_argument("--bench", default=str(BENCH))
    k = sub.add_parser("passk", help="pass@k from several samples per item, with its chance level")
    k.add_argument("--run", default="runs/bench_v0_passk")
    k.add_argument("--names", nargs="+", default=None, help="only these generation names")
    k.add_argument("--window", type=float, default=None, help="also the first S seconds (e.g. 15)")
    k.add_argument("--swaps", type=int, default=SWAPS, help="chance: constraint sets of this many other items")
    k.add_argument("--bench", default=str(BENCH))
    c = sub.add_parser("chance", help="the chance level of an already scored run (score does this too)")
    c.add_argument("--run", default="runs/bench_v0")
    c.add_argument("--names", nargs="+", default=None, help="only these output names (base, base_w15, ...)")
    c.add_argument("--swaps", type=int, default=SWAPS, help="constraint sets of this many other items")
    c.add_argument("--bench", default=str(BENCH))
    y = sub.add_parser("bylen", help="the teammate's by-length curve: pass rate and chance on the first N notes")
    y.add_argument("--run", default=None, help="default runs/bench_v0 (runs/bench_v0_passk with --passk)")
    y.add_argument("--names", nargs="+", default=None, help="only these names (default: every out_<name>.jsonl)")
    y.add_argument("--notes", type=int, nargs="+", default=list(NOTES), help="lengths in notes (3 tokens each)")
    y.add_argument("--passk", action="store_true", help="the pass@k run (several samples per item) instead")
    y.add_argument("--swaps", type=int, default=SWAPS, help="chance: constraint sets of this many other items")
    y.add_argument("--jobs", type=int, default=1, help="worker processes (on the Mac at most 5, under nice -n 10)")
    y.add_argument("--bench", default=str(BENCH))
    cp = sub.add_parser("captions", help="the caption file the teammate's by_time.py reads, rebuilt from MidiCaps")
    cp.add_argument("--midicaps", default=MIDICAPS, help="MidiCaps' train.json (JSON lines, all 168k files)")
    cp.add_argument("--out", default=CAPTIONS)
    cp.add_argument("--bench", default=str(BENCH))
    t = sub.add_parser("bytime", help="benchmark v2: pass rate and chance with every sample cut at each stop time")
    t.add_argument("--run", default="runs/bench_v0")
    t.add_argument("--names", nargs="+", default=None, help="only these names (default: every out_<name>.jsonl)")
    t.add_argument("--stops", type=float, nargs="+", default=list(STOPS), help="stop times in seconds")
    t.add_argument("--captions", default=CAPTIONS, help="from the captions subcommand")
    t.add_argument("--seed", type=int, default=0, help="by_time.py's chance draw")
    t.add_argument("--limit", type=int, default=None, help="only the first N outputs of every name (a check)")
    t.add_argument("--jobs", type=int, default=1, help="worker processes (on the Mac at most 4, under nice -n 10)")
    t.add_argument("--bench", default=str(BENCH))
    a = ap.parse_args(argv)
    return {"build": cmd_build, "score": cmd_score, "passk": cmd_passk, "chance": cmd_chance,
            "bylen": cmd_bylen, "captions": cmd_captions, "bytime": cmd_bytime}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
