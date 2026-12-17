#!/usr/bin/env python
"""Report on the constraint benchmark v0 (bench/v0): the original MIDI-LLM and our SFT model on the same
3,000 items, each scored by the benchmark's own checker, and pass@k with 16 samples on 300 of them. Writes an A4 PDF in
Chinese that explains the benchmark, its scoring and the results, and its charts as 200 dpi PNGs.

Reads what `scripts/27_bench_v0.py score --original --window 15` wrote to runs/bench_v0/: scored_<name>.jsonl (whole
sample, the benchmark's rule), scored_<name>_w15.jsonl (the first 15 seconds, its older rule), chance_<name>*.jsonl
(the chance level), out_<name>.jsonl (the tokens: the example notes, and the second at which notes pile up) and
paired_*.txt (the benchmark's paired bootstrap). Optional: runs/bench_v0_passk/passk_items.jsonl (--passk, from
`27_bench_v0.py passk --window 15`) for the pass@k section; from the folder that holds bench/ (--bench), the benchmark
author's run on all 15,000 items (bench/v0/results/v0_main_p148_report.txt) and the early pilot (bench/RESULTS.md).
A missing optional input leaves its sentences out. The page layout (class Doc) and the drawing helpers are
scripts/26_sft_summary.py's; pass@k and the bootstrap are 27_bench_v0.py's.

The text uses no internal names: 原模型 = base, SFT 模型 = sft_v0 (run sftv0r10-ep3), 真实乐曲 = original, 全过 = pass@1,
碰运气 = the chance level of 27_bench_v0.py chance (the whole constraint sets of 16 other items of the same
combination; not the benchmark's shuffled baseline, which draws each value from all items), 前 15 秒 = the _w15 view.
Statements the numbers could stop supporting are checked, and the script stops if one no longer holds.

  docs/bench_v0/bench_v0_report.pdf
  docs/bench_v0/fig1_all_pass.png   all constraints met, by the number of constraints, both rules, with the chance level
  docs/bench_v0/fig2_combos.png     all constraints met, for each of the 15 combinations, both rules
  docs/bench_v0/fig3_reach.png      whole sample: why the SFT model fails the format gate more often
  docs/bench_v0/fig4_passk.png      pass@k for k = 1..16, both rules, with the chance level (with --passk data, as 5-7)
  docs/bench_v0/fig5_passk_groups.png   pass@16 by the number of constraints, with the chance level
  docs/bench_v0/fig6_passk_types.png    pass@16 of each constraint type alone, with the chance level
  docs/bench_v0/fig7_passk_combos.png   pass@16 for each of the 15 combinations, with the chance level

  python scripts/28_bench_v0_report.py          # default --out docs/bench_v0
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import json
import logging
import re
import statistics
import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("sft_summary", ROOT / "scripts" / "26_sft_summary.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)  # the SFT summary: page layout, drawing helpers, fonts and colours
Doc, axes_in, text_in, legend_in, tidy = S.Doc, S.axes_in, S.text_in, S.legend_in, S.tidy
PAGE, INK, INK2, MUTED, SEMI = S.PAGE, S.INK, S.INK2, S.MUTED, S.SEMI
_spec = importlib.util.spec_from_file_location("bench_v0", ROOT / "scripts" / "27_bench_v0.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)  # the benchmark runner: pass@k, the mixed-group share and the paired bootstrap

RUNS = {"base": "base", "sft": "sftv0r10-ep3", "orig": "original"}  # run names in runs/bench_v0
MODELS = (("base", "原模型", S.SEP), ("sft", "SFT 模型", S.SFT))  # orange and blue, as in the earlier bench charts
VIEWS = (("", "整段", "基准现在的规则"), ("_w15", "前 15 秒", "基准以前的规则"))
FAMS = (("key", "调"), ("range", "音域"), ("polyphony", "同时发声数"), ("intervals", "禁用音程"))
SHORT = {"key": "调", "range": "音域", "polyphony": "发声数", "intervals": "音程"}
MIN_NOTES, MAX_ONSET_EVENTS = 16, 64  # bench/v0/reward.py
CEIL_S = 99.0  # AMT onsets end at 99.99 s
EDGES = (16, 40, 60, 80, 100, 125, 150, 200, 250, 300, 400, 10**6)  # note-count bins of the matched comparison
TITLE = "约束基准 v0：原模型和 SFT 模型的对比"
H_ALL, H_COMBOS, H_REACH, H_PASSK = 5.0, 6.3, 6.2, 5.3  # chart heights in inches; the width is the text width
GROUP = B.GROUPS_OF[0]  # samples per item in one step of the benchmark author's RL (GRPO)
PAIRED = re.compile(r"^(.+?)\s+A [\d.]+\s+B [\d.]+\s+B-A ([+\-][\d.]+) \[([+\-][\d.]+), ([+\-][\d.]+)\]\s+n=\d+$")
PCT = FuncFormatter(lambda v, _: f"{v:.0f}%")
logging.getLogger("fontTools").setLevel(logging.ERROR)  # quiet the font subsetter's notes while the PDF is written


# --------------------------------------------------------------------------- reading

def crowd_seconds(out_path: Path, scored: list[dict]) -> list[float]:
    """Per scored row (same order as the outputs), the onset in seconds of its most crowded onset tick, counted as
    reward.max_onset_events counts (every valid triplet, REST included)."""
    res = []
    with out_path.open(encoding="utf-8") as fh:
        for s, line in zip(scored, fh, strict=True):
            o = json.loads(line)
            if o["id"] != s["id"]:
                raise SystemExit(f"[28] {out_path.name} and its scored file are in different orders")
            toks, counts, i = o["tokens"], {}, 0
            while i + 3 <= len(toks):
                t, d, nt = toks[i:i + 3]
                if 0 <= t < 10_000 <= d < 11_000 <= nt <= 27_512:
                    counts[t] = counts.get(t, 0) + 1
                    i += 3
                else:
                    i += 1
            res.append(max(counts, key=counts.get) / 100 if counts else 0.0)
    return res


def notes_of(out_path: Path, rid: str) -> list[tuple[float, int, bool]]:
    """(onset in seconds, pitch, is drum) of every note in one output, walked as crowd_seconds walks it; REST is
    padding, not a note, and is left out."""
    with out_path.open(encoding="utf-8") as fh:
        for line in fh:
            o = json.loads(line)
            if o["id"] != rid:
                continue
            toks, res, i = o["tokens"], [], 0
            while i + 3 <= len(toks):
                t, d, nt = toks[i:i + 3]
                if 0 <= t < 10_000 <= d < 11_000 <= nt <= 27_512:
                    if nt < 27_512:
                        res.append((t / 100, (nt - 11_000) % 128, nt >= 11_000 + 128 * 128))
                    i += 3
                else:
                    i += 1
            return res
    raise SystemExit(f"[28] {rid} is not in {out_path.name}")


def cause(s: dict, crowd_s: float) -> str | None:
    """Why a sample failed the gate, in the order bench/v0/analyze_main.py counts the causes."""
    if s["gate"]:
        return None
    if s["n_notes"] < MIN_NOTES:
        return "few"
    if s["max_onset_events"] > MAX_ONSET_EVENTS:
        return "ceiling" if crowd_s >= CEIL_S else "crowd"
    return "reach"  # a windowed view only: no onset at 12 s or later


def middle(rows: list, key) -> object:
    """The middle row by key (ties broken by the key itself, so the pick is fixed)."""
    xs = sorted(rows, key=key)
    return xs[len(xs) // 2]


def paired(path: Path) -> dict[str, tuple[float, float, float]]:
    """The benchmark's paired comparison (its cmp_runs.py): B − A and its 95% interval, in points, per line."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        m = PAIRED.match(line.strip())
        if m:
            out[m.group(1)] = tuple(100 * float(m.group(i)) for i in (2, 3, 4))
    return out


def author_run(bench: Path) -> dict | None:
    """The benchmark author's run of the original model on all items (its report's ALL line)."""
    p = bench / "bench/v0/results/v0_main_p148_report.txt"
    if not p.exists():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if f[:1] == ["ALL"]:
            return {"items": int(f[1]), "gate": 100 * float(f[2]), "all": 100 * float(f[4])}
    return None


def pilot(bench: Path) -> dict | None:
    """The early pilot's single-constraint table (bench/RESULTS.md): caption-style pass rate and chance, in %."""
    p = bench / "bench/RESULTS.md"
    if not p.exists():
        return None
    m = re.search(r"## Single-constraint pass rate \(per sample, n = (\d+) each\)(.*?)\n## ",
                  p.read_text(encoding="utf-8"), re.S)
    if not m:
        return None
    out = {"n": int(m.group(1))}
    for fam in ("key", "range"):
        r = re.search(rf"^\| {fam} \| \**([\d.]+)\** \| [\d.]+ \| ([\d.]+) \|", m.group(2), re.M)
        if not r:
            return None
        out[fam] = (100 * float(r.group(1)), 100 * float(r.group(2)))
    return out


def load(run: Path, bench: Path, passk: Path | None = None) -> dict:
    R = {"run": run, "rows": {}, "paired": {}, "crowd": {}}
    for src, name in RUNS.items():
        for sfx, _, _ in VIEWS:
            p, q = run / f"scored_{name}{sfx}.jsonl", run / f"chance_{name}{sfx}.jsonl"
            if not p.exists():
                raise SystemExit(f"[28] {p} is missing; run scripts/27_bench_v0.py score --original --window 15")
            if not q.exists():
                raise SystemExit(f"[28] {q} is missing; run scripts/27_bench_v0.py chance")
            rows = [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]
            ch = {c["id"]: c for c in map(json.loads, q.open(encoding="utf-8"))}
            if sorted(ch) != sorted(s["id"] for s in rows):
                raise SystemExit(f"[28] {q.name} and {p.name} have different items; rerun scripts/27_bench_v0.py chance")
            for s in rows:  # the chance level of this sample: shares of the swapped constraint sets it meets
                s["chance"], s["chance_types"] = ch[s["id"]]["all"], ch[s["id"]]["types"]
            R["rows"][src, sfx] = rows
    for sfx, _, _ in VIEWS:
        p = run / f"paired_{RUNS['base']}{sfx}_vs_{RUNS['sft']}{sfx}.txt"
        if not p.exists():
            raise SystemExit(f"[28] {p} is missing; run scripts/27_bench_v0.py score --original --window 15")
        R["paired"][sfx] = paired(p)
    for m, _, _ in MODELS:
        R["crowd"][m] = crowd_seconds(run / f"out_{RUNS[m]}.jsonl", R["rows"][m, ""])
    R["author"], R["pilot"] = author_run(bench), pilot(bench)
    p = passk / "passk_items.jsonl" if passk else None
    R["passk"] = [json.loads(line) for line in p.open(encoding="utf-8")] if p and p.exists() else None
    return R


# --------------------------------------------------------------------------- numbers

def pct(xs) -> float:
    """Mean in %, of truth values or of shares in [0, 1] (a sample's chance level)."""
    xs = [float(x) for x in xs]
    return 100 * sum(xs) / len(xs)


def by_k(R: dict, sfx: str) -> list[dict]:
    """All constraints met: every item, then by the number of constraints; with the chance level and the paired
    difference (SFT minus original model, points, 95% interval)."""
    out = []
    for k in (None, 1, 2, 3, 4):
        rows = {m: [s for s in R["rows"][m, sfx] if k is None or s["k"] == k] for m, _, _ in MODELS}
        d, lo, hi = R["paired"][sfx]["pass@1 (all constraints)" if k is None else f"pass@1, {k} constraint(s)"]
        out.append({"label": "全部" if k is None else f"{k} 条约束", "k": k, "n": len(rows["base"]),
                    "base": pct(s["all"] for s in rows["base"]), "sft": pct(s["all"] for s in rows["sft"]),
                    "cb": pct(s["chance"] for s in rows["base"]), "cs": pct(s["chance"] for s in rows["sft"]),
                    "d": d, "lo": lo, "hi": hi})
    return out


def combos(R: dict, sfx: str) -> list[dict]:
    """All constraints met, per combination (1 constraint first, in the order of FAMS)."""
    out = []
    for c in combo_order({s["combo"] for s in R["rows"]["base", sfx]}):
        rows = {m: [s for s in R["rows"][m, sfx] if s["combo"] == c] for m, _, _ in MODELS}
        out.append({"combo": c, "k": c.count("+") + 1, "n": len(rows["base"]),
                    **{m: pct(s["all"] for s in rows[m]) for m in rows},
                    **{f"gate_{m}": pct(not s["gate"] for s in rows[m]) for m in rows}})
    return out


def combo_label(c: str) -> str:
    parts = c.split("+")
    return "四条都有" if len(parts) == len(FAMS) else " + ".join(SHORT[p] for p in parts)


def per_type(R: dict, sfx: str) -> dict:
    """Per constraint type and model: (met, chance level, samples), over gate-passing samples of items with it."""
    out = {}
    for fam, _ in FAMS:
        for m, _, _ in MODELS:
            xs = [s for s in R["rows"][m, sfx] if s["gate"] and fam in s["checks"]]
            out[fam, m] = (pct(s["checks"][fam][0] for s in xs), pct(s["chance_types"][fam] for s in xs), len(xs))
    return out


def matched(R: dict, sfx: str) -> tuple[float, float]:
    """SFT minus original model in points, all constraints met, between gate-passing samples with a similar number
    of notes: per note-count bin (each model at least 20 samples), weighted n_a·n_b/(n_a+n_b). For the items' own
    constraints, then for the chance level."""
    out = []
    for val in (lambda s: s["all"], lambda s: s["chance"]):
        num = den = 0.0
        for lo, hi in zip(EDGES, EDGES[1:]):
            a, b = ([float(val(s)) for s in R["rows"][m, sfx] if s["gate"] and lo <= s["n_notes"] < hi]
                    for m in ("base", "sft"))
            if len(a) < 20 or len(b) < 20:
                continue
            w = len(a) * len(b) / (len(a) + len(b))
            num += w * (sum(b) / len(b) - sum(a) / len(a))
            den += w
        out.append(100 * num / den)
    return out[0], out[1]


def stats(R: dict) -> dict:
    rows, views = R["rows"], [sfx for sfx, _, _ in VIEWS]
    T = {"K": {v: by_k(R, v) for v in views}, "C": {v: combos(R, v) for v in views},
         "P": {v: per_type(R, v) for v in views}, "n": len(rows["base", ""])}
    T["gate"] = {(m, v): pct(not s["gate"] for s in rows[m, v]) for m in RUNS for v in views}
    T["all"] = {(m, v): pct(s["all"] for s in rows[m, v]) for m in RUNS for v in views}
    T["chance"] = {(m, v): pct(s["chance"] for s in rows[m, v]) for m in RUNS for v in views}
    T["reach"] = {m: pct(s["last_onset_s"] >= CEIL_S for s in rows[m, ""]) for m in RUNS}
    T["last"] = {m: statistics.median(s["last_onset_s"] for s in rows[m, ""]) for m in RUNS}
    T["notes15"] = {m: statistics.median(s["n_notes"] for s in rows[m, "_w15"]) for m in RUNS}
    T["cause"] = {m: Counter(cause(s, c) for s, c in zip(rows[m, ""], R["crowd"][m])) for m, _, _ in MODELS}
    T["cause"] = {m: {k: 100 * c[k] / T["n"] for k in ("ceiling", "crowd", "few")} for m, c in T["cause"].items()}
    T["matched"] = matched(R, "_w15")
    T["items_per_type"] = {f: sum(f in s["checks"] for s in rows["base", ""]) for f, _ in FAMS}
    return T


def combo_order(names) -> list[str]:
    """Combinations by their number of constraints, then in the order of FAMS."""
    order = [f for f, _ in FAMS]
    return sorted(names, key=lambda c: (c.count("+"), [order.index(p) for p in c.split("+")]))


def passk_stats(rows: list[dict]) -> dict:
    """From passk_items.jsonl, in %. All items: per (model, view) pass@k for k in KS and its chance level, the share of
    items with no pass in n samples, and the share whose group of GROUP samples has both a pass and a fail; per
    (model, view, k) for k = 1 and n the excess over chance, per (view, k) SFT minus original model and the
    difference of the two excesses, each with its paired 95% interval over items.
    Breakdowns, per view, as in section 3: "groups" by the number of constraints (all items first), "types" (the items
    with a constraint type, that constraint alone; not met when the gate fails), "combos" (each combination). Each
    entry has pass@n ("base", "sft"), its chance ("cb", "cs"), the same at k = 1 (suffix 1), the paired difference at
    n ("d", "lo", "hi") and each model's excess over chance at n ("above_base", "above_sft")."""
    n = rows[0]["n"]
    if n < GROUP:
        raise SystemExit(f"[28] passk_items.jsonl has {n} samples per item; the pass@k section needs at least {GROUP}")
    ks = [k for k in B.KS if k <= n]
    by = {(m, v): sorted((r for r in rows if r["name"] == RUNS[m] and r["view"] == v), key=lambda r: r["id"])
          for m, _, _ in MODELS for v, _, _ in VIEWS}

    def own(rs, k, f=None):  # all constraints met, or (f) that one
        return np.array([B.pass_at_k(r["n"], r["c"] if f is None else r["c_types"][f], k) for r in rs])

    def luck(rs, k, f=None):
        return np.array([np.mean([B.pass_at_k(r["n"], x if f is None else x[f], k)
                                  for x in (r["c_chance"] if f is None else r["c_chance_types"])]) for r in rs])

    def boot(x, y):  # mean(y - x) over the items with its interval, in points
        return tuple(100 * v for v in B.boot({"x": x, "y": y}, "x", "y"))

    def part(v, keep, f=None) -> dict | None:  # both models on the items keep() selects
        b, s = ([r for r in by[m, v] if keep(r)] for m in ("base", "sft"))
        if not b:
            return None
        g = {"n": len(b)}
        for m, c, rs in (("base", "cb", b), ("sft", "cs", s)):
            g[m], g[m + "1"] = 100 * own(rs, n, f).mean(), 100 * own(rs, 1, f).mean()
            g[c], g[c + "1"] = 100 * luck(rs, n, f).mean(), 100 * luck(rs, 1, f).mean()
            g["above_" + m] = boot(luck(rs, n, f), own(rs, n, f))
        g["d"], g["lo"], g["hi"] = boot(own(b, n, f), own(s, n, f))
        return g

    P = {"n": n, "ks": ks, "items": len(by["base", ""]), "curve": {}, "chance": {}, "zero": {}, "mixed": {},
         "above": {}, "diff": {}, "dd": {}, "mixed_d": {}, "groups": {}, "types": {}, "combos": {}}
    for (m, v), rs in by.items():
        if not rs or any(r["n"] != n for r in rs):
            raise SystemExit(f"[28] passk_items.jsonl: no rows, or not {n} samples each, for {RUNS[m]}{v}")
        P["curve"][m, v] = [100 * own(rs, k).mean() for k in ks]
        P["chance"][m, v] = [100 * luck(rs, k).mean() for k in ks]
        P["zero"][m, v] = pct(r["c"] == 0 for r in rs)
        P["mixed"][m, v] = pct(B.mixed(r["n"], r["c"], GROUP) for r in rs)
        for k in (1, n):
            P["above"][m, v, k] = boot(luck(rs, k), own(rs, k))
    for v, _, _ in VIEWS:
        b, s = by["base", v], by["sft", v]
        if [r["id"] for r in b] != [r["id"] for r in s]:
            raise SystemExit("[28] passk_items.jsonl: the two models have different items")
        for k in (1, n):
            P["diff"][v, k] = boot(own(b, k), own(s, k))
            P["dd"][v, k] = boot(own(b, k) - luck(b, k), own(s, k) - luck(s, k))
        P["mixed_d"][v] = boot(*(np.array([B.mixed(r["n"], r["c"], GROUP) for r in rs]) for rs in (b, s)))
        groups = [("全部", None)] + [(f"{k} 条约束", k) for k in range(1, len(FAMS) + 1)]
        P["groups"][v] = [dict(g, label=lab, k=k) for lab, k in groups
                          if (g := part(v, lambda r, k=k: k is None or r["k"] == k))]
        P["types"][v] = [dict(g, label=flab, fam=f) for f, flab in FAMS
                         if (g := part(v, lambda r, f=f: f in r["c_types"], f))]
        P["combos"][v] = {c: dict(part(v, lambda r, c=c: r["combo"] == c), combo=c, k=c.count("+") + 1)
                          for c in combo_order({r["combo"] for r in b})}
    return P


# --------------------------------------------------------------------------- the charts
# Each draws into rect = (left, top, width, height) in inches of fig, its title included, so the same function makes
# the PDF's figure and the stand-alone PNG.

def pk(R: dict) -> dict:
    """passk_stats of the pass@k rows, computed once."""
    if "pk" not in R:
        R["pk"] = passk_stats(R["passk"])
    return R["pk"]


def draw_all_pass(fig, rect, R):
    grouped_bars(fig, rect, "图 1　一道题的约束全部做到的比例，按约束条数分组", {sfx: by_k(R, sfx) for sfx, _, _ in VIEWS},
                 "碰运气：同一段音乐，换成同组合别的题的约束")


def draw_passk_groups(fig, rect, R):
    P = pk(R)
    grouped_bars(fig, rect, f"图 5　每道题写 {P['n']} 段，至少一段全过的题占多少，按约束条数分组", P["groups"],
                 f"碰运气（同样写 {P['n']} 段）")


def draw_passk_types(fig, rect, R):
    P = pk(R)
    grouped_bars(fig, rect, f"图 6　每道题写 {P['n']} 段，至少一段做到这条约束的题占多少，按约束种类", P["types"],
                 f"碰运气（同样写 {P['n']} 段）")


def draw_passk_combos(fig, rect, R):
    P = pk(R)
    combo_bars(fig, rect, f"图 7　15 种组合逐个看：每道题写 {P['n']} 段，至少一段全过的题占多少", P["combos"],
               f"碰运气（同样写 {P['n']} 段）")


def grouped_bars(fig, rect, title: str, data: dict, chance_label: str):
    """Two rows, one per rule: per group a bar for each model, with a black tick at its chance level.
    data = {view: [{"label", "n", "base", "sft", "cb", "cs"}, ...]}."""
    left, top, width, _ = rect
    text_in(fig, left, top, title, 10.5, INK, SEMI)
    legend_in(fig, left, top + 0.32, [Patch(facecolor=c, label=lab) for _, lab, c in MODELS]
              + [Line2D([], [], color=INK, lw=1.8, label=chance_label)])
    ymax = max(g[m] for gs in data.values() for g in gs for m in ("base", "sft", "cb", "cs")) * 1.2
    lab, bw = 0.5, 0.36
    for r, (sfx, vname, vnote) in enumerate(VIEWS):
        y0 = top + 0.8 + r * 2.1
        text_in(fig, left, y0, f"{vname}（{vnote}）", 9, INK, SEMI)
        ax = axes_in(fig, left + lab, y0 + 0.3, width - lab, 1.33)
        tidy(ax, "y")
        for i, g in enumerate(data[sfx]):
            for j, (m, ck) in enumerate((("base", "cb"), ("sft", "cs"))):
                x, v, c = i + (j - 0.5) * bw, g[m], g[ck]
                ax.bar(x, v, width=bw, color=MODELS[j][2], edgecolor=PAGE, linewidth=1.0, zorder=2)
                ax.plot([x - bw / 2, x + bw / 2], [c, c], color=INK, lw=1.6, solid_capstyle="butt", zorder=3)
                ax.text(x, max(v, c) + ymax * 0.025, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.8, color=INK)
        ax.set_xticks(range(len(data[sfx])))
        ax.set_xticklabels([f"{g['label']}\n{g['n']:,} 题" for g in data[sfx]], fontsize=8, color=INK,
                           linespacing=1.35)
        ax.set_xlim(-0.6, len(data[sfx]) - 0.4)
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_formatter(PCT)
        ax.yaxis.set_major_locator(MaxNLocator(4))


def draw_combos(fig, rect, R):
    combo_bars(fig, rect, "图 2　15 种约束组合逐个看：所有约束全部做到的比例",
               {sfx: {c["combo"]: c for c in combos(R, sfx)} for sfx, _, _ in VIEWS})


def combo_bars(fig, rect, title: str, data: dict, chance_label: str | None = None):
    """The combinations in two panels, one per rule, a bar per model; with chance_label, a black tick at each bar's
    chance level. data = {view: {combination: {"k", "base", "sft"[, "cb", "cs"]}}}, in display order."""
    left, top, width, height = rect
    text_in(fig, left, top, title, 10.5, INK, SEMI)
    legend_in(fig, left, top + 0.32, [Patch(facecolor=c, label=lab) for _, lab, c in MODELS]
              + ([Line2D([], [], color=INK, lw=1.8, label=chance_label)] if chance_label else []))
    keys = (("base", "cb"), ("sft", "cs"))
    rows, y = [], 0.0  # (y, combination or None, k): a heading per number of constraints, then its combinations
    for k in range(1, len(FAMS) + 1):
        rows.append((y, None, k))
        y += 0.9
        for c in (c for c in data[""] if data[""][c]["k"] == k):
            rows.append((y, c, k))
            y += 1.0
        y += 0.35
    head, lab, gap = 0.95, 1.45, 0.35
    pw = (width - lab - gap) / 2
    shown = [m for pair in keys for m in pair[:2 if chance_label else 1]]
    xmax = max(c[m] for d in data.values() for c in d.values() for m in shown) * 1.3
    axes = []
    for j, (sfx, vname, vnote) in enumerate(VIEWS):
        x0 = left + lab + j * (pw + gap)
        text_in(fig, x0, top + head - 0.3, f"{vname}（{vnote}）", 9, INK, SEMI)
        ax = axes_in(fig, x0, top + head, pw, height - head - 0.3)
        tidy(ax, "x")
        for yy, c, _ in rows:
            if c is None:
                continue
            for s, ((m, ck), (_, _, color)) in enumerate(zip(keys, MODELS)):
                yb, v = yy + (s - 0.5) * 0.4, data[sfx][c][m]
                ax.barh(yb, v, height=0.38, color=color, linewidth=0, zorder=2)
                end = v
                if chance_label:
                    ch = data[sfx][c][ck]
                    ax.plot([ch, ch], [yb - 0.19, yb + 0.19], color=INK, lw=1.3, solid_capstyle="butt", zorder=3)
                    end = max(v, ch)
                ax.text(end + xmax * 0.012, yb, f"{v:.1f}%", ha="left", va="center", fontsize=6.3, color=INK)
        ax.set_ylim(y - 0.55, -0.75)
        ax.set_yticks([])
        ax.set_xlim(0, xmax)
        ax.set_xticks([t for t in MaxNLocator(4).tick_values(0, min(xmax, 100)) if 0 <= t <= min(xmax, 100)])
        ax.xaxis.set_major_formatter(PCT)
        axes.append(ax)
    tr = axes[0].get_yaxis_transform()
    for yy, c, k in rows:
        if c is None:
            axes[0].annotate(f"{k} 条约束", (0, yy), xycoords=tr, xytext=(-lab * 72, 0), textcoords="offset points",
                             ha="left", va="center", fontsize=8, color=INK2, fontweight=SEMI)
        else:
            axes[0].annotate(combo_label(c), (0, yy), xycoords=tr, xytext=(-8, 0), textcoords="offset points",
                             ha="right", va="center", fontsize=8, color=INK)


def draw_reach(fig, rect, R):
    left, top, width, _ = rect
    text_in(fig, left, top, "图 3　整段规则下的时间上限和格式门槛", 10.5, INK, SEMI)
    legend_in(fig, left, top + 0.32, [Patch(facecolor=c, label=lab) for _, lab, c in MODELS])
    text_in(fig, left, top + 0.75, "例子：每个点是一个音，横轴是时间，纵轴是音高", 9, INK, SEMI)
    lab, ra, agap = 0.45, 0.95, 0.45
    picks = {}
    for m, _, _ in MODELS:
        rows = R["rows"][m, ""]
        if m == "base":  # a typical sample: the middle one by length, among those that pass the gate
            s = middle([s for s in rows if s["gate"]], lambda s: (s["last_onset_s"], s["id"]))
        else:  # a sample that ran into the time limit: the middle one by the size of its pile
            s = middle([s for s, c in zip(rows, R["crowd"][m]) if cause(s, c) == "ceiling"],
                       lambda s: (s["max_onset_events"], s["id"]))
        picks[m] = (s, notes_of(R["run"] / f"out_{RUNS[m]}.jsonl", s["id"]))
    pitches = [p for _, ns in picks.values() for _, p, drum in ns if not drum]
    lo, hi = min(pitches) - 4, max(pitches) + 4
    y = top + 1.32
    for r, (m, _, color) in enumerate(MODELS):
        s, ns = picks[m]
        ax = axes_in(fig, left + lab, y, width - lab, ra)
        tidy(ax, None)
        pitched = [(t, p) for t, p, drum in ns if not drum]
        ax.scatter([t for t, _ in pitched], [p for _, p in pitched], s=2.5, color=color, linewidths=0)
        ax.axvline(99.99, color=MUTED, lw=0.8, ls=(0, (2, 2)))
        on = Counter(t for t, _, _ in ns)
        t_pile, n_pile = max(on.items(), key=lambda kv: (kv[1], kv[0]))
        if m == "base":
            what = f"原模型的一个典型样本：{s['last_onset_s']:.0f} 秒就写完了，碰不到时间上限"
        else:
            what = f"SFT 模型写到上限的一个样本：写到 99 秒还没写完，剩下的 {n_pile} 个音全挤在了 {t_pile:.2f} 秒这一刻"
            pile = [p for t, p, drum in ns if t == t_pile and not drum]
            ax.annotate(f"这一刻同时开始 {n_pile} 个音（只有 {len(set(pile))} 种音高，点都叠在一起）\n"
                        "一个时刻超过 64 个，就算格式不合格", (t_pile, statistics.median(pile) if pile else hi - 6),
                        xytext=(88, lo + 2), textcoords="data", ha="right", va="bottom", fontsize=7.3, color=INK,
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, shrinkA=2, shrinkB=3))
        text_in(fig, left + lab, y - 0.05, what, 8, INK, va="bottom")
        if r == 0:
            ax.text(99.99, 1.02, "时间上限 99.99 秒", transform=ax.get_xaxis_transform(), ha="right", va="bottom",
                    fontsize=7, color=MUTED)
        ax.set_xlim(0, 102)
        ax.set_ylim(lo, hi)
        cs = [p for p in range(12, 128, 12) if lo < p < hi]
        ax.set_yticks(cs, [f"C{p // 12 - 1}" for p in cs])
        last = r == len(MODELS) - 1
        ax.set_xticks(range(0, 101, 20), [f"{v} 秒" if v == 100 else str(v) for v in range(0, 101, 20)] if last
                      else [""] * 6)
        y += ra + agap
    y += 0.05
    reach = {m: pct(s["last_onset_s"] >= CEIL_S for s in R["rows"][m, ""]) for m, _, _ in MODELS}
    fails = {m: (pct(not s["gate"] for s in R["rows"][m, ""]),
                 pct(cause(s, c) == "ceiling" for s, c in zip(R["rows"][m, ""], R["crowd"][m])))
             for m, _, _ in MODELS}
    for j, title in enumerate(("682 个音写到时间上限的样本比例", "没过格式门槛的样本比例（深色：因为写到了时间上限）")):
        text_in(fig, left, y, title, 9, INK, SEMI)
        ax = axes_in(fig, left + 0.85, y + 0.3, 2.6, 0.55)
        tidy(ax, None)
        for i, (m, _, color) in enumerate(MODELS):
            if j == 0:
                ax.barh(i, reach[m], height=0.62, color=color, linewidth=0)
                ax.text(reach[m], i, f"  {reach[m]:.0f}%", ha="left", va="center", fontsize=8, color=INK)
            else:
                total, ceil = fails[m]
                ax.barh(i, total, height=0.62, color=color, alpha=0.35, linewidth=0)
                ax.barh(i, ceil, height=0.62, color=color, linewidth=0)
                ax.text(total, i, f"  共 {total:.1f}%，其中 {ceil:.1f}% 是写到了上限", ha="left", va="center",
                        fontsize=8, color=INK)
        ax.set_yticks(range(len(MODELS)), [lab_ for _, lab_, _ in MODELS])
        ax.tick_params(axis="y", labelsize=8.5, labelcolor=INK)
        ax.set_ylim(len(MODELS) - 0.4, -0.6)
        ax.set_xlim(0, max(reach.values() if j == 0 else (t for t, _ in fails.values())) * 1.25)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        y += 1.1


def spread(ys: list[float], gap: float, lo: float, hi: float) -> list[float]:
    """Label heights as near ys as possible, at least gap apart, within [lo, hi], in the order of ys."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pos, prev = list(ys), lo - gap
    for i in order:
        pos[i] = prev = max(ys[i], prev + gap)
    nxt = hi + gap
    for i in reversed(order):  # pushed past the top: move the stack down
        pos[i] = nxt = min(pos[i], nxt - gap)
    return pos


def draw_passk(fig, rect, R):
    left, top, width, _ = rect
    P = pk(R)
    text_in(fig, left, top, f"图 4　每道题写 k 段，至少一段全过的题占多少（{P['items']} 道题）", 10.5, INK, SEMI)
    legend_in(fig, left, top + 0.32, [Patch(facecolor=c, label=lab) for _, lab, c in MODELS]
              + [Line2D([], [], color=INK2, lw=1.8, marker="o", ms=4, label="实线：按自己题目的约束"),
                 Line2D([], [], color=INK2, lw=1.3, ls=(0, (3, 2)), label="虚线：碰运气")])
    ks, xs = P["ks"], list(range(len(P["ks"])))
    ymax = max(max(P[w][m, v]) for w in ("curve", "chance") for m, _, _ in MODELS for v, _, _ in VIEWS) * 1.12
    lab, ra, labw = 0.5, 1.45, 1.55  # room for the y labels, panel height, room for the end labels
    for r, (v, vname, vnote) in enumerate(VIEWS):
        y0 = top + 0.8 + r * (ra + 0.85)
        text_in(fig, left, y0, f"{vname}（{vnote}）", 9, INK, SEMI)
        ax = axes_in(fig, left + lab, y0 + 0.3, width - lab - labw, ra)
        tidy(ax, "y")
        ends, labels = [], []
        for m, mlab, color in MODELS:
            ax.plot(xs, P["chance"][m, v], color=color, lw=1.3, ls=(0, (3, 2)), zorder=2)
            ax.plot(xs, P["curve"][m, v], color=color, lw=1.8, marker="o", ms=4.5, mec=PAGE, mew=0.8, zorder=3)
            ends += [P["curve"][m, v][-1], P["chance"][m, v][-1]]
            labels += [(f"{mlab} {P['curve'][m, v][-1]:.1f}%", INK), (f"{mlab}碰运气 {P['chance'][m, v][-1]:.1f}%", INK2)]
        for y, yl, (txt, ink) in zip(ends, spread(ends, ymax * 0.095, ymax * 0.04, ymax * 0.96), labels):
            ax.annotate(txt, (xs[-1], y), xytext=(xs[-1] + 0.35, yl), textcoords="data", ha="left", va="center",
                        fontsize=7.6, color=ink, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=4))
        ax.set_xticks(xs, [str(k) for k in ks])
        ax.tick_params(axis="x", labelsize=8.5, labelcolor=INK)
        ax.set_xlim(-0.25, xs[-1] + 0.25)
        ax.set_ylim(0, ymax)
        ax.yaxis.set_major_formatter(PCT)
        ax.yaxis.set_major_locator(MaxNLocator(4))
        if r == len(VIEWS) - 1:
            ax.set_xlabel("每道题写几段（k）", fontsize=8, color=INK2, labelpad=3)


# --------------------------------------------------------------------------- the PDF

def f1(x: float) -> str:
    return f"{x:.1f}%"


def sg(x: float) -> str:
    """A difference in points: signed, true minus sign."""
    return "0.0" if abs(x) < 0.05 else f"{x:+.1f}".replace("-", "−")


def check(ok: bool, what: str):
    """The text states these; stop if the numbers no longer agree."""
    if not ok:
        raise SystemExit(f"[28] the text says {what!r}, but the numbers no longer do; reword build()")


def build(doc: Doc, R: dict, T: dict):
    K, C, P, G, A, CH = T["K"], T["C"], T["P"], T["gate"], T["all"], T["chance"]
    n, cz, au, pl = T["n"], T["cause"], R["author"], R["pilot"]
    k0, k15 = K[""][0], K["_w15"][0]
    above = {(m, v): round(A[m, v], 1) - round(CH[m, v], 1) for m in RUNS for v, _, _ in VIEWS}  # as the shown numbers
    n15 = T["notes15"]
    mr, ms = T["matched"]
    keyr = [P[v]["key", m][0] / P[v]["key", m][1] for v, _, _ in VIEWS for m, _, _ in MODELS]
    other = [P[v][f, m][0] - P[v][f, m][1] for v, _, _ in VIEWS for f, _ in FAMS[1:] for m, _, _ in MODELS]
    poly = next(c for c in C[""] if c["combo"] == "polyphony")
    worse = [c["combo"] for c in C[""] if c["sft"] - c["base"] < -6]
    rng = max(c[m] for c in C[""] if "range" in c["combo"] for m in ("base", "sft"))
    n_rng = sum("range" in c["combo"] for c in C[""])
    up15 = sum(c["sft"] > c["base"] for c in C["_w15"])
    eq15 = sum(c["sft"] == c["base"] for c in C["_w15"])
    gain_lo, gain_hi = mr - ms, above["sft", "_w15"] - above["base", "_w15"]
    rows = R["rows"]  # the benchmark's own shuffled baseline, for the sentence on why this report uses another one
    shuffled = {(m, v): pct(s["gate"] and all(ok for ok, _ in s["shuffled"].values()) for s in rows[m, v])
                for m in RUNS for v, _, _ in VIEWS}
    poly_luck = [(pct(s["gate"] and all(ok for ok, _ in s["shuffled"].values()) for s in xs), pct(s["chance"] for s in xs))
                 for xs in ([s for s in rows[m, v] if s["combo"] == "polyphony"] for m in RUNS for v, _, _ in VIEWS)]
    check(max(abs(shuffled[x] - CH[x]) for x in CH) < 1 and all(a > b for a, b in poly_luck),
          "两种碰运气整体差不到 1 个百分点；只考同时发声数的题，基准自带的算高了")

    check(k0["lo"] < 0 < k0["hi"], "整段：两个模型没有差别")
    check(all(abs(above[m, ""] - 1) < 0.6 for m in ("base", "sft")), "整段：都只比碰运气高 1 个百分点左右")
    check(k15["lo"] > 0 and A["sft", "_w15"] > 1.8 * A["base", "_w15"], "前 15 秒：SFT 模型高一倍")
    check(n15["sft"] < n15["base"] / 2, "前 15 秒：SFT 模型写的音不到原模型的一半")
    check(G["sft", ""] > G["base", ""] and cz["sft"]["ceiling"] > G["sft", ""] / 2,
          "SFT 模型没过门槛多，主要是写到了时间上限")
    check(all(r > 2 for r in keyr) and max(map(abs, other)) < 5, "只有调明显高于碰运气")
    check(abs(A["orig", ""] - CH["orig", ""]) < 1, "真实乐曲：全过和碰运气差不多")
    check(abs(T["last"]["sft"] - T["last"]["orig"]) < 10, "SFT 模型的疏密接近真实乐曲")
    check(worse == ["polyphony"] and poly["gate_sft"] > 3 * poly["gate_base"], "整段里唯一明显变差的是只有发声数的那组")
    check(up15 + eq15 == len(C["_w15"]), "前 15 秒：没有一种组合更低")
    check(mr - ms > 1 and ms < mr / 2, "音符数差不多时，SFT 模型照题目的约束高得多，换约束只高一点")

    PK = pk(R) if R["passk"] else None
    if PK:
        N, I, cur, chc, ab, dif, dd = PK["n"], PK["items"], PK["curve"], PK["chance"], PK["above"], PK["diff"], PK["dd"]
        i8 = PK["ks"].index(GROUP)
        views = [v for v, _, _ in VIEWS]
        GR = {v: {g["k"]: g for g in PK["groups"][v]} for v in views}  # k None: all items
        TY = {v: {g["fam"]: g for g in PK["types"][v]} for v in views}
        CO = PK["combos"]
        key_ab = {(m, v): TY[v]["key"]["above_" + m] for m in ("base", "sft") for v in views}
        oth_sig = [(f, m, v) for v in views for f, _ in FAMS[1:] for m in ("base", "sft") if TY[v][f]["above_" + m][1] > 0]
        with_key = {has: [c for c in CO[""] if ("key" in c.split("+")) == has] for has in (True, False)}
        combo_above = {(m, v, has): statistics.mean(CO[v][c][m] - CO[v][c]["cb" if m == "base" else "cs"]
                                                    for c in with_key[has])
                       for m in ("base", "sft") for v in views for has in (True, False)}
        updown = {v: [sum(np.sign(CO[v][c]["d"]) == s for c in CO[v]) for s in (1, 0, -1)] for v in views}
        single_d = max(abs(CO[""][f]["d"]) for f, _ in FAMS)
        check(all(GR[""][k]["base"] > GR[""][k + 1]["base"] or GR[""][k]["base"] == 0 for k in (1, 2, 3))
              and all(GR[""][k]["sft"] > GR[""][k + 1]["sft"] for k in (1, 2, 3))
              and GR[""][4]["base"] == 0 < GR[""][4]["sft"], "整段：约束越多越难；4 条约束原模型一道都没有")
        check(GR[""][1]["lo"] < 0 < GR[""][1]["hi"] and GR[""][2]["lo"] > 0 and GR[""][3]["lo"] > 0
              and all(GR["_w15"][k]["lo"] > 0 for k in (1, 2, 3, 4)), "SFT 多出的在 2–3 条约束；前 15 秒每一档都更高")
        check(all(lo > 0 for _, lo, _ in key_ab.values())
              and all(abs(key_ab["sft", v][0] - key_ab["base", v][0]) < 5 for v in views)
              and all(TY[v][f]["cs"] > TY[v][f]["cb"] for v in views for f in ("range", "intervals")),
              "照着写的只有调，两个模型差不多；SFT 模型的音域、禁用音程碰运气更高")
        check(all(combo_above[m, v, True] > 5 and abs(combo_above[m, v, False]) < 5 for m in ("base", "sft") for v in views)
              and updown["_w15"][0] == len(CO["_w15"]) and updown[""][0] > 2 * (updown[""][1] + updown[""][2])
              and single_d <= 10, "含调的组合高于碰运气，不含的差不多；SFT 模型多数组合更高")
        check(dif["", 1][1] < 0 < dif["", 1][2] and dif["", N][1] > 0 and dif["_w15", N][1] > 0,
              "整段写 1 段两个模型一样，写 16 段 SFT 模型更高；前 15 秒也更高")
        check(all(ab[m, v, N][1] > 0 for m, _, _ in MODELS for v, _, _ in VIEWS), "写 16 段时两个模型都高于碰运气")
        check(all(ab["sft", v, N][0] > ab["base", v, N][0] and dd[v, N][1] > 0 for v, _, _ in VIEWS),
              "SFT 模型比碰运气多出的部分更大")
        check(PK["zero"]["sft", ""] < PK["zero"]["base", ""] and chc["sft", ""][-1] > chc["base", ""][-1]
              and abs(chc["sft", ""][0] - chc["base", ""][0]) < 1, "SFT 模型的全过分散在更多题上，碰运气写 16 段也更高")
        check(all(abs(cur[m, v][i8] - PK["mixed"][m, v]) < 1 for m, _, _ in MODELS for v, _, _ in VIEWS)
              and all(PK["mixed_d"][v][1] > 0 for v, _, _ in VIEWS), "pass@8 差不多就是一组 8 段有对有错的比例")

    def ci(t: tuple[float, float, float]) -> str:  # a table cell
        return f"{sg(t[0])}（{sg(t[1])} 到 {sg(t[2])}）"

    def cip(t: tuple[float, float, float]) -> str:  # in a sentence
        return f"{sg(t[0])} 个百分点（95% 区间 {sg(t[1])} 到 {sg(t[2])}）"

    sub = f"；其中 {I} 道各写 {N} 段" if PK else ""
    doc.title(TITLE, f"同一批 {n:,} 道题，两个模型各写一段音乐，用基准自己的检查器打分{sub}　·　{dt.date.today():%Y-%m-%d}")
    doc.h2("概述")
    doc.bullets([
        "约束基准 v0 的每道题是一段文字描述，加上 1–4 条音乐约束（调、音域、同时发声数、禁用音程）。模型照着题目写一段音乐，"
        f"程序检查约束做到没有。原模型（公开的 MIDI-LLM）和我们微调过的 SFT 模型做同一批 {n:,} 道题，每题写 1 段。",
        f"按基准现在的正式规则（整段），两个模型没有差别：所有约束都做到的题，原模型 {f1(k0['base'])}，SFT 模型 {f1(k0['sft'])}"
        f"（差 {sg(k0['d'])} 个百分点，95% 区间 {sg(k0['lo'])} 到 {sg(k0['hi'])}），都只比碰运气高 1 个百分点左右。"
        "单看每种约束，两个模型都只照着「调」写。",
        f"SFT 模型没过格式门槛的多（{f1(G['sft', ''])} 对 {f1(G['base', ''])}），主要不是音乐写坏了。它写得稀，和真实乐曲差不多；"
        "而整段规则要求每题必须写满 682 个音，时间最多只能写到 99.99 秒。写到上限后，剩下的音只能挤在最后一刻，就过不了门槛。"
        f"SFT 模型的 {f1(G['sft', ''])} 里有 {cz['sft']['ceiling']:.1f} 个百分点是这个原因（原模型的 {f1(G['base', ''])} "
        f"里只有 {cz['base']['ceiling']:.1f} 个）。",
        f"只看前 15 秒（基准以前的规则），SFT 模型高一倍：{f1(k15['sft'])} 对 {f1(k15['base'])}。但大部分是因为它写的音少"
        f"（前 15 秒里中位 {n15['sft']:.0f} 个音，原模型 {n15['base']:.0f} 个），音少就容易全对，碰运气的水平也从 "
        f"{f1(CH['base', '_w15'])} 涨到了 {f1(CH['sft', '_w15'])}。扣掉碰运气，原模型多出 {above['base', '_w15']:.1f} 个百分点，"
        f"SFT 模型多出 {above['sft', '_w15']:.1f} 个百分点。"]
        + ([f"每道题写 {N} 段（pass@k，{I} 道题）：整段规则下，写 1 段时两个模型一样，写 {N} 段时 SFT 模型至少一段全过的题"
            f"多 {dif['', N][0]:.1f} 个百分点（{f1(cur['sft', ''][-1])} 对 {f1(cur['base', ''][-1])}），多出来的都在多条约束的题上。"
            "单看每条约束，两个模型照着写的仍然只有调；SFT 模型多出来，主要是因为它同一道题写的几段变化更大，更容易碰上别的约束。"
            "做强化学习的话，SFT 模型是更好的起点，但要先处理整段规则的时间上限。"] if PK else []))

    doc.h2("名词解释")
    doc.table(["名词", "意思"], [
        ["约束", "题目里对音乐的硬性要求，比如「用 D 大调写」。这次有四种，见第 1 节。"],
        ["全过", "一道题的所有约束都做到。基准的主分数就是全过的题占多少（基准里叫 pass@1）。"],
        *([["pass@k", "每道题写 k 段，至少有一段全过的题占多少。k = 1 就是全过。见第 4 节。"]] if PK else []),
        ["格式门槛", "打分前的基本检查：至少 16 个有音高的音；任何一个时刻同时开始的音不超过 64 个。没过的，这道题所有约束都算没做到。"],
        ["整段", "基准现在的正式规则：每道题必须正好写 682 个音（2,046 个 token），不许提前停，全部拿来检查。"],
        ["前 15 秒", "基准以前的规则：写到 15 秒就停，只检查前 15 秒里的音。"],
        ["碰运气", f"把为 A 题写的音乐，拿去检查同一种组合里另外 {B.SWAPS} 道题的约束，看平均能过几成。"
                  "这段音乐没见过那些约束，能过只能靠运气。"],
        ["token", "模型读写的最小单位。这里每个音 3 个 token：什么时候开始、响多久、哪件乐器的哪个音。"],
        ["95% 区间", f"把 {n:,} 道题有放回地重抽很多次，每次重算差距，取中间 95% 的范围。区间不含 0，说明差距不太可能是碰巧。"],
        ["百分点", f"两个百分比直接相减的差，比如 {f1(k15['sft'])} 比 {f1(k15['base'])} 高 "
                  f"{round(k15['sft'], 1) - round(k15['base'], 1):.1f} 个百分点。"],
    ], [0.15, 0.85], "ll")

    # ---- the benchmark and the models
    doc.h2("1　基准和模型")
    doc.para("约束基准 v0 是基准作者用程序生成的。每道题由两部分组成：一条 MidiCaps 数据集测试部分的英文描述，加上 1–4 句约束，"
             "约束的顺序随机。描述写的是风格、情绪、乐器等，原本是给一首真实的 MIDI 乐曲写的；里面的调、速度、拍号、和弦已经去掉，"
             "免得和约束冲突。四种约束是：", keep=True)
    doc.table(["约束", "要求（全部做到才算这条过）", "题目里的值怎么定"], [
        ["调", "每个有音高的音都在指定调的音阶里（小调按自然小调）", "30 个调（15 个大调和它们的关系小调）里抽 1 个"],
        ["音域", "每个有音高的音都在指定的范围里", "最低音在 A1 到 C3 之间，范围宽 20–35 个半音（两到三个八度）"],
        ["同时发声数", "每件乐器同一时刻响的音不超过上限（鼓不算）", "上限 1、4 或 8；上限 1 只配独奏的描述"],
        ["禁用音程", "同时响的任意两个音，不能正好相差指定的距离", "从 1、2、6、8、10、11、13 个半音里抽 1–2 个"],
    ], [0.15, 0.43, 0.42], "lll")
    per_combo = n // len(C[""])
    total = f"（基准一共有 {au['items']:,} 道，每种组合 {au['items'] // len(C['']):,} 道）" if au else ""
    doc.para(f"四种约束的所有组合共 {len(C[''])} 种：1 条约束的 4 种，2 条的 6 种，3 条的 4 种，4 条都有的 1 种。"
             f"我们每种组合抽 {per_combo} 道题，一共 {n:,} 道{total}。")
    same = ""
    if au:
        check(abs(A["base", ""] - au["all"]) < 1 and abs(100 - G["base", ""] - au["gate"]) < 2,
              "原模型的成绩和基准作者测的一致")
        same = (f"原模型这次的成绩和基准作者用全部 {au['items']:,} 道题测的一致：全过 {f1(A['base', ''])} 对 {f1(au['all'])}，"
                f"过格式门槛 {100 - G['base', '']:.0f}% 对 {au['gate']:.0f}%，说明我们的生成方式和基准的一样。")
    doc.para("原模型是公开的 MIDI-LLM（基于 Llama 3.2 1B，根据文字生成 MIDI）。SFT 模型是我们在它上面微调出来的最终模型，"
             f"用「逐音的文字描述 → MIDI」配对加原任务数据训练（见另一份文档《{S.TITLE}》）。两个模型做同一批题，每题写 1 段，"
             "生成设置和基准自己的一样：温度 1.0、top-p 0.98、top-k 50。" + same)

    # ---- scoring
    doc.h2("2　怎么打分")
    doc.h3("格式门槛")
    doc.para("打分前先做一个基本检查，看输出算不算一段像样的音乐。两条都满足才算过：", keep=True)
    doc.bullets([
        f"至少 {MIN_NOTES} 个有音高的音（鼓不算）。这一条挡住几乎空白、或者只有鼓的输出；不然它们会白捡约束，"
        "比如「每件乐器同时最多 1 个音」，什么都不写也算做到。",
        f"任何一个时刻，同时开始的音不超过 {MAX_ONSET_EVENTS} 个。这是 MIDI-LLM 原作者自己用的检查："
        "一个时刻挤几十上百个音，说明输出坏了。"])
    doc.para("没过门槛的，这道题所有的约束都直接算没做到。")
    doc.h3("两种规则：整段和前 15 秒")
    doc.bullets([
        "整段（基准现在的正式规则）：每道题必须正好写 2,046 个 token，不许提前停。每个音 3 个 token，所以是 682 个音，"
        "全部拿来检查。这种格式里，时间最多只能写到 99.99 秒。",
        "前 15 秒（基准以前的规则，11 月 16 日以前的运行都用它）：写到 15 秒就停，只检查前 15 秒里的音；门槛多一条："
        "12 秒以后还得有音。我们把整段的输出截到 15 秒，再按这个规则打分。模型是从前往后写的，所以截出来的，"
        "和当初写到 15 秒就停的结果一样。"])
    doc.para("整段是现在的正式成绩。前 15 秒也放在这里，一是基准以前的成绩都是按它算的，二是它不受 100 秒时间上限的影响（见 3.4）。")
    doc.h3("碰运气：怎么判断模型是不是照着约束写的")
    doc.para("只看做到的比例不够：有的约束本来就容易碰上，比如上限 8 的同时发声数，大部分音乐不用管它也能做到。所以要和碰运气比："
             f"把为 A 题写的音乐，拿去检查同一种组合里另外 {B.SWAPS} 道题的约束（整套换掉），算平均能过几成。"
             "这段音乐没见过那些约束，能过只能靠运气。按自己题目的约束做到的比例明显高于它，才说明模型照着约束写了。不用另外生成。")
    doc.para("只在同一种组合里整套换，是因为出题时有搭配规则，比如禁用音程从不和「每件乐器一次一个音」一起出。基准自带的对照是给每种约束"
             "从所有题里随便抽一个值，会把个别组合的碰运气算偏：只考同时发声数的题，「一次一个音」比所有题里多，随便抽就抽到更松的上限，"
             f"碰运气算高了。整体上两种算法相差不到 1 个百分点（最多 {max(abs(shuffled[x] - CH[x]) for x in CH):.1f} 个）。")
    doc.para(f"检验这个对照：取每道题的描述原本对应的那首真实乐曲，截开头同样长的一段，按同一道题的约束打分。"
             f"它没见过任何约束，全过的比例 {f1(A['orig', ''])}，和换约束得到的 {f1(CH['orig', ''])} 差不多，说明这个对照可靠。")
    doc.h3("配对比较")
    doc.para("两个模型做的是同一批题，所以逐题配对比较。差距的 95% 区间用基准自带的配对 bootstrap 算（见名词解释）。")

    # ---- results
    doc.h2("3　结果")
    doc.h3("3.1　所有约束都做到的比例")
    doc.chart(draw_all_pass, H_ALL, R)
    doc.y += 0.1
    doc.para("怎么读：橙色是原模型，蓝色是 SFT 模型；柱子上的黑横线是同一个模型碰运气的水平。柱子高出横线越多，说明越是照着约束写的。")
    for v, vname, vnote in VIEWS:
        doc.h4(f"{vname}（{vnote}）")
        doc.table(["题目", "题数", "原模型", "SFT 模型", "SFT 减原模型（95% 区间）", "碰运气：原模型 / SFT"],
                  [[g["label"], f"{g['n']:,}", f1(g["base"]), f1(g["sft"]),
                    f"{sg(g['d'])}（{sg(g['lo'])} 到 {sg(g['hi'])}）", f"{f1(g['cb'])} / {f1(g['cs'])}"] for g in K[v]],
                  [0.14, 0.1, 0.13, 0.13, 0.25, 0.25], "lrrrrr")
    over = max(g[m] - g[c] for g in K[""] for m, c in (("base", "cb"), ("sft", "cs")))
    check(all(g["lo"] <= 0 <= g["hi"] for g in K[""]), "整段：每一档的 95% 区间都包含 0")
    check(K[""][4]["base"] == 0 == K[""][4]["sft"], "整段：4 条约束的题一道都没全过")
    check(all(K["_w15"][k]["lo"] > 0 for k in (1, 2, 3)) and K["_w15"][4]["lo"] <= 0, "前 15 秒：1–3 条显著，4 条不显著")
    doc.bullets([
        f"整段：两个模型没有差别，每一档的 95% 区间都包含 0；两个模型都只比碰运气高一点，最多 {over:.1f} 个百分点。",
        f"约束越多越难：整段里 4 条约束的 {K[''][4]['n']} 道题，两个模型一道都没全过。",
        f"前 15 秒：1–3 条约束的题，SFT 模型都明显更高（95% 区间都在 0 以上）；4 条约束的只有 {K['_w15'][4]['n']} 道题，"
        "差距不显著。但 SFT 模型的碰运气水平也跟着涨了，原因见 3.5。"])

    doc.h3("3.2　每种约束单独看")
    n_type = T["items_per_type"]["key"]
    check(len(set(T["items_per_type"].values())) == 1, "每种约束的题数一样")
    doc.para(f"这里不看一道题全过没有，只看某一种约束本身做到没有：把含这种约束的题都拿来（每种约束出现在 15 种组合里的 8 种，"
             f"共 {n_type:,} 道题），只检查这一条，不管同一道题里的其他约束。没过格式门槛的不算在内，因为它们的约束都直接算没做到，"
             "看不出模型照没照着写。每格是「做到 / 碰运气」。", keep=True)
    doc.table(["约束", "整段：原模型", "整段：SFT 模型", "前 15 秒：原模型", "前 15 秒：SFT 模型"],
              [[flab] + [f"{f1(P[v][f, m][0])} / {f1(P[v][f, m][1])}" for v, _, _ in VIEWS for m, _, _ in MODELS]
               for f, flab in FAMS], [0.16, 0.21, 0.21, 0.21, 0.21], "lrrrr")
    check(all(P["_w15"][f, "sft"][i] > P["_w15"][f, "base"][i] for f, _ in FAMS[1:] for i in (0, 1)),
          "前 15 秒里 SFT 模型这三种都涨了，碰运气也一起涨了")
    doc.bullets([
        f"只有「调」明显高于碰运气：整段里原模型 {f1(P['']['key', 'base'][0])} 对 {f1(P['']['key', 'base'][1])}，"
        f"SFT 模型 {f1(P['']['key', 'sft'][0])} 对 {f1(P['']['key', 'sft'][1])}。两种规则下，两个模型照调写的比例都是碰运气的 "
        f"{min(keyr):.1f} 到 {max(keyr):.1f} 倍。",
        f"音域、同时发声数、禁用音程和碰运气相差不超过 {max(map(abs, other)):.1f} 个百分点，模型基本没照着写。"
        "SFT 模型在前 15 秒里这三种的做到比例都涨了，但碰运气的水平也一起涨了。"])

    doc.h3("3.3　15 种组合逐个看")
    doc.para(f"图里「发声数」就是同时发声数，「音程」就是禁用音程。每种组合只有 {per_combo} 道题，两个模型差 6 个百分点以内基本是噪声。",
             keep=True)
    doc.chart(draw_combos, H_COMBOS, R)
    doc.y += 0.1
    doc.bullets([
        f"整段里唯一明显变差的是只有「发声数」的那组：{f1(poly['base'])} 降到 {f1(poly['sft'])}。这组里 SFT 模型有 "
        f"{f1(poly['gate_sft'])} 没过格式门槛（原模型 {f1(poly['gate_base'])}），原因见 3.4：写得稀，写到了时间上限。",
        f"整段里，含「音域」的 {n_rng} 种组合，两个模型全过都不超过 {rng:.1f}%：音域要求每个音都在范围里，"
        "而模型基本不照着音域写（见 3.2）。",
        f"前 15 秒里，SFT 模型在 {up15} 种组合上更高，{eq15} 种一样，没有一种更低，但提升主要来自音少（见 3.5）。"])

    doc.h3("3.4　整段规则下，SFT 模型为什么更常没过格式门槛")
    doc.chart(draw_reach, H_REACH, R)
    doc.y += 0.1
    doc.para("怎么读：上半部分是两个真实的样本，每个点是一个音，横轴是时间，纵轴是音高；右边的虚线是 99.99 秒，"
             "这种格式里时间最晚只能写到这里。下半部分是全部样本的比例。")
    doc.bullets([
        f"原模型写得密：一半的样本 {T['last']['base']:.0f} 秒以内就写完了 682 个音，只有 {T['reach']['base']:.0f}% 写到了时间上限。",
        f"SFT 模型写得稀：一半的样本要写到 {T['last']['sft']:.0f} 秒，{T['reach']['sft']:.0f}% 写到了时间上限。时间不能再往后走，"
        "剩下的音只能挤在同一刻，一个时刻超过 64 个就过不了门槛。",
        f"SFT 模型没过门槛的 {f1(G['sft', ''])} 里，有 {cz['sft']['ceiling']:.1f} 个百分点是这个原因（原模型 "
        f"{f1(G['base', ''])} 里只有 {cz['base']['ceiling']:.1f} 个）；其余是 99 秒以前就有一刻挤了太多音"
        f"（{cz['sft']['crowd']:.1f} 个百分点），和有音高的音不到 16 个（{cz['sft']['few']:.1f} 个百分点）。",
        f"它的疏密其实接近真实乐曲：真实乐曲同样长的一段，一半要写到 {T['last']['orig']:.0f} 秒，{T['reach']['orig']:.0f}% 会到 "
        "99 秒以后。所以这主要是「必须写满 682 个音」加上「时间只到 100 秒」造成的，不能说明 SFT 模型把音乐写坏了。"])

    doc.h3("3.5　前 15 秒：SFT 模型为什么高一倍")
    doc.para("这些约束都要求每个音都做到：每个音都在音阶里、都在音域里……所以音越少越容易全对，碰运气也一样。", keep=True)
    who = ("base", "sft", "orig")
    doc.table(["前 15 秒", "原模型", "SFT 模型", "真实乐曲"], [
        ["有音高的音符数（中位）"] + [f"{n15[m]:.0f} 个" for m in who],
        ["全过"] + [f1(A[m, "_w15"]) for m in who],
        ["碰运气"] + [f1(CH[m, "_w15"]) for m in who],
        ["比碰运气多出"] + [f"{above[m, '_w15']:.1f} 个百分点" for m in who],
    ], [0.34, 0.22, 0.22, 0.22], "lrrr")
    doc.bullets([
        f"SFT 模型前 15 秒里写的音不到原模型的一半，和真实乐曲差不多。音少，碰运气的水平就从 {f1(CH['base', '_w15'])} "
        f"涨到了 {f1(CH['sft', '_w15'])}。",
        f"扣掉碰运气，原模型多出 {above['base', '_w15']:.1f} 个百分点，SFT 模型多出 {above['sft', '_w15']:.1f} 个百分点。",
        f"再只比音符数差不多的样本（按音符数分组比较，再合起来）：SFT 模型照自己题目的约束高 {mr:.1f} 个百分点，"
        f"换成别的题的约束只高 {ms:.1f} 个百分点。",
        "所以 SFT 模型确实多照着约束写了一点，但前 15 秒的提升大部分来自写的音少。"])

    sec = 4
    if PK:
        doc.h2(f"{sec}　每道题写 {N} 段：多写几次能不能做对")
        doc.para("前面每道题只写了 1 段。下一步打算用强化学习（RL）接着训练：每道题让模型写好几段，奖励写得好的、惩罚写得差的"
                 f"（基准作者的 RL 设置是每道题一组 {GROUP} 段）。这种训练只能放大模型偶尔做得到的东西：一道题写多少段都做不到，"
                 "RL 就没有可学的。所以要看每道题写 k 段，至少有一段过了的题占多少（pass@k）。")
        doc.para("「过」的意思和第 3 节一样：一道题的约束全部做到（全过），没过格式门槛的算没过。k = 1 就是前面的全过。"
                 f"只有 {sec}.3 节例外，那里只看一条约束本身做到没有。")
        doc.para(f"做法：从前面 {n:,} 道题里，每种组合取 {I // len(C[''])} 道，共 {I} 道；两个模型每道题各写 {N} 段，"
                 f"生成设置和前面一样。k 小于 {N} 时，算的是从 {N} 段里任意挑 k 段、其中至少一段过了的机会，再对 {I} 道题取平均。"
                 f"碰运气也这样算：一道题的 {N} 段，都拿去检查同一批别的题的约束。下面先看全部题目（{sec}.1），"
                 f"再像第 3 节那样分开看：按约束条数（{sec}.2）、每种约束单独看（{sec}.3）、15 种组合逐个看（{sec}.4）。")
        doc.h3(f"{sec}.1　全部题目：写 k 段，至少一段全过")
        doc.chart(draw_passk, H_PASSK, R)
        doc.y += 0.1
        doc.para("怎么读：横轴是每道题写几段，纵轴是至少一段全过的题占多少。实线按自己题目的约束检查，虚线是碰运气；"
                 "实线比同色的虚线高出越多，说明越是照着约束写的。")
        for v, vname, vnote in VIEWS:
            doc.h4(f"{vname}（{vnote}）")
            doc.table(["每道题写几段", "原模型", "碰运气", "SFT 模型", "碰运气"],
                      [[f"{k} 段", f1(cur["base", v][i]), f1(chc["base", v][i]), f1(cur["sft", v][i]), f1(chc["sft", v][i])]
                       for i, k in enumerate(PK["ks"])], [0.2, 0.2, 0.2, 0.2, 0.2], "lrrrr")
        doc.para("差距，单位是百分点，括号里是 95% 区间：", keep=True)
        doc.table(["", "整段：写 1 段", f"整段：写 {N} 段", "前 15 秒：写 1 段", f"前 15 秒：写 {N} 段"],
                  [[lab] + [ci(get(v, k)) for v, _, _ in VIEWS for k in (1, N)] for lab, get in (
                      ("原模型比碰运气多出", lambda v, k: ab["base", v, k]),
                      ("SFT 模型比碰运气多出", lambda v, k: ab["sft", v, k]),
                      ("SFT 模型减原模型", lambda v, k: dif[v, k]))],
                  [0.16, 0.21, 0.21, 0.21, 0.21], "lrrrr")
        doc.bullets([
            f"多写几段，至少一段全过的题多了很多，但碰运气也涨得快：整段里 SFT 模型从写 1 段的 {f1(cur['sft', ''][0])} 涨到写 "
            f"{N} 段的 {f1(cur['sft', ''][-1])}，碰运气从 {f1(chc['sft', ''][0])} 涨到 {f1(chc['sft', ''][-1])}。"
            "段数多了，总有一段碰巧做到。",
            f"比碰运气多出的部分，随段数变多而变大：整段写 {N} 段时，原模型多出 {ab['base', '', N][0]:.1f} 个百分点，SFT 模型多出 "
            f"{ab['sft', '', N][0]:.1f} 个，95% 区间都在 0 以上；写 1 段时只有 {ab['base', '', 1][0]:.1f} 和 "
            f"{ab['sft', '', 1][0]:.1f} 个。也就是说，有些题模型偶尔会照着约束写对，只写一段看不出来，写多了才显出来。",
            f"SFT 模型的潜力更大：整段写 1 段时两个模型一样，写 {N} 段时 SFT 模型多出 {cip(dif['', N])}。"
            f"它的全过分散在更多的题上：{N} 段一段都没全过的题，原模型占 {PK['zero']['base', '']:.0f}%，SFT 模型只占 "
            f"{PK['zero']['sft', '']:.0f}%。这 {dif['', N][0]:.1f} 个百分点里，一部分是碰运气也跟着涨了"
            f"（{f1(chc['sft', ''][-1])} 对 {f1(chc['base', ''][-1])}：它同一道题写的几段之间差别更大），另一部分是比碰运气"
            f"多出的更多：SFT 模型多出 {ab['sft', '', N][0]:.1f}，原模型 {ab['base', '', N][0]:.1f}，相差 {cip(dd['', N])}。"
            f"这多出的部分从哪来，见 {sec}.3。",
            f"前 15 秒里差距更大：写 {N} 段时 SFT 模型 {f1(cur['sft', '_w15'][-1])}，原模型 {f1(cur['base', '_w15'][-1])}，"
            f"差 {cip(dif['_w15', N])}。"])

        # ---- by the number of constraints, as 3.1
        doc.h3(f"{sec}.2　按约束条数分组")
        doc.chart(draw_passk_groups, H_ALL, R)
        doc.y += 0.1
        doc.para(f"怎么读：和图 1 一样，只是每道题写了 {N} 段：柱子是至少一段全过的题占多少，黑横线是同样写 {N} 段碰运气的水平。")
        for v, vname, vnote in VIEWS:
            doc.h4(f"{vname}（{vnote}）")
            doc.table(["题目", "题数", "写 1 段：原模型 / SFT", f"写 {N} 段：原模型 / SFT", f"写 {N} 段碰运气：原模型 / SFT",
                       f"写 {N} 段：SFT 减原模型（95% 区间）"],
                      [[g["label"], f"{g['n']:,}", f"{f1(g['base1'])} / {f1(g['sft1'])}", f"{f1(g['base'])} / {f1(g['sft'])}",
                        f"{f1(g['cb'])} / {f1(g['cs'])}", ci((g["d"], g["lo"], g["hi"]))] for g in PK["groups"][v]],
                      [0.11, 0.07, 0.19, 0.19, 0.2, 0.24], "lrrrrr")
        g4 = GR[""][4]
        doc.bullets([
            f"约束越多越难。整段写 {N} 段，1 条约束的题两个模型都是 {f1(GR[''][1]['base'])}；4 条约束的 {g4['n']} 道题，"
            f"原模型一道也写不出全过的一段，SFT 模型有 {round(g4['sft'] * g4['n'] / 100)} 道（{f1(g4['sft'])}）。",
            f"整段里 SFT 模型多出来的都在多条约束的题上：1 条约束的题两个模型一样（差 {sg(GR[''][1]['d'])}，95% 区间 "
            f"{sg(GR[''][1]['lo'])} 到 {sg(GR[''][1]['hi'])}），2 条和 3 条约束的题 SFT 模型多 {GR[''][2]['d']:.1f} 和 "
            f"{GR[''][3]['d']:.1f} 个百分点，95% 区间都在 0 以上。",
            "前 15 秒里每一档都是 SFT 模型更高，95% 区间都在 0 以上。"])

        # ---- each constraint type alone, as 3.2
        doc.h3(f"{sec}.3　每种约束单独看")
        doc.para(f"和 3.2 节一样，这里不看全过，只看某一种约束本身：把含这种约束的题都拿来（每种 {TY[''][FAMS[0][0]]['n']} 道），"
                 f"只检查这一条，不管同一道题里的其他约束，看写 {N} 段、至少一段做到的题占多少。没过格式门槛的段算没做到，"
                 "和全过的算法一样。", keep=True)
        doc.chart(draw_passk_types, H_ALL, R)
        doc.y += 0.1
        doc.para(f"写 {N} 段时比碰运气多出多少（百分点，括号里是 95% 区间）：", keep=True)
        doc.table(["约束", "整段：原模型", "整段：SFT 模型", "前 15 秒：原模型", "前 15 秒：SFT 模型"],
                  [[g["label"]] + [ci(TY[v][g["fam"]]["above_" + m]) for v in views for m in ("base", "sft")]
                   for g in PK["types"][""]], [0.16, 0.21, 0.21, 0.21, 0.21], "lrrrr")
        names = {"base": "原模型", "sft": "SFT 模型"}
        vnames = {v: vname for v, vname, _ in VIEWS}
        flabs = dict(FAMS)
        rng_t = TY[""]["range"]
        doc.bullets([
            f"照着写的还是只有「调」：写 {N} 段时比碰运气高 {min(a for a, _, _ in key_ab.values()):.0f}–"
            f"{max(a for a, _, _ in key_ab.values()):.0f} 个百分点，两个模型差不多。和 3.2 节写 1 段时一样"
            + (f"，也和基准作者早期小实验的 pass@k 一致（见第 {sec + 1} 节）：在那里，调在每个 k 上都明显高于对照，"
               "音域在每个 k 上都和对照差不多。" if pl else "。"),
            "其余三种，做到的和碰运气差不多"
            + ("；只有" + "、".join(f"{vnames[v]}的{flabs[f]}（{names[m]}）" for f, m, v in oth_sig) + "勉强高于碰运气，"
               + "、".join(cip(TY[v][f]["above_" + m]) for f, m, v in oth_sig) + "。" if oth_sig else "。")
            + f"SFT 模型的柱子常常更高（比如整段的音域 {f1(rng_t['sft'])} 对 {f1(rng_t['base'])}），但它碰运气也一样高"
            f"（{f1(rng_t['cs'])} 对 {f1(rng_t['cb'])}）：不是更照着写，而是它同一道题写的 {N} 段变化更大，碰上的机会更多。",
            f"所以 SFT 模型写 {N} 段的全过更多（{sec}.1、{sec}.2），主要不是因为它更照着约束写：两个模型照着写的都只有调，"
            "程度也差不多。是它写的段之间变化更大，音域、禁用音程这些碰巧做到的机会更多；照着写调，再加上别的约束碰巧做到，"
            "就更容易凑出全过的一段。"])

        # ---- each combination, as 3.3
        doc.h3(f"{sec}.4　15 种组合逐个看")
        doc.para(f"每种组合只有 {I // len(C[''])} 道题，一道题就是 {100 * len(C['']) // I} 个百分点，相差 15 个百分点以内基本看不出区别。"
                 "黑竖线是碰运气。", keep=True)
        doc.chart(draw_passk_combos, H_COMBOS, R)
        doc.y += 0.1
        doc.bullets([
            f"含「调」的 {len(with_key[True])} 种组合，平均比碰运气高 {combo_above['base', '', True]:.0f}（原模型）和 "
            f"{combo_above['sft', '', True]:.0f}（SFT 模型）个百分点；不含调的 {len(with_key[False])} 种，平均相差 "
            f"{sg(combo_above['base', '', False])} 和 {sg(combo_above['sft', '', False])} 个百分点，就是碰运气的水平（整段；"
            "前 15 秒也一样）。和上一节一样：照着写的只有调。",
            f"整段里 SFT 模型在 {updown[''][0]} 种组合上更高，{updown[''][1]} 种一样，{updown[''][2]} 种更低；"
            f"只有一条约束的 4 种组合，两个模型相差不超过 {single_d:.0f} 个百分点，多出来的在多条约束的组合上。"
            f"前 15 秒里 {len(CO['_w15'])} 种组合都是 SFT 模型更高。"])

        doc.h3(f"{sec}.5　对强化学习意味着什么")
        doc.bullets([
            f"写 {GROUP} 段至少一段全过的比例，差不多就是「一组 {GROUP} 段里既有全过、又有没全过」的题占多少，因为几乎没有题能 "
            f"{GROUP} 段全过。如果奖励只看全过，只有这些题的组能比出好坏；全对或全错的组学不到东西。这样的题，整段里原模型 "
            f"{f1(PK['mixed']['base', ''])}、SFT 模型 {f1(PK['mixed']['sft', ''])}，差 {cip(PK['mixed_d'][''])}；"
            f"前 15 秒里 {f1(PK['mixed']['base', '_w15'])} 和 {f1(PK['mixed']['sft', '_w15'])}。",
            "基准作者的 RL 奖励不只看全过，还给部分分（每条约束做到几成），所以每组里总有高低；但「全过」这个最终目标，"
            "只在上面这些题的组里出现。",
            f"约束多的题最难出现全过：整段里 3 条和 4 条约束的题，写 {N} 段能出现全过的，原模型只有 {f1(GR[''][3]['base'])} 和 "
            f"{f1(GR[''][4]['base'])}，SFT 模型是 {f1(GR[''][3]['sft'])} 和 {f1(GR[''][4]['sft'])}（{sec}.2）。"
            "只看全过的话，原模型在这些题上几乎学不到东西。",
            f"所以单看这一点，SFT 模型是更好的起点：同样写 {GROUP} 段，更多的题能出现全过的一段。但整段规则下它有 "
            f"{f1(G['sft', ''])} 的样本没过格式门槛（见 3.4）；基准作者的 RL 奖励还把最后一个音在 99 秒以后的样本直接记 0 分，"
            f"SFT 模型整段有 {T['reach']['sft']:.0f}% 会这样，原模型只有 {T['reach']['base']:.0f}%。用整段规则做 RL，"
            "要先处理这个时间上限。"])
        sec += 1

    if pl:
        check(pl["key"][0] > 2 * pl["key"][1] and abs(pl["range"][0] - pl["range"][1]) < 5, "早期小实验：调照着写，音域没有")
        doc.h2(f"{sec}　和早期小实验对得上")
        doc.para(f"基准作者早期做过一个小实验：一个固定的钢琴独奏提示，每种约束 {pl['n']} 个样本，对照是同一个提示去掉约束后生成的音乐。"
                 f"原模型做到「调」的比例是 {pl['key'][0]:.0f}%，对照只有 {pl['key'][1]:.0f}%；「音域」是 "
                 f"{pl['range'][0]:.0f}% 对 {pl['range'][1]:.0f}%。")
        doc.para("那里调的判法宽松：用 music21 估计整段音乐的调，和要求的调（或它的关系大小调）一致就算过。"
                 "v0 要求每个有音高的音都在音阶里，整段几百个音，严格得多，所以 v0 的数字低很多（整段：原模型 "
                 f"{f1(P['']['key', 'base'][0])} 对碰运气 {f1(P['']['key', 'base'][1])}）。但结论一样：原模型会照着调写，"
                 "不会照着音域写。")
        sec += 1

    doc.h2(f"{sec}　小结")
    doc.bullets([
        ("按基准现在的正式规则（整段），每道题写 1 段时，" if PK else "按基准现在的正式规则（整段），")
        + "微调没有让模型更会照着约束写，也没有变差：两个模型全过的比例一样，都只照着调写。",
        "SFT 模型更常没过格式门槛，是因为它写得稀，撞上了 100 秒的时间上限，不是音乐坏了。以后如果用整段规则做奖励，"
        "写得稀的模型会因为这个上限被扣分。",
        f"前 15 秒里 SFT 模型高一倍，大部分是因为音少；扣掉这一点，真正多照着约束写的只有 {gain_lo:.0f}–{gain_hi:.0f} 个百分点。"]
        + ([f"每道题写 {N} 段时，SFT 模型至少一段全过的题比原模型多（整段 {f1(cur['sft', ''][-1])} 对 "
            f"{f1(cur['base', ''][-1])}，前 15 秒 {f1(cur['sft', '_w15'][-1])} 对 {f1(cur['base', '_w15'][-1])}），"
            "多出来的在多条约束的题上。分开看每条约束，两个模型照着写的都只有调；SFT 模型多出来，主要靠它写的几段变化更大。"
            "做强化学习的话，它是更好的起点，但整段规则下要先处理 100 秒的时间上限。",
            f"局限：只测了一个 SFT 模型；pass@k 只用了 {I} 道题（每种组合 {I // len(C[''])} 道），单看一种约束或组合的数字很粗。"]
           if PK else ["局限：每道题只写了 1 段，看不出多写几次能不能做对（pass@k）；只测了一个 SFT 模型。"]))


# --------------------------------------------------------------------------- main

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="runs/bench_v0")
    ap.add_argument("--bench", default=".", help="the folder that holds bench/ (the author's run and the early pilot)")
    ap.add_argument("--out", default="docs/bench_v0")
    ap.add_argument("--passk", default="runs/bench_v0_passk", help="27_bench_v0.py passk's folder (the pass@k section)")
    a = ap.parse_args(argv)
    run, bench, out, pk_dir = (Path(p) if Path(p).is_absolute() else ROOT / p for p in (a.run, a.bench, a.out, a.passk))
    R = load(run, bench, pk_dir)
    T = stats(R)
    out.mkdir(parents=True, exist_ok=True)
    figs = (("fig1_all_pass.png", draw_all_pass, H_ALL), ("fig2_combos.png", draw_combos, H_COMBOS),
            ("fig3_reach.png", draw_reach, H_REACH))
    if R["passk"]:
        figs += (("fig4_passk.png", draw_passk, H_PASSK), ("fig5_passk_groups.png", draw_passk_groups, H_ALL),
                 ("fig6_passk_types.png", draw_passk_types, H_ALL), ("fig7_passk_combos.png", draw_passk_combos, H_COMBOS))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for name, draw, h in figs:
            fig = plt.figure(figsize=(7.2, h + 0.4))
            fig.patch.set_facecolor(PAGE)
            draw(fig, (0.25, 0.2, 6.7, h), R)
            fig.savefig(out / name, dpi=200, facecolor=PAGE)
            plt.close(fig)
        pdf_path = out / "bench_v0_report.pdf"
        with PdfPages(pdf_path) as pdf:
            doc = Doc(pdf, TITLE)
            build(doc, R, T)
            doc.close()
            info = pdf.infodict()
            info["Title"] = TITLE
            info["Subject"] = "Constraint benchmark v0: the original MIDI-LLM and our SFT model on the same items"
            pages = doc.n
    glyphs = sorted({str(w.message) for w in caught if "Glyph" in str(w.message)})
    for m in glyphs[:5]:
        print(f"[28] warning: {m}")
    k0, k15 = T["K"][""][0], T["K"]["_w15"][0]
    print(f"[28] all constraints met, original / SFT model: whole {k0['base']:.1f}% / {k0['sft']:.1f}% "
          f"({sg(k0['d'])} [{sg(k0['lo'])}, {sg(k0['hi'])}]), first 15 s {k15['base']:.1f}% / {k15['sft']:.1f}% "
          f"({sg(k15['d'])} [{sg(k15['lo'])}, {sg(k15['hi'])}])")
    if R["passk"]:
        P = pk(R)
        print(f"[28] pass@{P['n']}, original / SFT model: whole " + " / ".join(f"{P['curve'][m, ''][-1]:.1f}%" for m in
              ("base", "sft")) + ", first 15 s " + " / ".join(f"{P['curve'][m, '_w15'][-1]:.1f}%" for m in ("base", "sft")))
    show = lambda p: p.relative_to(ROOT) if p.is_relative_to(ROOT) else p  # noqa: E731
    print(f"[28] wrote {show(pdf_path)} ({pages} pages) and {len(figs)} PNGs in {show(out)}")
    return 1 if glyphs else 0


if __name__ == "__main__":
    sys.exit(main())
