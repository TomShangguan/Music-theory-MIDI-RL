#!/usr/bin/env python
"""开头小节测试与重复检查的报告，给队友看：测了什么、怎么测的、结果。A4 PDF（中文）和四张图。

数都从结果文件里读（不手抄）；排版和画图的工具是 scripts/26_sft_summary.py 的（Doc 等），和之前两份 PDF 一样。
正文不用我们的内部代号（只提一次队友自己的名字，方便对照）。对应关系：
  原模型 = 原版 MIDI-LLM；SFT 模型 = sft_v0（sft_v0_r10 ep3，合并后 step1383；队友英文图里的 ABC → MIDI SFT）；
  RL 第 200 / 390 步 = rl_v3_sftv0_keyrange step200 / step390（配方同队友的 rl_v3_keyrange，起点换成 sft_v0）；
  A / B / C = 只给提示 / 文字开头 / token 开头（scripts/32 的 kind）；多声部 / 单声部文字 = MT / L1；
  重复度 = scripts/35 的 repeat share；原曲 = data/seedtest/real_bars.jsonl（scripts/34 real）。

只读：
  runs/seedtest_rl/summary.json              第一部分：各停止时间的全部满足、随机水平、各类约束、配对差、第一小节（scripts/33）
  runs/seedtest_rl/repeat.json               第二部分：循环、重复第 1 小节等（scripts/34 score）
  data/seedtest/items.jsonl、build_report.md、real_bars.jsonl   题目、选题的漏斗、原曲
  runs/seedtest_rl/examples/<题>/*.mid        6 道试听题的输出（钢琴卷帘图、样例表）
  （runs/seedtest_rl/ 是四个模型一起打的分，2026-12-05；原模型和 SFT 模型的输出、打分、重复检查和 12-04 的
   runs/seedtest/ 逐项相同，那个文件夹只有这两个模型。）
  runs/bench_v3/repeat/repeat.json、rows.jsonl   第三部分：四个模型在基准 v3 上的输出（scripts/35）
  runs/bench_v3/scores/<名>.txt（有就用）     打分会话用队友 score.py 打的分：核对 20 秒的全部满足
  runs/sft_v0_r10/metrics_test_{l1,mt}.md      SFT 模型在测试集上采样生成时以结束符收尾的比例
写：
  <out>/seedtest_report.pdf
  <out>/fig1_seed_pass.png、fig2_pianoroll.png、fig3_seed_loops.png、fig4_rl_bins.png（同样的四张图，200 dpi）

  python scripts/36_seedtest_report.py            # 默认 --out docs/seedtest
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mido  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, stem: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _load("sft_summary", "26_sft_summary")            # page layout, drawing helpers, fonts and colours
RP = _load("seed_test_repeat", "34_seed_test_repeat")  # bars and repetition measures of the opening-bar test
BR = _load("bench_repeat", "35_bench_repeat")          # the repeat share (no given bar)
Doc, axes_in, text_in, legend_in, tidy = S.Doc, S.axes_in, S.text_in, S.legend_in, S.tidy
PAGE, INK, INK2, MUTED, GRID, BASE, SEMI, TINT = S.PAGE, S.INK, S.INK2, S.MUTED, S.GRID, S.BASE, S.SEMI, S.TINT
ORANGE, BLUE, AQUA, MAGENTA = S.SEP, S.SFT, S.AQUA, "#b5179e"
# 原模型 orange and SFT 模型 blue, as in the earlier benchmark report; the RL checkpoints aqua and magenta. Pairwise
# colour-blind check of the four (Machado 2009 full severity, OKLab dE x100): normal >= 24, protan >= 12.6, deutan >= 9.2,
# tritan >= 9.6. Aqua is below 3:1 on white, so every chart's numbers are also in a table; lines also differ by marker.
REAL = INK2  # real music: a neutral reference, not a series colour
TITLE = "开头小节测试与重复检查"
MODELS = (("base", "原模型", ORANGE), ("sftv0", "SFT 模型", BLUE), ("step200", "RL 第 200 步", AQUA),
          ("step390", "RL 第 390 步", MAGENTA))
RL = ("step200", "step390")  # the RL checkpoints among MODELS, in the order the text names them ("第 200 / 390 步")
KINDS = (("A", "只给提示"), ("B", "文字开头"), ("C", "token 开头"))
FAMS = (("key", "调"), ("range", "音域"), ("polyphony", "同时发声数"), ("intervals", "禁用音程"))
FAM_ZH = dict(FAMS)
V3 = (("original", "原模型", ORANGE, "o"), ("sftv0", "SFT 模型", BLUE, "s"), ("step200", "RL 第 200 步", AQUA, "^"),
      ("step390", "RL 第 390 步", MAGENTA, "D"))
V3_SCORES = {"original": "v3_original", "sftv0": "v3_sft_v0_r10_step1383",
             "step200": "v3_rl_v3_sftv0_keyrange_step200", "step390": "v3_rl_v3_sftv0_keyrange_step390"}
PITCH_BINS = ((0, 8, "≤ 8"), (9, 12, "9–12"), (13, 16, "13–16"), (17, 24, "17–24"), (25, 10**6, "≥ 25"))
REPEAT_BINS = ((0.0, 0.2, "< 0.2"), (0.2, 0.4, "0.2–0.4"), (0.4, 0.6, "0.4–0.6"), (0.6, 0.8, "0.6–0.8"),
               (0.8, 1.01, "≥ 0.8"))
H_PASS, H_ROLL, H_LOOPS, H_BINS = 3.3, 4.3, 2.9, 3.5  # chart heights in inches; the width is the text width
MIN_GROUP = 30  # a looping / not looping split is shown only with at least this many looping outputs
BW = 0.19  # bar width of the grouped bar charts: a group per prompt kind, a bar per model
KIND_ZH = {"loop1": "循环", "cycle": "来回重复", "sparse": "稀", "bad": "转不成 MIDI", "ok": "正常"}  # example_kind, short


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def check(ok: bool, what: str):
    """The wording of the PDF states these; stop if the numbers no longer agree."""
    if not ok:
        raise SystemExit(f"[36] the text says {what!r}, but the numbers no longer do; reword build()")


# --------------------------------------------------------------------------- reading the results

def eos_rate(path: Path) -> float:
    """'ended with EOS' of the sampled generations in a metrics_test file, in %."""
    sampled = False
    for line in open(path, encoding="utf-8"):
        if line.startswith("## "):
            sampled = "_sample." in line
        m = re.match(r"\| ended with EOS \| ([\d.]+)%", line)
        if sampled and m:
            return float(m.group(1))
    raise SystemExit(f"[36] no 'ended with EOS' row of sampled generations in {path}")


def funnel(path: Path) -> dict:
    """The item builder's report: rows, rows dropped as trained-on files, files tried / passed, reject reasons."""
    t = path.read_text(encoding="utf-8")
    n = lambda s: int(s.replace(",", ""))  # noqa: E731
    m = re.search(r"\(([\d,]+) rows with length 2046 and constraints; ([\d,]+) of them dropped", t)
    f = re.search(r"Files tried: ([\d,]+); passed the bar-1 rules: ([\d,]+)", t)
    if not (m and f and "## Reject reasons" in t):
        raise SystemExit(f"[36] {path} is not the item builder's report")
    rej = {k: n(v) for k, v in re.findall(r"^\| (.+?) \| ([\d,]+) \|$", t.split("## Reject reasons")[1].split("\n## ")[0],
                                          re.M)}
    return {"rows": n(m.group(1)), "trained": n(m.group(2)), "tried": n(f.group(1)), "passed": n(f.group(2)),
            "not44": next(v for k, v in rej.items() if k.startswith("not 4/4")),
            "few": rej["fewer_than_4_notes"]}


def official_pass20(scores: Path) -> dict:
    """All constraints met at 20 s from the benchmark's own score reports, where they exist (in %)."""
    out = {}
    for m, stem in V3_SCORES.items():
        p = scores / f"{stem}.txt"
        if not p.exists():
            continue
        on = False
        for line in open(p, encoding="utf-8"):
            on = on or line.startswith("All constraints of the prompt met")
            hit = re.match(r"\s+20\s+([\d.]+)%", line)
            if on and hit:
                out[m] = float(hit.group(1))
                break
    return out


def midi_notes(path: Path) -> list[tuple[float, int]]:
    """(onset s, pitch) of the pitched notes of a MIDI file (channel 10 = drums left out)."""
    t, out = 0.0, []
    for msg in mido.MidiFile(str(path)):
        t += msg.time
        if msg.type == "note_on" and msg.velocity > 0 and msg.channel != 9:
            out.append((t, msg.note))
    return out


def examples(ex_dir: Path, items: dict, real: dict) -> list[dict]:
    """The listening examples: notes and repetition measures of the real clip and of every model and prompt kind."""
    out = []
    for d in sorted(p for p in ex_dir.iterdir() if p.is_dir()):
        it = items[d.name]
        bs = it["bar_end_s"]
        nb = RP.n_bars_in(bs)
        rb = real[d.name]["bars"]
        notes = [(k * bs + s * bs / RP.STEPS, p) for k, b in enumerate(rb) for s, p, _ in b]
        e = {"id": d.name, "item": it, "bar_s": bs, "n_bars": nb,
             "real": dict(RP.measures([{(s, p) for s, p, _ in b} for b in rb]), notes_list=notes, n_bars=len(rb)),
             "runs": {}}
        for m, _, _ in MODELS:
            for k, _ in KINDS:
                f = d / f"{m}_{k}.mid"
                if not f.exists():
                    e["runs"][(m, k)] = None
                    continue
                ns = [n for n in midi_notes(f) if n[0] < RP.HORIZON_S]
                mm = RP.measures(RP.bars_of(ns, bs, nb))
                mm.update(notes_list=ns, share=BR.repeat_share(ns)[0], n_bars=nb)
                e["runs"][(m, k)] = mm
        out.append(e)
    return out


def bins_of(rows: list[dict], key, edges) -> list[dict]:
    """Share of the rows in each bin of ``key`` (None: no bin) and their pass rate at 20 s."""
    out = []
    for lo, hi, _ in edges:
        g = [r for r in rows if key(r) is not None and lo <= key(r) < hi + (1 if hi >= 1e5 or isinstance(hi, int) else 0)]
        out.append({"share": len(g) / len(rows), "n": len(g),
                    "pass": float(np.mean([r["pass20"] for r in g])) if g and "pass20" in g[0] else None})
    return out


def standardized(rows_a: list[dict], rows_b: list[dict], key, edges) -> tuple[float, float]:
    """(b's bin pass rates on a's mix of bins, a's rates on b's mix), in %, with a 'no value' bin of its own."""
    def table(rows):
        share, rate = [], []
        groups = [[r for r in rows if key(r) is None]] + [
            [r for r in rows if key(r) is not None and lo <= key(r) < hi + (1 if isinstance(hi, int) else 0)]
            for lo, hi, _ in edges]
        for g in groups:
            share.append(len(g) / len(rows))
            rate.append(float(np.mean([r["pass20"] for r in g])) if g else 0.0)
        return np.array(share), np.array(rate)
    sa, ra = table(rows_a)
    sb, rb = table(rows_b)
    return 100 * float(sa @ rb), 100 * float(sb @ ra)


def load(a) -> dict:
    p = lambda s: Path(s) if Path(s).is_absolute() else ROOT / s  # noqa: E731
    seed, rep = json.load(open(p(a.seed) / "summary.json")), json.load(open(p(a.seed) / "repeat.json"))
    items = {j["id"]: j for j in jl(p(a.items) / "items.jsonl")}
    real = {j["id"]: j for j in jl(p(a.items) / "real_bars.jsonl")}
    v3 = json.load(open(p(a.v3) / "repeat.json"))
    rows = defaultdict(list)
    for r in jl(p(a.v3) / "rows.jsonl"):
        rows[r["model"]].append(r)
    D = {"seed": seed, "rep": rep["summary"], "items": items, "real_stopped": sum(r["stopped"] != "30 s" for r in real.values()),
         "funnel": funnel(p(a.items) / "build_report.md"), "v3": v3["summary"], "paired": v3["paired"],
         "eos": {t: eos_rate(p(a.sft) / f"metrics_test_{t}.md") for t in ("l1", "mt")},
         "official": official_pass20(p(a.scores)), "examples": examples(p(a.seed) / "examples", items, real)}
    D["n_items"] = len(items)
    D["formats"] = {f: sum(it["bar_format"] == f for it in items.values()) for f in ("MT", "L1")}
    D["start_bar"] = {b: sum(it["start_bar"] == b for it in items.values()) for b in (1, 2, 3, 4)}
    D["per_combo"] = len(items) // len({it["combo"] for it in items.values()})
    # third part: bins, standardization, the real clips that loop their opening bar
    pk, rk = (lambda r: r["pitches"]), (lambda r: r["repeat"])
    D["pbins"] = {m: bins_of(rows[m], pk, PITCH_BINS) for m in ["real clip"] + [x[0] for x in V3]}
    D["rbins"] = {m: bins_of(rows[m], rk, REPEAT_BINS) for m in ["real clip"] + [x[0] for x in V3]}
    D["std"] = {m: {"pitch": standardized(rows["sftv0"], rows[m], pk, PITCH_BINS),
                    "repeat": standardized(rows["sftv0"], rows[m], rk, REPEAT_BINS)} for m in ("step200", "step390")}
    bl = [r for r in rows["real clip"] if r["bar_loop"]]
    other = [r for r in rows["real clip"] if not r["bar_loop"]]
    D["calib"] = {"n_loop": len(bl), "loop_high": float(np.mean([BR.high(r) for r in bl])),
                  "other_high": float(np.mean([BR.high(r) for r in other])), "n": len(rows["real clip"])}
    D["v3_n"] = {m: len(rows[m]) for m, *_ in V3}
    return D


# --------------------------------------------------------------------------- numbers as text

def p1(x: float) -> str:
    """A share (0-1) as a percentage with one decimal."""
    return f"{100 * x:.1f}"


def sg(x: float) -> str:
    """A signed number with one decimal and a true minus sign; 0.0 without a sign."""
    return "0.0" if abs(x) < 0.05 else f"{x:+.1f}".replace("-", "−")


def ci(t) -> str:
    """(d, lo, hi) in points: +18.0 [+15.6, +20.1]."""
    return f"{sg(t[0])} [{sg(t[1])}, {sg(t[2])}]"


def ci100(t) -> str:
    return ci([100 * x for x in t])


def diff(D: dict, comparison: str, view: str = "whole") -> dict:
    return next(d for d in D["seed"]["diffs"] if d["view"] == view and d["comparison"] == comparison)


def run(D: dict, m: str, k: str, stop: str = "20") -> dict:
    return D["seed"]["runs"][f"{m}_{k}_whole"][stop]


def rep(D: dict, m: str, k: str) -> dict:
    return D["rep"][f"{m} {k}"]


def combo_zh(combo: str) -> str:
    return " + ".join(FAM_ZH[f] for f in combo.split("+"))


def seed_notes(it: dict) -> list[tuple[float, float, int, int]]:
    """(onset s, length s, instrument, pitch) of an item's opening-bar tokens (AMT triples: time, 10000 + length,
    11000 + 128 x instrument + pitch; times in 10 ms ticks)."""
    t = it["seed_tokens"]
    return [(t[i] / 100, (t[i + 1] - RP.DUR_OFFSET) / 100, (t[i + 2] - RP.NOTE_OFFSET) // 128,
             (t[i + 2] - RP.NOTE_OFFSET) % 128) for i in range(0, len(t) - 2, 3)]


def text_notes(it: dict) -> list[tuple[str, float, float, float, float]]:
    """(name, onset s, length s, beat, length in beats) of the notes in a one-part bar text ("G5@3 (0.5), ...")."""
    spb = 60 / it["bpm"]
    return [(nm, (float(b) - 1) * spb, float(u) * spb, float(b), float(u))
            for nm, b, u in re.findall(r"([A-G][#b]?-?\d+)@([\d.]+) \(([\d.]+)\)", it["bar_text"].split("Bar 1:", 1)[1])]


def name_to_pitch(nm: str) -> int:
    """MIDI number of a note name like F#5 or Bb2 (C4 = 60)."""
    m = re.fullmatch(r"([A-G])([#b]?)(-?\d+)", nm)
    return (12 * (int(m.group(3)) + 1) + "C D EF G A B".index(m.group(1))
            + {"#": 1, "b": -1, "": 0}[m.group(2)])


def later_bars(mm: dict) -> int:
    return mm["n_bars"] - 1


def rep1_count(mm: dict) -> int:
    return int(round(mm["rep1"] * later_bars(mm)))


def example_cell(mm: dict | None) -> str:
    """'later bars repeating bar 1 / later bars' and the kind of an example output, for the examples table."""
    kind = KIND_ZH[example_kind(mm)]
    return kind if mm is None else f"{rep1_count(mm)} / {later_bars(mm)} {kind}"


def example_kind(mm: dict | None) -> str:
    """What an output of the opening-bar test is like, from its repetition measures (thresholds as in the text)."""
    if mm is None:
        return "bad"
    if mm["rep1"] >= RP.LOOP_SHARE:
        return "loop1"
    if mm["self_rep"] >= 0.5:
        return "cycle"
    if mm["empty"] >= 0.5 or mm["notes"] < 100:
        return "sparse"
    return "ok"


def roll_example(D: dict) -> dict:
    """The listening example where the text opening loops most and the token opening least."""
    def score(e):
        b, c = e["runs"][("sftv0", "B")], e["runs"][("sftv0", "C")]
        return -1 if b is None or c is None else b["rep1"] - c["rep1"]
    return max(D["examples"], key=score)


# --------------------------------------------------------------------------- charts
# Each draws into ``rect`` = (left, top, width, height) in inches of ``fig``, its title included, so the same
# function makes the PDF's figure and the stand-alone PNG.

def pct_axis(ax, axis: str = "y"):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def kind_bars(ax, value) -> float:
    """A group of bars per prompt kind, a bar per model (MODELS order), each labelled with its value; ``value(m, k)``
    is a share. Returns the tallest bar in %."""
    top, step = 0.0, BW + 0.03
    for i, (k, _) in enumerate(KINDS):
        for j, (m, _, c) in enumerate(MODELS):
            x, y = i + (j - (len(MODELS) - 1) / 2) * step, 100 * value(m, k)
            ax.bar(x, y, BW, color=c, zorder=2, linewidth=0)
            ax.text(x, y + 0.8, f"{y:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK, zorder=5,
                    bbox=dict(fc=PAGE, ec="none", pad=0.4))
            top = max(top, y)
    ax.set_xticks(range(len(KINDS)), [f"{k}  {lab}" for k, lab in KINDS], fontsize=8.5, color=INK)
    ax.set_xlim(-0.55, len(KINDS) - 0.45)
    return top


def draw_seed_pass(fig, rect, D):
    x0, y0, w, h = rect
    text_in(fig, x0, y0, f"20 秒时全部约束满足的比例（{D['n_items']:,} 题，每题 1 个样本）", 10, INK, SEMI)
    text_in(fig, x0, y0 + 0.24, "柱子里的黑线是随机水平：同一条输出拿另一题的约束来打分。", 8, INK2)
    legend_in(fig, x0, y0 + 0.47, [Patch(fc=c, label=lab) for _, lab, c in MODELS]
              + [Line2D([], [], color=INK, lw=1.4, label="随机水平")])
    ax = axes_in(fig, x0 + 0.5, y0 + 0.82, w - 0.6, h - 1.2)
    tidy(ax, "y")
    top = kind_bars(ax, lambda m, k: run(D, m, k)["pass"])
    for i, (k, _) in enumerate(KINDS):
        for j, (m, _, _) in enumerate(MODELS):
            x = i + (j - (len(MODELS) - 1) / 2) * (BW + 0.03)
            ax.plot([x - BW / 2, x + BW / 2], [100 * run(D, m, k)["other"]] * 2, color=INK, lw=1.4, zorder=3,
                    solid_capstyle="butt")
    ax.set_ylim(0, top * 1.15)
    pct_axis(ax)


def draw_seed_loops(fig, rect, D):
    x0, y0, w, h = rect
    real = D["rep"]["real clip"]["loops"]
    text_in(fig, x0, y0, "在循环第 1 小节的输出占比（前 30 秒，一半以上的后续小节和第 1 小节重合度 ≥ 0.8）", 10, INK,
            SEMI)
    dash = (0, (4, 2))
    legend_in(fig, x0, y0 + 0.27, [Patch(fc=c, label=lab) for _, lab, c in MODELS]
              + [Line2D([], [], color=REAL, lw=1.2, ls=dash, label=f"原曲 {p1(real)}%（参照）")])
    ax = axes_in(fig, x0 + 0.5, y0 + 0.62, w - 0.6, h - 1.0)
    tidy(ax, "y")
    top = kind_bars(ax, lambda m, k: rep(D, m, k)["loops"])
    ax.axhline(100 * real, color=REAL, lw=1.2, ls=dash, zorder=4)
    ax.set_ylim(0, top * 1.15)
    pct_axis(ax)


def draw_pianoroll(fig, rect, D):
    x0, y0, w, h = rect
    e = roll_example(D)
    it, bs = e["item"], e["bar_s"]
    panels = [("原曲：给定小节之后的真实音乐", e["real"], REAL),
              ("SFT 模型，B 文字开头", e["runs"][("sftv0", "B")], BLUE),
              ("SFT 模型，C token 开头", e["runs"][("sftv0", "C")], BLUE)]
    text_in(fig, x0, y0, f"一道题的前 30 秒（约束：{combo_zh(it['combo'])}；{it['bpm']} BPM，每小节 {bs:.1f} 秒）", 10, INK, SEMI)
    text_in(fig, x0, y0 + 0.24, "每个短横是一个音的起点；灰底是第 1 小节，竖线是小节线。", 8, INK2)
    pitches = [p for _, mm, _ in panels for _, p in mm["notes_list"]]
    lo, hi = min(pitches) - 2, max(pitches) + 2
    ph = (h - 0.8) / len(panels)
    for i, (title, mm, c) in enumerate(panels):
        top = y0 + 0.55 + i * ph
        text_in(fig, x0, top, f"{title}：后面 {later_bars(mm)} 个小节里 {rep1_count(mm)} 个重复第 1 小节", 8.5, INK)
        ax = axes_in(fig, x0 + 0.45, top + 0.2, w - 0.5, ph - 0.42)
        tidy(ax, None)
        ax.add_patch(Rectangle((0, lo), bs, hi - lo, fc=TINT, ec="none", zorder=0))
        for k in range(1, int(RP.HORIZON_S / bs + 1e-9) + 1):
            ax.axvline(k * bs, color=GRID, lw=0.6, zorder=1)
        ons = [o for o, _ in mm["notes_list"]]
        ps = [p for _, p in mm["notes_list"]]
        ax.barh(ps, [bs / 16 * 0.9] * len(ps), 0.8, left=ons, color=c, zorder=2, linewidth=0)
        ax.set_xlim(0, RP.HORIZON_S)
        ax.set_ylim(lo, hi)
        cs = [p for p in range(lo, hi + 1) if p % 12 == 0]
        ax.set_yticks(cs, [f"C{p // 12 - 1}" for p in cs])
        ax.set_xticks(range(0, 31, 5), [f"{s} 秒" if s == 30 else str(s) for s in range(0, 31, 5)])
        if i < len(panels) - 1:
            ax.tick_params(labelbottom=False)


def draw_rl_bins(fig, rect, D):
    x0, y0, w, h = rect
    text_in(fig, x0, y0, "基准 v3：20 秒时全部约束满足的比例，按输出分组", 10, INK, SEMI)
    legend_in(fig, x0, y0 + 0.27, [Line2D([], [], color=c, marker=mk, ms=5, lw=1.8, label=lab) for _, lab, c, mk in V3])
    gap = 0.55
    pw = (w - gap - 0.5) / 2
    for j, (key, edges, title) in enumerate((("pbins", PITCH_BINS, "按前 30 秒用到的音高数"),
                                            ("rbins", REPEAT_BINS, "按重复度"))):
        left = x0 + 0.5 + j * (pw + gap)
        text_in(fig, left, y0 + 0.62, title, 9, INK2)
        ax = axes_in(fig, left, y0 + 0.88, pw, h - 1.3)
        tidy(ax, "y")
        for m, lab, c, mk in V3:
            ys = [100 * b["pass"] if b["pass"] is not None and b["n"] >= 20 else np.nan for b in D[key][m]]
            ax.plot(range(len(edges)), ys, color=c, marker=mk, ms=5, lw=1.8, zorder=3,
                    markeredgecolor=PAGE, markeredgewidth=0.8)
        ax.set_xticks(range(len(edges)), [lab for *_, lab in edges], fontsize=7.5)
        ax.set_ylim(0, 60)
        pct_axis(ax)


CHARTS = (("fig1_seed_pass.png", draw_seed_pass, H_PASS), ("fig2_pianoroll.png", draw_pianoroll, H_ROLL),
          ("fig3_seed_loops.png", draw_seed_loops, H_LOOPS), ("fig4_rl_bins.png", draw_rl_bins, H_BINS))


# --------------------------------------------------------------------------- the document

def lead(doc, s: str):
    """A small grey line that explains the next table; drawn on the page of that table."""
    doc.para(s, 8, INK2, after=0.04, lead=1.5, keep=True)


def excerpt(s: str, n: int = 230) -> str:
    """The first ``n`` characters of a bar text, cut after a note."""
    return s if len(s) <= n else s[: s[:n].rfind(",") + 1] + " …"


def build(doc, D: dict):
    F, n = D["funnel"], D["n_items"]
    r20 = lambda m, k: run(D, m, k)["pass"]  # noqa: E731
    fam = lambda m, k, f: run(D, m, k)["type"][f]["pass"]  # noqa: E731   at 20 s, over the items with this type
    two = lambda f: " / ".join(f(m) for m in RL)  # noqa: E731   "step 200 / step 390"
    sB, sA, sC = rep(D, "sftv0", "B"), rep(D, "sftv0", "A"), rep(D, "sftv0", "C")
    r2, r9 = rep(D, "step200", "B"), rep(D, "step390", "B")
    real, v = D["rep"]["real clip"], D["v3"]
    vr, vs, v2, v9 = v["real clip"], v["sftv0"], v["step200"], v["step390"]
    ca, ba, bc = ({m: diff(D, f"{m}: {c}") for m, *_ in MODELS} for c in ("C - A", "B - A", "B - C"))
    sc = diff(D, "sftv0 - base, C")
    vsft = {(m, k): diff(D, f"{m} - sftv0, {k}") for m in RL for k, _ in KINDS}
    b1 = D["seed"]["bar1"]
    eg = D["examples"]
    kinds = [example_kind(e["runs"][("sftv0", "B")]) for e in eg]
    gain = {m: rep(D, m, "B")["loops"] * (rep(D, m, "B")["pass20_loops"] - rep(D, m, "B")["pass20_rest"])
            for m in ("sftv0",) + RL}
    times = int(min(rep(D, m, "B")["loops"] for m in RL) / real["loops"])  # "still N times real music or more"
    rl_other = [run(D, m, k)["other"] for m in RL for k in "AC"]  # chance levels without the text opening
    bs_other = [run(D, m, k)["other"] for m in ("base", "sftv0") for k in "AC"]
    others = ("range", "polyphony", "intervals")
    s9p, s9r = D["std"]["step390"]["pitch"], D["std"]["step390"]["repeat"]
    s2p, s2r = D["std"]["step200"]["pitch"], D["std"]["step200"]["repeat"]
    d9 = D["paired"]["step390 - sftv0"]
    rb = D["rbins"]

    # statements of the text, checked against the numbers
    check(sB["loops"] > 5 * real["loops"] and max(sC["loops"], rep(D, "base", "C")["loops"]) < 2 * real["loops"],
          "the text opening loops far more than real music; the token opening about as often")
    check(sB["pitches"] < real["pitches"] and sB["pc"] < real["pc"], "the text opening uses fewer pitches")
    check(all(rep(D, m, k)["pass20_loops"] > rep(D, m, k)["pass20_rest"] for m, _, _ in MODELS for k, _ in KINDS
              if rep(D, m, k)["n_loops"] >= MIN_GROUP), "looping outputs pass more in every group")
    check(all(abs(rep(D, m, k)["pass20"] - run(D, m, k)["pass"]) < 1e-9 for m, _, _ in MODELS for k, _ in KINDS),
          "the repetition check counts the same samples as the scoring")
    check(all(ca[m]["all"]["20"][1] > 0 for m in ("base", "sftv0")) and all(sc["all"][s][1] > 0 for s in ("10", "20", "30")),
          "the token opening helps both models; the SFT model beats the original model with it at every stop")
    check(ba["base"]["all"]["20"][2] < 0, "the text opening hurts the original model")
    check(kinds.count("ok") == 0, "no text-opening example sounds like normal music")
    # the RL checkpoints in the opening-bar test
    check(all(r20(m, "A") > 2 * r20("sftv0", "A") and fam(m, "A", "key") > 0.95 for m in RL),
          "without an opening RL passes more than twice as often as SFT, the key nearly always met")
    check(all(vsft[m, k]["fam20"]["key"][0] > 3 * max(vsft[m, k]["fam20"][f][0] for f in others) for m in RL for k in "AC"),
          "RL's gain over SFT is mostly the key")
    check(all(fam(m, "A", "range") > fam("sftv0", "A", "range") for m in RL), "RL also meets the range more often")
    check(max(abs(ca[m]["all"]["20"][0]) for m in RL) < 0.5 * min(ca[m]["all"]["20"][0] for m in ("base", "sftv0")),
          "the token opening helps RL little")
    check(all(abs(ca[m]["fam20"]["key"][0]) < 2 and ca[m]["fam20"]["range"][1] > 0 and ca[m]["fam20"]["polyphony"][1] > 0
              for m in RL), "for RL the token opening no longer helps with the key, still with range and polyphony")
    check(all(diff(D, f"{m} - {b}, C")["all"][s][1] > 0 for m in RL for b in ("sftv0", "base") for s in ("10", "20", "30")),
          "with the token opening RL beats SFT and the original model at every stop")
    check(all(0 < vsft[m, "B"]["all"]["20"][0] < 5 and fam(m, "B", "key") > fam("sftv0", "B", "key")
              and fam(m, "B", "intervals") < fam("sftv0", "B", "intervals") for m in RL),
          "with the text opening RL is about as good as SFT: better key, slightly worse intervals")
    check(b1["sftv0_B"]["all"]["exact"] > b1["step200_B"]["all"]["exact"] > b1["step390_B"]["all"]["exact"]
          and all(b1[f"{m}_B"]["all"]["f1"] < b1["sftv0_B"]["all"]["f1"] for m in RL),
          "RL plays the given bar right less often")
    check(sB["loops"] > r2["loops"] > r9["loops"] and times >= 5 and sB["rep1_exact"] > r2["rep1_exact"] > r9["rep1_exact"]
          and all(rep(D, m, "B")["pitches"] < real["pitches"] / 1.5 for m in RL),
          "RL loops less with the text opening, still five times real music or more, with few pitches")
    check(all(rep(D, m, "C")["loops"] < real["loops"] for m in RL), "RL loops less than real music with the token opening")
    check(all(rep(D, m, "A")["pitches"] < min(sA["pitches"], real["pitches"]) for m in RL),
          "without an opening RL uses fewer pitches than SFT and real music")
    check(min(rl_other) > max(bs_other) and all(run(D, m, k)["pass"] > 2 * run(D, m, k)["other"] for m in RL for k, _ in KINDS),
          "RL's chance level is high, its pass rate more than twice that")
    check(all(gain[m] < gain["sftv0"] / 1.5 for m in RL), "looping adds less to RL's text-opening pass rate")
    check(v9["high"] < vs["high"] and d9["high"][2] < 0 and v2["strict"] < vs["strict"] and v9["strict"] < vs["strict"],
          "RL loops less, not more")
    check(v2["high"] < vr["high"] and vs["high"] < vr["high"] and v9["strict"] < vr["strict"], "all below real music")
    check(v2["pitches"] < vs["pitches"] and v9["pitches"] < vs["pitches"] < vr["pitches"], "RL uses fewer pitches")
    check(s9p[0] > 100 * v9["pass20"] - 2 and s9p[1] - 100 * vs["pass20"] < (100 * (v9["pass20"] - vs["pass20"])) / 3,
          "narrowing explains a small part of the RL gain")
    for m, val in D["official"].items():
        check(abs(val - 100 * v[m]["pass20"]) < 0.051, f"our 20 s numbers equal the benchmark's own ({m})")

    doc.title(TITLE, "给模型一首真实乐曲的第一小节，它会怎么接着写？SFT 模型在文字开头下的高分是不是来自循环？"
                     "强化学习之后的模型会不会更爱循环？2026 年 12 月 5 日。")

    doc.h2("结论")
    doc.bullets([
        f"用 MIDI token 给开头（放在生成的最前面，模型从它后面接着写），原模型和 SFT 模型都会接着写：20 秒时全部约束满足的"
        f"比例比只给提示高 {ca['base']['all']['20'][0]:.1f} / {ca['sftv0']['all']['20'][0]:.1f} 个百分点，SFT 模型比原模型"
        f"高 {sc['all']['20'][0]:.1f} 个百分点（95% 区间 [{sg(sc['all']['20'][1])}, {sg(sc['all']['20'][2])}]）。"
        "比较模型“接着写”的能力，应该用这种开头。",
        f"用文字给开头，原模型读不懂（第一小节写对的 F1 {p1(b1['base_B']['all']['f1'])}%），SFT 模型读得懂"
        f"（{p1(b1['sftv0_B']['all']['f1'])}%）。SFT 模型 20 秒时全部满足 {p1(r20('sftv0', 'B'))}%，但 {p1(sB['loops'])}% "
        f"的输出在循环第一小节（原曲 {p1(real['loops'])}%），只用 {sB['pitches']:.0f} 个音高（原曲 {real['pitches']:.0f} 个）。"
        "这个高分有相当一部分来自循环，不能算作写得更好。",
        f"强化学习之后（第 200 / 390 步；队友的基准 v3 配方，从 SFT 模型出发，奖励只看调和音域），只给提示就有 "
        f"{two(lambda m: p1(r20(m, 'A')))}% 全部满足（SFT 模型 {p1(r20('sftv0', 'A'))}%），主要来自调：满足调的比例从 "
        f"{p1(fam('sftv0', 'A', 'key'))}% 升到 {two(lambda m: p1(fam(m, 'A', 'key')))}%。开头小节原来主要帮的就是调，所以 "
        f"token 开头对它们帮助很小（{two(lambda m: sg(ca[m]['all']['20'][0]))} 个百分点）；用 token 开头比较，它们比 SFT "
        f"模型高 {two(lambda m: format(vsft[m, 'C']['all']['20'][0], '.1f'))} 个百分点。",
        f"文字开头下，强化学习的模型循环得少了（{two(lambda m: p1(rep(D, m, 'B')['loops']))}% 的输出，SFT 模型 "
        f"{p1(sB['loops'])}%），但仍是原曲的 {times} 倍以上；照着文字把第一小节写得全对的也少了"
        f"（{two(lambda m: p1(b1[m + '_B']['all']['exact']))}%，SFT 模型 {p1(b1['sftv0_B']['all']['exact'])}%）。全部满足 "
        f"{two(lambda m: p1(r20(m, 'B')))}%，和 SFT 模型差不多。",
        f"在基准 v3 上（没有开头小节），强化学习之后的输出也没有更爱循环：重复度 ≥ 0.8 的输出从 {p1(vs['high'])}% 变成 "
        f"{p1(v2['high'])}% / {p1(v9['high'])}%（原曲 {p1(vr['high'])}%）。变化在于用的音高变少（中位数 "
        f"{vs['pitches']:.0f} → {v2['pitches']:.0f} / {v9['pitches']:.0f}，原曲 {vr['pitches']:.0f}），"
        "但通过率的提高大部分不是靠这个。",
    ])

    doc.h2("1  测了什么，用了哪些模型")
    doc.para("队友的基准给模型一段风格描述，加上 1–4 条约束（调、音域、同时发声数、禁用音程），看生成的音乐满不满足。"
             "这份报告分三部分：")
    doc.bullets([
        "第一部分：在提示后面附上一首真实乐曲的第一小节（文字写法，或 MIDI token），约束满足率怎么变；原模型、SFT 模型和"
        "强化学习之后的模型对比。",
        "第二部分：SFT 模型在文字开头下分数很高，是不是因为它在循环这一小节；强化学习之后还循环不循环。",
        "第三部分：在基准 v3 上（没有开头小节），强化学习之后的模型是不是更爱循环、更单调。",
    ])
    doc.table(["名称", "是什么"], [
        ["原模型", "MIDI-LLM 原版（Llama 3.2 1B，词表里加了 MIDI token）。"],
        ["SFT 模型", "我们的微调（之前英文图里的 ABC → MIDI SFT）：在原模型上用 LoRA 训练“把音符写成文字 → 生成对应的 "
                    "MIDI”，有单声部和多声部两种文字写法；另外混入 10% 原任务的数据（风格描述 → MIDI），保住原来的能力。"
                    "音符文字的训练样本都是写完文字里的音就输出结束符（原任务的数据没有结束符）。"],
        ["RL 第 200 步、第 390 步", "强化学习（GRPO，用基准 v3 的提示，没有开头小节），配方和队友的 rl_v3_keyrange 完全"
                                 "相同，只是起点换成 SFT 模型。奖励只看调和音域两类约束，同时发声数和禁用音程不计分。"
                                 "第 200 步是和队友对齐的比较点；之后继续练到第 400 步，取第 390 步。"],
    ], [0.2, 0.8], "ll")

    doc.h2("2  第一部分：开头小节测试")
    doc.h3("2.1  题目")
    doc.para(f"题目来自队友 Constraint SFT 的提示文件（sft_v5_prompts.jsonl）。这些提示的约束值是从对应乐曲开头的 2,046 个 "
             f"token 算出来的，这一段满足全部约束；开头小节就在这一段里，所以给定的开头小节本身也满足约束。我们只用 2,046 "
             f"个 token、带约束的行（{F['rows']:,} 行），去掉 SFT 模型训练时用过的乐曲（{F['trained']:,} 行），每首乐曲只用"
             f"一次，15 种约束组合各抽 {D['per_combo']} 题，共 {n:,} 题。")
    sb = D["start_bar"]
    doc.para(f"开头小节：乐曲从开头起必须是 4/4 拍、速度不变；在第 1–4 小节里取第一个有音高的小节（{sb[1]} 题是第 1 小节，"
             f"{sb[2]} 题第 2，{sb[3]} 题第 3，{sb[4]} 题第 4），平移到 0 秒，至少 4 个音。抽到的 {F['tried']:,} 首里有 "
             f"{F['passed']:,} 首符合条件；不合格的主要原因是开头不是 4/4 拍（{F['not44']} 首）和开头小节不到 4 个音"
             f"（{F['few']} 首）。")
    doc.para("每题三种提示，B 和 C 给的音完全相同：", keep=True)
    doc.bullets([
        "A 只给提示：风格描述 + 约束句，和基准一样。",
        f"B 文字开头：提示后面接这一小节的文字写法，和 SFT 模型训练时的写法相同（多声部 {D['formats']['MT']:,} 题，"
        f"单声部 {D['formats']['L1']} 题）。",
        "C token 开头：提示不变，把这一小节的 MIDI token 直接放在生成的最前面，模型从它后面接着写。",
    ])
    one = next(e["item"] for e in eg if e["item"]["bar_format"] == "L1")
    multi = next(e["item"] for e in eg if e["item"]["bar_format"] == "MT")
    tok, txt = seed_notes(one), text_notes(one)
    check(len(tok) == len(txt) and all(i == 0 for _, _, i, _ in tok)
          and all(p == name_to_pitch(nm) and abs(o - t) < 0.006 and abs(d - u) < 0.006
                  for (o, d, _, p), (nm, t, u, _, _) in zip(tok, txt)),
          "the token opening of the example is the bar of its text opening, on piano")
    lead(doc, f"同一道单声部题（约束：{combo_zh(one['combo'])}）的三种提示。三种前面都有基准固定的英文开场白（这里省略），"
              "提示后面是 MIDI 开始符，模型从那里开始写 MIDI token：")
    groups = " | ".join(" ".join(map(str, one["seed_tokens"][i:i + 3])) for i in range(0, len(one["seed_tokens"]), 3))
    doc.examples([("A  只给提示", one["prompt"]),
                  ("B  文字开头：提示 + 这一小节的文字（音名@第几拍（时值，单位是拍））", f"{one['prompt']} {one['bar_text']}"),
                  (f"C  token 开头：提示和 A 相同；第二行是放在 MIDI 开始符后面的 {len(one['seed_tokens'])} 个 token",
                   f"{one['prompt']}\n{groups}")])
    lens = [d for _, d, _, _ in tok]
    beats = [u for *_, u in txt]
    lens_s = f"各长 {lens[0]:.2f} 秒" if len(set(lens)) == 1 else "长 " + "、".join(f"{d:.2f}" for d in lens) + " 秒"
    beats_s = f"各 {beats[0]:g} 拍" if len(set(beats)) == 1 else "、".join(f"{u:g}" for u in beats) + " 拍"
    names = "、".join(nm for nm, *_ in txt)
    onsets = "、".join(f"{o:.2f}" for o, *_ in tok)
    at = "、".join(f"{b:g}" for *_, b, _ in txt)
    doc.para(f"C 里每 3 个 token 是一个音：起点、10000 + 时值（两者的单位都是 10 毫秒）、11000 + 128 × 乐器 + 音高"
             f"（在模型的词表里都再加 128,256）。这里是钢琴的 {names}，起点 {onsets} 秒，{lens_s}，就是 B 文字里的那一小节"
             f"（{one['bpm']} BPM，第 {at} 拍，{beats_s}）。")
    doc.example("多声部题的 B 用另一种文字写法（另一道题的开头小节，节选）", excerpt(multi["bar_text"]))

    doc.h3("2.2  生成和打分")
    doc.bullets([
        "生成：四个模型都用队友基准的 vLLM 生成脚本和设置：每条 2,046 个新 token、不按时间停、温度 1.0、top-p 0.98、top-k 50、"
        "每题 1 个样本、seed 0；只允许 MIDI token，不能输出结束符。C 的输出里包含给定的开头小节。",
        "打分：队友基准按停止时间的打分：在 10、20、30 秒处截断，看全部约束是否满足。“随机水平”是同一条输出拿另一题的约束"
        "来打分。下面的数都含开头小节；只算开头小节之后的部分，结论一样。",
        "第一小节写得对不对：把输出的第一小节和给定小节逐音比较（起音对齐到 1/16 拍），算 F1；“全对”是每个音都对上。",
    ])

    doc.h3("2.3  结果")
    doc.chart(draw_seed_pass, H_PASS, D)
    rows = []
    for m, lab, _ in MODELS:
        for k, kl in KINDS:
            rows.append([lab, f"{k} {kl}"] + [f"{p1(run(D, m, k, s)['pass'])}（{p1(run(D, m, k, s)['other'])}）"
                                              for s in ("10", "20", "30")] + [p1(fam(m, k, f)) for f, _ in FAMS])
    lead(doc, "前三栏是全部约束满足的比例（%），括号里是随机水平；后四栏是 20 秒时各类约束满足的比例（%），只算有这类"
              "约束的题：")
    doc.table(["模型", "提示", "10 秒", "20 秒", "30 秒"] + [zh for _, zh in FAMS], rows,
              [0.125, 0.125, 0.12, 0.12, 0.12, 0.08, 0.08, 0.13, 0.1], "llrrrrrrr", size=7.6)
    doc.para(f"token 开头对原模型和 SFT 模型的帮助一样大：20 秒时比只给提示高 {ca['base']['all']['20'][0]:.1f} / "
             f"{ca['sftv0']['all']['20'][0]:.1f} 个百分点（10 秒时 {ca['base']['all']['10'][0]:.1f} / "
             f"{ca['sftv0']['all']['10'][0]:.1f}，30 秒还剩 {ca['base']['all']['30'][0]:.1f} / "
             f"{ca['sftv0']['all']['30'][0]:.1f}）。帮助主要来自调：满足调的比例高 {ca['base']['fam20']['key'][0]:.1f} / "
             f"{ca['sftv0']['fam20']['key'][0]:.1f} 个百分点（开头小节本来就在这个调里）。用 token 开头时，SFT 模型比原模型"
             f"在 10 / 20 / 30 秒高 {sc['all']['10'][0]:.1f} / {sc['all']['20'][0]:.1f} / {sc['all']['30'][0]:.1f} 个百分点，"
             "区间都不含 0。")
    lo_hi = lambda xs: f"{min(xs):.0f}–{max(xs):.0f}"  # noqa: E731
    doc.para(f"强化学习之后的两个模型（第 200 / 390 步），只给提示就有 {two(lambda m: p1(r20(m, 'A')))}% 全部满足，是 SFT "
             f"模型（{p1(r20('sftv0', 'A'))}%）的两倍多。主要来自调：满足调的比例 {two(lambda m: p1(fam(m, 'A', 'key')))}%"
             f"（SFT 模型 {p1(fam('sftv0', 'A', 'key'))}%）；音域也升了（{two(lambda m: p1(fam(m, 'A', 'range')))}%，SFT 模型 "
             f"{p1(fam('sftv0', 'A', 'range'))}%）。token 开头对它们帮助很小（和只给提示相比 "
             f"{two(lambda m: ci(ca[m]['all']['20']))} 个百分点）：调已经几乎都满足，开头小节在调上帮不上忙了，剩下的帮助在音域"
             f"和同时发声数上（各 {lo_hi([ca[m]['fam20'][f][0] for m in RL for f in ('range', 'polyphony')])} 个百分点）。"
             f"用 token 开头时，它们比 SFT 模型高 {two(lambda m: format(vsft[m, 'C']['all']['20'][0], '.1f'))} 个百分点，"
             f"比原模型高 {two(lambda m: format(diff(D, m + ' - base, C')['all']['20'][0], '.1f'))}，10 / 20 / 30 秒的区间都不含 0。")
    doc.para(f"文字开头：原模型读不懂文字写法，第一小节写对的 F1 只有 {p1(b1['base_B']['all']['f1'])}%，全部满足反而比"
             f"只给提示低 {-ba['base']['all']['20'][0]:.1f} 个百分点。SFT 模型把这一小节写对的 F1 是 "
             f"{p1(b1['sftv0_B']['all']['f1'])}%（全对 {p1(b1['sftv0_B']['all']['exact'])}%；多声部 "
             f"{p1(b1['sftv0_B']['MT']['f1'])}% / {p1(b1['sftv0_B']['MT']['exact'])}%，单声部 "
             f"{p1(b1['sftv0_B']['L1']['f1'])}% / {p1(b1['sftv0_B']['L1']['exact'])}%），全部满足 {p1(r20('sftv0', 'B'))}%，"
             f"比 token 开头还高 {bc['sftv0']['all']['20'][0]:.1f} 个百分点。")
    doc.para(f"强化学习的模型也读得懂文字，但照着写对的少了：F1 {two(lambda m: p1(b1[m + '_B']['all']['f1']))}%，全对 "
             f"{two(lambda m: p1(b1[m + '_B']['all']['exact']))}%。全部满足 {two(lambda m: p1(r20(m, 'B')))}%，只比 SFT 模型高 "
             f"{two(lambda m: format(vsft[m, 'B']['all']['20'][0], '.1f'))} 个百分点：调更好"
             f"（{two(lambda m: p1(fam(m, 'B', 'key')))}%，SFT 模型 {p1(fam('sftv0', 'B', 'key'))}%），禁用音程略差"
             f"（{two(lambda m: p1(fam(m, 'B', 'intervals')))}%，SFT 模型 {p1(fam('sftv0', 'B', 'intervals'))}%）。")
    key_other = [run(D, m, k)["type"]["key"]["shuffled"] for m in ("base", "sftv0") for k, _ in KINDS
                 if (m, k) != ("sftv0", "B")]
    doc.para(f"但 SFT 模型文字开头的高分有几处可疑：随机水平也翻了一倍（20 秒 {p1(run(D, 'sftv0', 'B')['other'])}%，只给提示"
             f"时 {p1(run(D, 'sftv0', 'A')['other'])}%），说明输出本身就容易满足任意约束；拿别的题的调来打分也有 "
             f"{p1(run(D, 'sftv0', 'B')['type']['key']['shuffled'])}% 能过（原模型和 SFT 模型的其他组合在 "
             f"{p1(min(key_other))}–{p1(max(key_other))}% 之间）；10 秒内有音高的音只有 "
             f"{run(D, 'sftv0', 'B', '10')['pitched_median']:.0f} 个（中位数），原模型只给提示时是 "
             f"{run(D, 'base', 'A', '10')['pitched_median']:.0f} 个。所以做了第二部分的重复检查。强化学习的模型随机水平也高："
             f"只给提示和 token 开头时 {p1(min(rl_other))}–{p1(max(rl_other))}%（原模型和 SFT 模型 {p1(min(bs_other))}–"
             f"{p1(max(bs_other))}%），这和它们用的音高少一致（见第二部分）；但它们的实际满足率都是随机水平的两倍以上。")
    lead(doc, "20 秒时全部约束满足的差（百分点），方括号是 95% 区间（按题目配对重抽 1,000 次）。同一个模型，不同提示：")
    doc.table(["模型", "C − A", "B − A", "B − C"],
              [[lab] + [ci(diff(D, f"{m}: {c}")["all"]["20"]) for c in ("C - A", "B - A", "B - C")] for m, lab, _ in MODELS],
              [0.22, 0.26, 0.26, 0.26], "lrrr")
    lead(doc, "同一种提示，不同模型：")
    doc.table(["比较"] + [f"{k} {kl}" for k, kl in KINDS],
              [[name] + [ci(diff(D, f"{cmp}, {k}")["all"]["20"]) for k, _ in KINDS]
               for name, cmp in (("SFT 模型 − 原模型", "sftv0 - base"), ("RL 第 200 步 − SFT 模型", "step200 - sftv0"),
                                 ("RL 第 390 步 − SFT 模型", "step390 - sftv0"),
                                 ("RL 第 390 步 − 第 200 步", "step390 - step200"))],
              [0.25, 0.25, 0.25, 0.25], "lrrr")

    doc.h2("3  第二部分：文字开头是不是在循环")
    doc.h3("3.1  方法")
    doc.para("取每条输出的前 30 秒，按给定小节的长度切成小节（第 1 小节从 0 秒开始），起音对齐到 1/16 拍，只看有音高的音"
             "（不算鼓）。把后面每个小节和第 1 小节比，音的重合度（F1）≥ 0.8 就算重复第 1 小节；一半以上的后续小节都重复"
             "第 1 小节，这条输出就算在循环。另外统计和第 1 小节一模一样的小节、和前面任一小节一模一样的小节、空小节、用到"
             "的音高数和音级数，以及连续 4 个音高的组合里有多少是重复的。")
    doc.para(f"真实音乐本来也会重复，所以对同样 {n:,} 首乐曲从给定小节开始的真实音乐做同样的统计，作为参照（4/4 拍的段落"
             f"结束就停，{D['real_stopped']} 首不满 30 秒）。")
    doc.h3("3.2  结果")
    doc.chart(draw_seed_loops, H_LOOPS, D)
    rows = [["原曲"] + [p1(real[k]) for k in ("loops", "rep1", "rep1_exact", "self_rep", "empty")]
            + [f"{real['pitches']:.0f}", f"{real['pc']:.0f}", p1(real["ngram4"])]]
    for m, lab, _ in MODELS:
        for k, _ in KINDS:
            s = rep(D, m, k)
            rows.append([f"{lab} {k}"] + [p1(s[x]) for x in ("loops", "rep1", "rep1_exact", "self_rep", "empty")]
                        + [f"{s['pitches']:.0f}", f"{s['pc']:.0f}", p1(s["ngram4"])])
    lead(doc, "比例是 %（对所有输出取平均），音高数、音级数是中位数：")
    doc.table(["", "循环的输出", "后续小节重复第 1 小节", "和第 1 小节一模一样", "和前面某小节一模一样", "空小节",
               "音高数", "音级数", "4 音组重复"], rows, [0.16, 0.105, 0.12, 0.12, 0.12, 0.08, 0.08, 0.08, 0.135],
              "lrrrrrrrr", size=7.8)
    doc.para(f"SFT 模型在文字开头下有 {p1(sB['loops'])}% 的输出在循环，原曲只有 {p1(real['loops'])}%；{p1(sB['rep1'])}% "
             f"的后续小节重复第 1 小节，{p1(sB['rep1_exact'])}% 和它一模一样。音乐也变得单调：只用 {sB['pitches']:.0f} "
             f"个音高、{sB['pc']:.0f} 个音级（原曲 {real['pitches']:.0f}、{real['pc']:.0f}），连续 4 个音的组合有 "
             f"{p1(sB['ngram4'])}% 是重复的（原曲 {p1(real['ngram4'])}%）。token 开头时循环的比例（原模型 "
             f"{p1(rep(D, 'base', 'C')['loops'])}%，SFT 模型 {p1(sC['loops'])}%）和原曲接近。")
    doc.para(f"强化学习之后，文字开头下循环的输出少了：第 200 步 {p1(r2['loops'])}%，第 390 步 {p1(r9['loops'])}%（SFT 模型 "
             f"{p1(sB['loops'])}%）；和第 1 小节一模一样的后续小节从 {p1(sB['rep1_exact'])}% 降到 {p1(r2['rep1_exact'])}% / "
             f"{p1(r9['rep1_exact'])}%。但循环的输出仍是原曲的 {times} 倍以上，用的音高也还是很少（{r2['pitches']:.0f} / "
             f"{r9['pitches']:.0f} 个，原曲 {real['pitches']:.0f} 个）。token 开头时它们几乎不循环（{two(lambda m: p1(rep(D, m, 'C')['loops']))}%，比原曲还少）。"
             f"只给提示时，它们用的音高（{two(lambda m: format(rep(D, m, 'A')['pitches'], '.0f'))} 个）比 SFT 模型"
             f"（{sA['pitches']:.0f} 个）和原曲都少，和第三部分在基准 v3 上看到的一样。")
    rows = []
    for m, lab, _ in MODELS:
        for k, kl in KINDS:
            s = rep(D, m, k)
            if s["n_loops"] >= MIN_GROUP:
                rows.append([f"{lab} {k} {kl}", f"{s['n_loops']}", p1(s["pass20_loops"]), p1(s["pass20_rest"]),
                             p1(s["pass20"])])
    lead(doc, f"20 秒全部约束满足的比例（%），只列循环的输出至少 {MIN_GROUP} 条的组（其他组都不到 {MIN_GROUP} 条）：")
    doc.table(["", "循环的条数", "循环的", "其余的", "全部"], rows, [0.32, 0.17, 0.17, 0.17, 0.17], "lrrrr")
    doc.para(f"每一组都是循环的输出过得多：重复一个本来就满足约束的小节不会出错，而打分不罚重复。按这个拆，SFT 模型文字"
             f"开头比只给提示高出的 {ba['sftv0']['all']['20'][0]:.1f} 个百分点（20 秒）里，约 {100 * gain['sftv0']:.1f} 个直接"
             f"来自循环：循环的输出占 {p1(sB['loops'])}%，比其余的多过 {100 * (sB['pass20_loops'] - sB['pass20_rest']):.1f} "
             f"个百分点。其余 {p1(1 - sB['loops'])}% 的输出也过了 {p1(sB['pass20_rest'])}%，但它们也不像正常音乐，"
             f"见下面的样例。强化学习的模型循环的少，这一项也小（约 {two(lambda m: format(100 * gain[m], '.1f'))} 个百分点）。")
    doc.chart(draw_pianoroll, H_ROLL, D)
    cols = (("sftv0", "B"),) + tuple((m, "B") for m in RL) + (("sftv0", "C"),)
    rows = [[combo_zh(e["item"]["combo"]), f"{rep1_count(e['real'])} / {later_bars(e['real'])}"]
            + [example_cell(e["runs"][c]) for c in cols] for e in eg]
    lead(doc, f"随机挑的 {len(eg)} 道试听题。各栏是“重复第 1 小节的后续小节 / 后续小节”和类别（定义见表下）：")
    doc.table(["题目的约束", "原曲", "SFT 模型\n文字开头"] + [f"{lab}\n文字开头" for m, lab, _ in MODELS if m in RL]
              + ["SFT 模型\ntoken 开头"], rows, [0.2, 0.1, 0.175, 0.175, 0.175, 0.175], "lrrrrr", size=7.8)
    names = {"loop1": "循环第 1 小节", "cycle": "在几个小节之间来回重复", "sparse": "很稀或大半是空的",
             "bad": "坏到转不成 MIDI"}
    parts = [f"{kinds.count(k)} 条{v}" for k, v in names.items() if kinds.count(k)]
    rl_ok = two(lambda m: str(sum(example_kind(e["runs"][(m, "B")]) == "ok" for e in eg)))
    all_loop = [combo_zh(e["item"]["combo"]) for e in eg
                if all(example_kind(e["runs"][(m, "B")]) == "loop1" for m in ("sftv0",) + RL)]
    tail = f"；但有 {len(all_loop)} 道题（{'、'.join(all_loop)}）三个模型都在循环第 1 小节" if all_loop else ""
    doc.para("类别：循环指一半以上的后续小节重复第 1 小节；来回重复指一半以上的小节和前面某个小节一模一样；稀指一半以上"
             f"的小节是空的，或 30 秒不到 100 个音；正常指都不是。这 {len(eg)} 道题里，SFT 模型文字开头的输出没有一条像正常"
             f"音乐：{'，'.join(parts)}。强化学习的模型文字开头时分别有 {rl_ok} 条正常{tail}。")
    doc.h3("3.3  可能的原因")
    doc.para(f"SFT 模型训练时，音符文字 → MIDI 的样本都是把文字里的音写完就输出结束符；在测试集上采样生成，单声部 "
             f"{D['eos']['l1']:.1f}%、多声部 {D['eos']['mt']:.1f}% 的输出以结束符收尾。基准的生成设置不允许结束符，"
             "SFT 模型写完给定的那一小节后只能继续写，最省事的就是重复它。强化学习时生成同样不允许结束符，模型练的就是一直"
             "写满 2,046 个 token，这可能是它在文字开头下循环变少的原因。这些都是推断，没有做允许结束符的对照实验。")

    doc.h2("4  第三部分：强化学习之后会不会更爱循环")
    doc.h3("4.1  数据")
    off = D["official"]
    agree = ("我们算出的 20 秒全部满足（" + "，".join(f"{lab} {100 * v[m]['pass20']:.1f}%" for m, lab, *_ in V3)
             + "）和队友打分脚本的结果完全一致。") if len(off) == len(V3) else ""
    doc.para(f"队友基准 v3 的全部 {D['v3_n']['sftv0']:,} 题（风格描述 + 约束，约束的值随机抽取，和乐曲无关）。四个模型"
             f"各生成一次，设置和第一部分相同。{agree}")
    doc.h3("4.2  方法：不知道小节多长，怎么量循环")
    doc.para("基准题没有给定的开头小节，不知道小节多长，所以换一个不需要小节长度的量，叫“重复度”：取前 30 秒有音高的音"
             "（同一时刻同一音高只算一次），把整段往后平移 1–10 秒之间的每个周期（步长 10 毫秒），看有多少音在正好一个周期"
             "之前也出现过同一个音高（误差 20 毫秒以内），取比例最高的那个周期。严格的循环是 1.0。30 秒内不到 16 个有音高的"
             "音就不算重复度（这样的输出本来也过不了基准的门槛），在下面按“不重复”处理。")
    cal = D["calib"]
    loops2 = sorted(e["runs"][("sftv0", "B")]["share"] for e in eg if example_kind(e["runs"][("sftv0", "B")]) == "loop1")
    doc.para(f"用第二部分的原曲校准：{cal['n']:,} 首原曲重复度的中位数是 {vr['repeat_median']:.2f}，{p1(vr['high'])}% ≥ "
             f"0.8，{p1(vr['strict'])}% ≥ 0.95；其中循环第 1 小节的 {cal['n_loop']} 首有 {p1(cal['loop_high'])}% ≥ 0.8，"
             f"其余的只有 {p1(cal['other_high'])}%。SFT 模型文字开头的循环样例是 "
             + "、".join(f"{x:.2f}" for x in loops2) + "。")
    doc.h3("4.3  结果")
    rows = []
    for m, lab in [("real clip", "原曲（参照）")] + [(m, lab) for m, lab, *_ in V3]:
        s = v[m]
        rows.append([lab, f"{s['repeat_median']:.2f}", p1(s["high"]), p1(s["strict"]), f"{s['pitches']:.0f}",
                     f"{s['pc']:.0f}", f"{s['span']:.0f}", p1(s["ngram4"]), "–" if s.get("drums") is None else p1(s["drums"]),
                     "–" if s.get("pass20") is None else p1(s["pass20"])])
    lead(doc, "比例是 %；“≥ 0.8”“≥ 0.95”是重复度达到这个值的输出占比；音高数、音级数、跨度（半音）是中位数；"
              "原曲没有鼓：")
    doc.table(["", "重复度中位数", "≥ 0.8", "≥ 0.95", "音高数", "音级数", "跨度", "4 音组重复", "鼓音",
               "20 秒全部满足"], rows, [0.15, 0.13, 0.075, 0.08, 0.08, 0.08, 0.07, 0.11, 0.07, 0.155],
              "lrrrrrrrrr", size=7.8)
    doc.para(f"强化学习没有让输出更爱循环。重复度 ≥ 0.8 的输出：SFT 模型 {p1(vs['high'])}%，第 200 步 {p1(v2['high'])}%，"
             f"第 390 步 {p1(v9['high'])}%；接近严格循环（≥ 0.95）的从 {p1(vs['strict'])}% 降到 {p1(v2['strict'])}% / "
             f"{p1(v9['strict'])}%，都低于原曲。平均的重复程度略升（重复度中位数 {vs['repeat_median']:.2f} → "
             f"{v2['repeat_median']:.2f} / {v9['repeat_median']:.2f}，连续 4 个音的重复组合 {p1(vs['ngram4'])}% → "
             f"{p1(v2['ngram4'])}% / {p1(v9['ngram4'])}%），但仍低于原曲（{vr['repeat_median']:.2f}、{p1(vr['ngram4'])}%），"
             "是在往原曲的水平靠。")
    rows = [[name] + [ci100(D["paired"][k][x]) for x in ("high", "strict", "pass20")]
            for name, k in (("SFT 模型 − 原模型", "sftv0 - original"), ("RL 第 200 步 − SFT 模型", "step200 - sftv0"),
                            ("RL 第 390 步 − SFT 模型", "step390 - sftv0"), ("RL 第 390 步 − 第 200 步", "step390 - step200"))]
    lead(doc, "差（百分点），方括号是 95% 区间（按题目配对重抽 1,000 次）：")
    doc.table(["比较", "重复度 ≥ 0.8", "≥ 0.95", "20 秒全部满足"], rows, [0.28, 0.24, 0.24, 0.24], "lrrr")
    pb = D["pbins"]
    doc.para(f"变化在于用的音高变少：音高数中位数 {vs['pitches']:.0f} → {v2['pitches']:.0f} / {v9['pitches']:.0f}"
             f"（原曲 {vr['pitches']:.0f}，原模型 {v['original']['pitches']:.0f}），音域跨度 {vs['span']:.0f} → "
             f"{v2['span']:.0f} / {v9['span']:.0f} 个半音（原曲 {vr['span']:.0f}）；用到 25 个以上音高的输出从 "
             f"{p1(pb['sftv0'][-1]['share'])}% 降到 {p1(pb['step200'][-1]['share'])}% / {p1(pb['step390'][-1]['share'])}%"
             f"（原曲 {p1(pb['real clip'][-1]['share'])}%）。")
    doc.chart(draw_rl_bins, H_BINS, D)
    lead(doc, "每格：这一档的输出占比 %，括号里是它们 20 秒全部满足的比例 %（图里只画至少 20 条输出的档）。"
              "上表按前 30 秒用到的音高数分档，下表按重复度分档：")
    for key, edges, what in (("pbins", PITCH_BINS, "音高数"), ("rbins", REPEAT_BINS, "重复度")):
        rows = []
        for m, lab in [("real clip", "原曲（参照）")] + [(m, lab) for m, lab, *_ in V3]:
            cells = [f"{p1(b['share'])}" + ("" if b["pass"] is None else f"（{p1(b['pass'])}）") for b in D[key][m]]
            if key == "rbins":
                cells.append(p1(1 - sum(b["share"] for b in D[key][m])))
            rows.append([lab] + cells)
        head = [what] + [lab for *_, lab in edges] + (["不到 16 个音"] if key == "rbins" else [])
        widths = [0.2] + [0.8 / len(edges)] * len(edges) if key == "pbins" else [0.2] + [0.13] * len(edges) + [0.15]
        doc.table(head, rows, widths, "l" + "r" * (len(head) - 1), size=7.8)
    lo_r = min(b["pass"] for m in ("step200", "step390") for b in rb[m] if b["pass"] is not None and b["n"] >= 20)
    hi_r = max(b["pass"] for m in ("step200", "step390") for b in rb[m] if b["pass"] is not None and b["n"] >= 20)
    doc.para(f"但通过率的提高大部分不是靠音高变少，也不是靠循环。音高数相同的输出里，强化学习的模型也过得多：17–24 个"
             f"音高（最接近原曲的一档）时，SFT 模型 {p1(pb['sftv0'][3]['pass'])}%，第 390 步 {p1(pb['step390'][3]['pass'])}%。"
             f"把第 390 步的各档通过率按 SFT 模型的音高数分布重新加权，全部满足仍有 {s9p[0]:.1f}%（实际 "
             f"{p1(v9['pass20'])}%）；反过来，用 SFT 模型各档的通过率套到第 390 步的分布上，只从 {p1(vs['pass20'])}% "
             f"升到 {s9p[1]:.1f}%，也就是音高变少最多解释约 {s9p[1] - 100 * vs['pass20']:.1f} 个百分点（总共提高 "
             f"{100 * (v9['pass20'] - vs['pass20']):.1f}）。第 200 步是 {100 * v2['pass20'] - s2p[0]:.1f}–"
             f"{s2p[1] - 100 * vs['pass20']:.1f} 个百分点（总共提高 {100 * (v2['pass20'] - vs['pass20']):.1f}）。按重复度"
             f"分档做同样的计算，重复最多解释 {max(s2r[1] - 100 * vs['pass20'], s9r[1] - 100 * vs['pass20'], 100 * v2['pass20'] - s2r[0], 100 * v9['pass20'] - s9r[0]):.1f} "
             f"个百分点。SFT 模型的通过率随重复度上升（{p1(rb['sftv0'][0]['pass'])}% → {p1(rb['sftv0'][-1]['pass'])}%），"
             f"强化学习的模型各档都在 {p1(lo_r)}–{p1(hi_r)}% 之间。")
    few = {m: v[m]["few_notes"] for m, *_ in V3}
    doc.para(f"另外：第 390 步鼓音占全部音的 {p1(v9['drums'])}%，比 SFT 模型（{p1(vs['drums'])}%）和第 200 步"
             f"（{p1(v2['drums'])}%）都多。30 秒内不到 16 个有音高的音的输出，SFT 模型有 {few['sftv0']} 条"
             f"（{p1(few['sftv0'] / D['v3_n']['sftv0'])}%），强化学习之后只有 {few['step200']} / {few['step390']} 条。")

    check(all(0.5 * vsft[m, "A"]["all"]["20"][0] < vsft[m, "C"]["all"]["20"][0] < vsft[m, "A"]["all"]["20"][0] for m in RL),
          "most of RL's gain stays with a real opening")
    doc.h2("5  这对后续意味着什么")
    doc.bullets([
        "比较模型“接着写”的能力，用 token 开头。文字开头在不允许结束符时会让 SFT 模型循环，分数虚高；强化学习之后循环"
        "少了，但仍远多于原曲。",
        f"强化学习的提升在给了真实开头时大部分还在（只给提示时比 SFT 模型高 "
        f"{two(lambda m: format(vsft[m, 'A']['all']['20'][0], '.1f'))} 个百分点，token 开头时高 "
        f"{two(lambda m: format(vsft[m, 'C']['all']['20'][0], '.1f'))}），但几乎都在调上（奖励看的是调和音域）。要知道"
        "强化学习有没有学到调以外的东西，应该分约束类别看。",
        "约束打分不罚重复，也不罚单调：第二部分里每一组循环的输出都过得更多。目前的强化学习没有走向循环（文字开头下反而"
        "循环得少了），但在往音高更少的方向走（基准 v3 和开头小节测试里都是）。以后如果在强化学习里加入带开头的提示，"
        "最好同时看重复度和音高数。",
        "如果要用文字开头，生成时应该允许结束符，或者在文字里写明要接着写多长。",
    ])
    doc.h2("6  局限")
    doc.bullets([
        "每题只有一个样本。强化学习的两个模型是同一次训练的两个检查点，没有重复训练，看不出训练本身的波动。",
        "第三部分的原曲参照来自第一、二部分的乐曲（给定小节起 30 秒），不是 v3 题目对应的乐曲；v3 的约束是随机抽的，"
        "原曲本来也不满足。",
        "重复度把所有声部放在一起算，只看起音和音高，不看时值、力度和鼓。",
        "第一部分的约束来自乐曲本身，开头小节本来就满足约束，所以 token 开头的提升里有一部分是“提前给了一部分答案”。",
        "循环的成因（训练时有结束符，测试时不许输出）和强化学习之后循环变少的原因都是推断，没有做对照实验。",
    ])


# --------------------------------------------------------------------------- main

class _PagesToo:
    """Stands in for the PdfPages a Doc writes to: every page also goes to a PNG (to look at without a PDF viewer)."""

    def __init__(self, pdf, folder: Path):
        self.pdf, self.folder, self.k = pdf, folder, 0

    def savefig(self, fig, **kw):
        self.k += 1
        fig.savefig(self.folder / f"page{self.k:02d}.png", dpi=110, **kw)
        self.pdf.savefig(fig, **kw)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", default="runs/seedtest_rl", help="scripts/33 and 34's results (summary.json, repeat.json, examples/)")
    ap.add_argument("--items", default="data/seedtest", help="items.jsonl, build_report.md, real_bars.jsonl")
    ap.add_argument("--v3", default="runs/bench_v3/repeat", help="scripts/35's results (repeat.json, rows.jsonl)")
    ap.add_argument("--scores", default="runs/bench_v3/scores", help="the benchmark's own v3 score reports (optional)")
    ap.add_argument("--sft", default="runs/sft_v0_r10", help="the SFT model's test metrics (metrics_test_{l1,mt}.md)")
    ap.add_argument("--out", default="docs/seedtest")
    ap.add_argument("--pages", help="also write every page as a PNG to this folder (for checking the layout)")
    a = ap.parse_args(argv)
    D = load(a)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for name, draw, h in CHARTS:
            fig = plt.figure(figsize=(7.2, h + 0.4))
            fig.patch.set_facecolor(PAGE)
            draw(fig, (0.25, 0.2, 6.7, h), D)
            fig.savefig(out / name, dpi=200, facecolor=PAGE)
            plt.close(fig)
        pdf_path = out / "seedtest_report.pdf"
        with PdfPages(pdf_path) as pdf:
            if a.pages:
                Path(a.pages).mkdir(parents=True, exist_ok=True)
            doc = Doc(_PagesToo(pdf, Path(a.pages)) if a.pages else pdf, TITLE)
            build(doc, D)
            doc.close()
            info = pdf.infodict()
            info["Title"] = TITLE
            info["Subject"] = "Opening-bar test and repetition checks: original MIDI-LLM, SFT model, RL checkpoints"
            pages = doc.n
    glyphs = sorted({str(w.message) for w in caught if "Glyph" in str(w.message)})
    for m in glyphs[:5]:
        print(f"[36] warning: {m}")
    shown = pdf_path.relative_to(ROOT) if pdf_path.is_relative_to(ROOT) else pdf_path
    print(f"[36] {shown}: {pages} pages; charts {', '.join(n for n, _, _ in CHARTS)}")
    return 1 if glyphs else 0


if __name__ == "__main__":
    sys.exit(main())
