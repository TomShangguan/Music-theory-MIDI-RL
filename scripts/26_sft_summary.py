#!/usr/bin/env python
"""SFT 阶段总结，给项目外的人看：用了什么数据、数据怎么处理的、结果。

数都从项目自己的数据和报告里读（不手抄），用 matplotlib 画四张图，和文字、表一起拼成一份 A4 PDF。
正文不用内部代号。对应关系：单轨片段 = L1，多轨片段 = MT，MIDI 消息原文 = mido 写法，原任务数据 = 回放（replay），
最终模型 = sft_v0 = sft_v0_r10 ep3，只训单轨 / 只训多轨 = l1_full_shuf / mt_full ep3，原模型 = 原版 MIDI-LLM，轮 = epoch。

只读，不改任何文件：
  data/index/v0_funnel.md、windows_l1_files{,_test}.parquet           筛文件的漏斗、抽了多少文件
  data/out/{l1,mt}_v0.jsonl、{l1,mt}_test.jsonl、{l1,mt}_mido_v0.jsonl  片段的统计
  data/sft/*.jsonl、summary_replay.md、data/raw/midillm_eval_lakh_ids.txt   条数、原任务数据
  runs/sft_v0_r10/（train_summary.md、run_args.json、checkpoints.tsv、compare_*.md、metrics_test_*.md）
  runs/{l1_full,l1_full_shuf,mt_shared_e7}/compare_*.md                 数据处理上的选择
  runs/baseline/metrics_test_{l1,mt}.md（有就用）                        原模型在测试集上的成绩；没有就用验证集上的，图表里注明
  runs/degrade/degrade_check_s5d.md                                     按风格描述生成的检查
写：
  <out>/sft_summary.pdf
  <out>/fig1_pipeline.png、fig2_choices.png、fig3_test.png、fig4_caption.png（同样的四张图，200 dpi，可单独用）

  python scripts/26_sft_summary.py                 # 默认 --out docs/sft_summary
"""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import json
import re
import statistics
import sys
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FONT, MONO = "PingFang SC", "Menlo"  # macOS; PingFang has CJK, Latin, − and →
# Colours: the dataviz reference palette, light mode. Slots 1-3 (blue, orange, aqua) pass the colour-blind checks
# for all pairs; aqua is below 3:1 on white, so the chart that uses it has its numbers in a table beside it.
PAGE, INK, INK2, MUTED, GRID, BASE = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
TINT, CODE_BG = "#f0efec", "#f6f5f2"  # neutral fills: pipeline boxes, example boxes
SFT, SEP, AQUA, ORIG = "#2a78d6", "#eb6834", "#1baf7a", "#a7a59d"  # final model, one task only, multi-track only, original
A4 = (8.27, 11.69)
SEMI = 600  # PingFang SC's heaviest weight
TASKS = (("L1", "l1_full_shuf", "l1"), ("MT", "mt_full", "mt"))
TITLE = "MIDI-LLM 微调：数据与结果"

matplotlib.rcParams.update({"font.family": [FONT], "font.size": 9, "axes.unicode_minus": False,
                            "pdf.fonttype": 42, "svg.fonttype": "none"})

# --------------------------------------------------------------------------- reading the reports

NUM = r"[+\-−]?\d+(?:,\d{3})*(?:\.\d+)?"


def num(cell: str) -> float:
    """The first number in a report cell ("91.1 [88.5–93.5]" -> 91.1, "+4.4 [+2.2, +6.8] *" -> 4.4)."""
    m = re.match(r"\s*(" + NUM + ")", cell)
    if not m:
        raise SystemExit(f"[26] no number in {cell!r}")
    return float(m.group(1).replace("−", "-").replace(",", ""))


def interval(cell: str) -> tuple[float, float]:
    """The bracketed 95% interval of a report cell."""
    m = re.search(r"\[\s*(" + NUM + r")\s*[,–]\s*(" + NUM + r")\s*\]", cell)
    if not m:
        raise SystemExit(f"[26] no interval in {cell!r}")
    return tuple(float(x.replace("−", "-").replace(",", "")) for x in m.groups())


@functools.lru_cache(maxsize=None)
def md_tables(path: str) -> tuple:
    """Every markdown table of a report: ((section number or None, header, [row dicts]), ...)."""
    out, sec, cur = [], None, None
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            m = re.match(r"^## (\d+)\.", line)
            sec, cur = (int(m.group(1)) if m else None), None
            continue
        if not line.startswith("|"):
            cur = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
            continue
        if cur is None:
            cur = (sec, cells, [])
            out.append(cur)
        else:
            cur[2].append(dict(zip(cur[1], cells)))
    return tuple(out)


def row(path: str, section: int, col: str, value: str, **starts: str) -> dict:
    """The one row in ``section`` of ``path`` whose ``col`` is ``value`` and whose other columns start as given."""
    norm = lambda s: s.replace("−", "-")  # noqa: E731
    hits = [r for sec, _, rows in md_tables(path) if sec == section for r in rows
            if norm(r.get(col, "")) == norm(value) and all(r.get(k, "").startswith(v) for k, v in starts.items())]
    if len(hits) != 1:
        raise SystemExit(f"[26] {path}: {len(hits)} rows with {col} = {value!r} {starts or ''} in section {section}")
    return hits[0]


def table_rows(path: str, first_col: str) -> list[dict]:
    """Rows of every table in ``path`` whose first header cell is ``first_col``."""
    return [r for _, head, rows in md_tables(path) if head and head[0] == first_col for r in rows]


def one(rows: list[dict], what: str, pred) -> dict:
    hits = [r for r in rows if pred(r)]
    if len(hits) != 1:
        raise SystemExit(f"[26] {len(hits)} rows for {what}")
    return hits[0]


def bucket(path: str, name: str) -> tuple[int, float]:
    """(windows, exact %) of a bucket in the greedy table of a 21 report (the greedy section comes first)."""
    for _, head, rows in md_tables(path):
        if head and head[0] == "bucket":
            for r in rows:
                if r["bucket"] == name:
                    return int(num(r["windows"])), num(r["exact"])
            break
    raise SystemExit(f"[26] {path}: no bucket {name!r}")


def count_rows(path: str, split: str) -> int:
    return sum(1 for line in (ROOT / path).open(encoding="utf-8") if json.loads(line)["split"] == split)


def jsonl(path: str) -> list[dict]:
    with (ROOT / path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def parquet_rows(path: str) -> int:
    import pyarrow.parquet as pq
    return pq.read_metadata(ROOT / path).num_rows


# --------------------------------------------------------------------------- the data

EXAMPLE = "1c97a87f0a564bb9620685b2f0662b85_2"  # 3.3: a 1-bar bass window (4 notes on the grid) written both ways
FUNNEL = {"parse_ok": "能正常读取", "split": "只用 MidiCaps 的训练划分", "time_sig": "文件里出现过 4/4 拍",
          "unclosed": "没有按下后不松开的音", "duration": "时长在 10 秒到 15 分钟之间", "nondrum": "至少有一条不是鼓的轨"}


def funnel() -> dict:
    path = "data/index/v0_funnel.md"
    text = (ROOT / path).read_text(encoding="utf-8")
    m = re.search(r"files\.parquet`: ([\d,]+) rows", text)
    if not m or "10.0 s <= duration_s <= 900.0 s" not in text:  # the rule names above assume these limits
        raise SystemExit(f"[26] {path}: input count or duration limits not as expected")
    rows = table_rows(path, "#")
    if [r["rule"] for r in rows] != list(FUNNEL):
        raise SystemExit(f"[26] {path}: rules are {[r['rule'] for r in rows]}")
    steps = [{"name": FUNNEL[r["rule"]], "dropped": int(num(r["dropped here"])), "left": int(num(r["files left"])),
              "alone": int(num(r["fails this rule (alone)"]))} for r in rows]
    return {"total": int(m.group(1).replace(",", "")), "steps": steps, "kept": steps[-1]["left"],
            "test_split": steps[1]["alone"]}  # files in MidiCaps' test split


def window_stats(rows: list[dict]) -> dict:
    med = statistics.median
    a = [r["attrs"] for r in rows]
    bars = Counter(r["n_bars"] for r in rows)
    notes, text = [x["n_notes"] for x in a], [r["n_text_tokens"] for r in rows]
    bpm, parts = [x["bpm"] for x in a], [x.get("n_parts", 1) for x in a]
    return {"windows": len(rows), "files": len({r["lakh_id"] for r in rows}),
            "bars": [100 * bars[k] / len(rows) for k in (1, 2, 3, 4)],
            "notes": (med(notes), min(notes), max(notes)), "text": (med(text), max(text)),
            "bpm": (med(bpm), min(bpm), max(bpm)), "parts": (med(parts), min(parts), max(parts)),
            "messy": 100 * sum(x["win_quant"] is not None and x["win_quant"] < 0.9 for x in a) / len(rows),
            "train_neat": sum(r["split"] == "train" and x["win_quant"] is not None and x["win_quant"] >= 0.9
                              for r, x in zip(rows, a))}


def collect_data() -> dict:
    W = funnel()
    l1, mt = jsonl("data/out/l1_v0.jsonl"), jsonl("data/out/mt_v0.jsonl")
    W["l1"], W["mt"] = window_stats(l1), window_stats(mt)
    W["l1_test"], W["mt_test"] = (window_stats(jsonl(f"data/out/{t}_test.jsonl")) for t in ("l1", "mt"))
    W["sampled"] = parquet_rows("data/index/windows_l1_files.parquet")
    W["test_files"] = parquet_rows("data/index/windows_l1_files_test.parquet")
    W["eval_ids"] = sum(1 for line in (ROOT / "data/raw/midillm_eval_lakh_ids.txt").open() if line.strip())
    W["captions"] = len(jsonl("data/sft/cap_eval200.jsonl"))
    tok = {r["id"]: r["n_text_tokens"] for r in l1}
    l1_mido = jsonl("data/out/l1_mido_v0.jsonl")
    W["mido_ratio"] = statistics.median(r["n_text_tokens"] / tok[r["id"]] for r in l1_mido)
    W["example"] = {k: one(rows, f"example window {EXAMPLE}", lambda r: r["id"] == EXAMPLE)["text"]
                    for k, rows in (("note", l1), ("mido", l1_mido))}
    mt_mido = Counter(r["split"] for r in jsonl("data/out/mt_mido_v0.jsonl"))
    W["mt_mido"] = {"rows": sum(mt_mido.values()), "train": mt_mido["train"], "val": mt_mido["val"]}
    rep = one(table_rows("data/sft/summary_replay.md", "行"), "r10 train", lambda r: r["行"] == "r10 train")
    W["replay_s"] = num(rep["覆盖 s"])
    ts = (ROOT / "runs/sft_v0_r10/train_summary.md").read_text(encoding="utf-8")
    m, mins = re.search(r"trainable ([\d,]+) of ([\d,]+)", ts), re.search(r"; ([\d.]+) min;", ts)
    gpu = re.search(r"env: NVIDIA ([^|]+?) \|", ts)
    if not (m and mins and gpu):
        raise SystemExit("[26] runs/sft_v0_r10/train_summary.md: trainable / minutes / GPU not found")
    W["trainable"], W["params"] = (int(x.replace(",", "")) for x in m.groups())
    W["minutes"], W["gpu"] = float(mins.group(1)), gpu.group(1)
    W["args"] = json.loads((ROOT / "runs/sft_v0_r10/run_args.json").read_text(encoding="utf-8"))
    return W


# --------------------------------------------------------------------------- the results


def collect() -> dict:
    D: dict = {"data": collect_data()}
    s1 = lambda path, model: row(path, 1, "model", model)  # noqa: E731
    # data choices (validation set; the format runs on the multi-track data trained 7 epochs on the shared windows):
    # (key, what is chosen, (adopted, other) option names, report, adopted run, other run, paired-difference row)
    D["choices"] = []
    for key, group, names, path, ours, other, pair in (
            ("neat", "不整齐的片段留不留（单轨）", ("全部留下", "只留整齐的"), "runs/l1_full/compare_s2.md",
             "l1_full ep3", "l1_q90 ep3", "l1_full − l1_q90, ep3"),
            ("fmt_l1", "音符的写法（单轨）", ("音名写法", "MIDI 消息原文"), "runs/l1_full_shuf/compare_s3.md",
             "l1_full_shuf ep3", "l1_mido ep3", "l1_mido − l1_full_shuf, ep3"),
            ("fmt_mt", "音符的写法（多轨）", ("音名写法", "MIDI 消息原文"), "runs/mt_shared_e7/compare_s4_format_e7.md",
             "mt_shared_e7 ep7", "mt_mido_shared_e7 ep7", "mt_mido_shared_e7 − mt_shared_e7, ep7")):
        a, b = s1(path, ours), s1(path, other)
        sign = 1 if pair.startswith(ours.split()[0] + " ") else -1  # differences as adopted − other
        diff = lambda r, c: (sign * num(r[c]), *sorted(sign * x for x in interval(r[c])))  # noqa: E731
        d = row(path, 2, "comparison", pair, mode="greedy", windows="all")
        D["choices"].append({"key": key, "group": group, "names": names,
                             "f1": (num(a["greedy F1"]), num(b["greedy F1"])),
                             "ex": (num(a["greedy exact"]), num(b["greedy exact"])),
                             "d_f1": diff(d, "ΔF1"), "d_ex": diff(d, "Δexact")})
        if key == "neat":  # the same difference on the neat validation windows only
            d = row(path, 2, "comparison", pair, mode="greedy", windows="win_quant ≥ 0.9")
            D["choices"][-1]["neat_f1"] = diff(d, "ΔF1")
            D["choices"][-1]["neat_val"] = int(re.search(r"\((\d+)\)", d["windows"]).group(1))
    # final scores (validation, test) and paired differences, final model − one task only
    D["final"], D["diffs"] = {}, []
    for task, sep, t in TASKS:
        val, test = f"runs/sft_v0_r10/compare_s5d_r10_{t}.md", f"runs/sft_v0_r10/compare_test_{t}.md"
        D["final"][(task, "val", "base")] = s1(val, "baseline (original)")
        for split, path in (("val", val), ("test", test)):
            D["final"][(task, split, "sft")] = s1(path, "sft_v0_r10 ep3")
            D["final"][(task, split, "sep")] = s1(path, f"{sep} ep3")
            for mode in ("greedy", "sample"):
                r = row(path, 2, "comparison", f"sft_v0_r10 − {sep}, ep3", mode=mode, windows="all")
                D["diffs"].append({"task": task, "split": split, "mode": mode,
                                   "f1": (num(r["ΔF1"]), *interval(r["ΔF1"])),
                                   "ex": (num(r["Δexact"]), *interval(r["Δexact"]))})
    # caption -> MIDI (200 captions, one sample each)
    path = "runs/degrade/degrade_check_s5d.md"
    D["deg"] = {}
    for sec, head, rows in md_tables(path):
        if sec == 2 and "合法（容 1 s 内倒退）" in head:
            for r in rows:
                D["deg"][(r["模型"], r["结束符"])] = r
    if len(D["deg"]) != 10:
        raise SystemExit(f"[26] {path}: expected 10 model rows, found {len(D['deg'])}")
    crit = table_rows(path, "标准")  # section 6: replay 10% vs 20%, paired
    pair = lambda start: next(v for k, v in one(crit, start, lambda r: r["标准"].startswith(start)).items()  # noqa: E731
                              if k.startswith("r10"))
    D["r10_r20"] = {k: (num(c), *interval(c)) for k, c in (("valid", pair("合法（容 1 s）")), ("agree", pair("鼓一致")))}
    # test-set buckets and errors, row counts, steps
    D["l1_bars"] = {k: bucket("runs/sft_v0_r10/metrics_test_l1.md", f"n_bars {k}") for k in (1, 4)}
    D["mt_parts8"] = bucket("runs/sft_v0_r10/metrics_test_mt.md", "n_parts 8+")
    m = re.search(r"Note errors \(gold notes ([\d,]+), predicted [\d,]+\):.*?wrong instrument ([\d,]+); "
                  r"missing ([\d,]+); extra ([\d,]+)",
                  (ROOT / "runs/sft_v0_r10/metrics_test_mt.md").read_text(encoding="utf-8"))  # greedy comes first
    if not m:
        raise SystemExit("[26] runs/sft_v0_r10/metrics_test_mt.md: no note-error line")
    D["mt_err"] = dict(zip(("gold", "inst", "missing", "extra"), (int(x.replace(",", "")) for x in m.groups())))
    D["n"] = {"l1_train": count_rows("data/sft/l1_v0_rest.jsonl", "train"),
              "mt_train": count_rows("data/sft/mt_v0_rest.jsonl", "train"),
              "l1_val": count_rows("data/sft/l1_v0_rest.jsonl", "val"),
              "mt_val": count_rows("data/sft/mt_v0_rest.jsonl", "val"),
              "l1_test": count_rows("data/sft/l1_test_rest.jsonl", "test"),
              "mt_test": count_rows("data/sft/mt_test_rest.jsonl", "test"),
              "r10": count_rows("data/sft/replay_r10.jsonl", "train"),
              "r20": count_rows("data/sft/replay_r20.jsonl", "train")}
    D["total_steps"] = int((ROOT / "runs/sft_v0_r10/checkpoints.tsv").read_text().splitlines()[-1].split("\t")[0])
    D["base_test"] = {"L1": baseline_test("l1"), "MT": baseline_test("mt")}
    D["base_split"] = "test" if all(D["base_test"].values()) else "val"
    return D


def deg(D: dict, model: str, eos: str, col: str) -> float:
    return num(D["deg"][(model, eos)][col])


METRICS21 = {"note F1 (onset + pitch + instrument)": "F1", "exact window (all notes incl. durations)": "exact",
             "pass@4 (some sample passes)": "pass@4"}


def baseline_test(t: str) -> dict | None:
    """{(mode, metric): %} of the original model on the test set (21_eval_sft.py --baseline --split test), or None."""
    path = ROOT / f"runs/baseline/metrics_test_{t}.md"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    if "Mode: **baseline**" not in text:
        raise SystemExit(f"[26] {path.relative_to(ROOT)}: not scored with --baseline")
    out, mode = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            m = re.match(r"^## `gen_base_\w+_(greedy|sample)\.jsonl` .*ids per split: test ", line)
            mode = m.group(1) if m else None
        elif mode and line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells[0] in METRICS21:
                out[(mode, METRICS21[cells[0]])] = num(cells[1])
    need = {("greedy", "F1"), ("greedy", "exact"), ("sample", "pass@4")}
    if not need <= set(out):
        raise SystemExit(f"[26] {path.relative_to(ROOT)}: missing {sorted(need - set(out))}")
    return out


def base_score(D: dict, task: str, key: str) -> float:
    """The original model's greedy F1 / exact or pass@4: on the test set if it was run there, else on validation."""
    if D["base_split"] == "test":
        return D["base_test"][task][("sample" if key == "pass@4" else "greedy", key)]
    col = {"F1": "greedy F1", "exact": "greedy exact", "pass@4": "pass@4"}[key]
    return num(D["final"][(task, "val", "base")][col])


# --------------------------------------------------------------------------- drawing helpers


def axes_in(fig, left: float, top: float, width: float, height: float):
    """Axes placed in inches from the figure's top-left corner."""
    W, H = fig.get_size_inches()
    return fig.add_axes([left / W, 1 - (top + height) / H, width / W, height / H])


def text_in(fig, x: float, y: float, s: str, size: float = 9, color: str = INK, weight="normal", ha="left",
            va="top", family: str | None = None):
    W, H = fig.get_size_inches()
    kw = {"family": family} if family else {}
    return fig.text(x / W, 1 - y / H, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kw)


def rule_in(fig, x0: float, x1: float, y: float, color: str = GRID, lw: float = 0.6):
    W, H = fig.get_size_inches()
    fig.add_artist(Line2D([x0 / W, x1 / W], [1 - y / H, 1 - y / H], transform=fig.transFigure, color=color, lw=lw))


def legend_in(fig, x: float, y: float, handles: list, ncol: int | None = None):
    W, H = fig.get_size_inches()
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(x / W, 1 - y / H), bbox_transform=fig.transFigure,
               ncol=ncol or len(handles), frameon=False, fontsize=8, handletextpad=0.4, columnspacing=1.4,
               borderaxespad=0, borderpad=0, labelcolor=INK2, handlelength=1.6)


def tidy(ax, grid: str | None = "x"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(BASE)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(length=0, labelsize=7.5, labelcolor=INK2, pad=4)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.set_facecolor(PAGE)


# --------------------------------------------------------------------------- the four charts
# Each draws into ``rect`` = (left, top, width, height) in inches of ``fig``, its title included, so the same
# function makes the PDF's figure and the stand-alone PNG.


def draw_pipeline(fig, rect, D):
    left, top, width, height = rect
    W, n = D["data"], D["n"]
    text_in(fig, left, top, "图 1　数据处理流程", 10.5, INK, SEMI)
    head = 0.42
    ax = axes_in(fig, left, top + head, width, height - head)
    ax.set_xlim(0, width)
    ax.set_ylim(height - head, 0)  # inches, y down
    ax.axis("off")
    gap, bh, y0 = 0.24, 0.8, 0.02
    bw = (width - 4 * gap) / 5
    x = lambda i: i * (bw + gap)  # noqa: E731

    def box(x0, y, w, h, title, lines, edge=BASE, lw=0.8, ls="-"):
        ax.add_patch(FancyBboxPatch((x0, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=TINT, ec=edge,
                                    lw=lw, ls=ls, clip_on=False))  # the outer boxes touch the axes edge
        ax.text(x0 + w / 2, y + 0.13, title, ha="center", va="top", fontsize=8.5, color=INK, fontweight=SEMI)
        for j, ln in enumerate(lines):
            ax.text(x0 + w / 2, y + 0.39 + j * 0.17, ln, ha="center", va="top", fontsize=7.5, color=INK2)

    def arrow(a, b, style="arc3"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=MUTED, lw=1,
                                     connectionstyle=style, shrinkA=0, shrinkB=0))

    total = n["l1_train"] + n["mt_train"] + n["r10"]
    steps = [("MidiCaps", [f"{W['total']:,} 个 MIDI", "各配一段风格描述"]),
             ("筛选文件", [f"剩 {W['kept']:,} 个", "规则见 2.1"]),
             ("切片段", [f"随机抽 {W['sampled']:,} 个文件", "1–4 小节一段"]),
             ("写成音符描述", [f"单轨 {W['l1']['windows']:,} 个片段", f"多轨 {W['mt']['windows']:,} 个片段"]),
             ("训练集", [f"共 {total:,} 条", "单轨 + 多轨 + 原任务"])]
    for i, (title, lines) in enumerate(steps):
        last = i == len(steps) - 1
        box(x(i), y0, bw, bh, title, lines, SFT if last else BASE, 1.3 if last else 0.8)
        if i:
            arrow((x(i) - gap + 0.03, y0 + bh / 2), (x(i) - 0.03, y0 + bh / 2))
    y1, h1 = y0 + bh + 0.32, 0.72
    box(x(2), y1, 2 * bw + gap, h1, "测试集（只在最后测一次）",
        [f"另抽 {W['test_files']} 个从没用过的文件，同样切、同样写",
         f"单轨 {W['l1_test']['windows']}、多轨 {W['mt_test']['windows']} 个片段"], ls=(0, (4, 2)))
    arrow((x(1) + bw / 2, y0 + bh + 0.03), (x(2) - 0.03, y1 + h1 / 2), "angle,angleA=90,angleB=0,rad=0")
    box(x(4), y1, bw, h1, "原任务数据", [f"另取 {n['r10']:,} 个文件", "风格描述 → MIDI"])
    arrow((x(4) + bw / 2, y1 - 0.03), (x(4) + bw / 2, y0 + bh + 0.03))


def draw_choices(fig, rect, D):
    """Per choice: its name, then one labelled bar per option (adopted blue, the other grey)."""
    left, top, width, height = rect
    text_in(fig, left, top, "图 2　数据处理上的两个选择：每组两个模型只差这一处（验证集）", 10.5, INK, SEMI)
    legend_in(fig, left, top + 0.3, [Patch(facecolor=SFT, label="采用的做法"), Patch(facecolor=ORIG, label="另一种做法")])
    lab_w, gap, head, foot, step = 1.7, 0.4, 0.85, 0.3, 3.2
    pw = (width - lab_w - gap) / 2
    rows = D["choices"]
    tops = [g * step for g in range(len(rows))]  # y of each choice's name; its bars at +1 and +2 (y grows down)
    for k, (key, title) in enumerate((("f1", "音符 F1（%）"), ("ex", "整段全对（%）"))):
        ax = axes_in(fig, left + lab_w + k * (pw + gap), top + head, pw, height - head - foot)
        tidy(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(tops[-1] + 2.55, -0.55)
        ax.set_yticks([])
        ax.set_title(title, loc="left", fontsize=8.5, color=INK, pad=8)
        lab = ax.get_yaxis_transform()  # x in axes fractions, y in data
        for r, y0 in zip(rows, tops):
            if k == 0:
                ax.text(-lab_w / pw, y0, r["group"], transform=lab, va="center", ha="left", fontsize=8.2, color=INK,
                        fontweight=SEMI)
            for j, (name, v, color) in enumerate(zip(r["names"], r[key], (SFT, ORIG))):
                y = y0 + 1 + j
                ax.barh(y, v, height=0.64, color=color, edgecolor=PAGE, linewidth=1.0, zorder=2)
                ax.text(v + 1.5, y, f"{v:.1f}", va="center", ha="left", fontsize=7.5, color=INK)
                if k == 0:
                    ax.text(-(lab_w - 0.16) / pw, y, name, transform=lab, va="center", ha="left", fontsize=8,
                            color=INK2)


def draw_test(fig, rect, D):
    left, top, width, height = rect
    text_in(fig, left, top, "图 3　测试集成绩：微调前后", 10.5, INK, SEMI)
    base = "原模型（未微调）" if D["base_split"] == "test" else "原模型（未微调；验证集上的数）"
    legend_in(fig, left, top + 0.3, [Patch(facecolor=ORIG, label=base), Patch(facecolor=SEP, label="只训单轨 / 只训多轨"),
                                     Patch(facecolor=SFT, label="最终模型（单轨 + 多轨 + 原任务数据一起训）")])
    lab, head, gap, foot = 0.45, 0.85, 0.5, 0.35
    pw = (width - lab - gap) / 2
    bw = 0.26
    for k, (key, col, title) in enumerate((("F1", "greedy F1", "音符 F1（%）"),
                                           ("exact", "greedy exact", "整段全对（%）"))):
        ax = axes_in(fig, left + lab + k * (pw + gap), top + head, pw, height - head - foot)
        tidy(ax, "y")
        for gi, task in enumerate(("L1", "MT")):
            vals = (base_score(D, task, key), num(D["final"][(task, "test", "sep")][col]),
                    num(D["final"][(task, "test", "sft")][col]))
            for s, (v, color) in enumerate(zip(vals, (ORIG, SEP, SFT))):
                xx = gi + (s - 1) * bw
                ax.bar(xx, v, width=bw, color=color, edgecolor=PAGE, linewidth=1.0, zorder=2)
                ax.text(xx, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, color=INK)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["单轨片段", "多轨片段"], fontsize=8, color=INK)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_title(title, loc="left", fontsize=8.5, color=INK, pad=8)


CAPTION_METRICS = (("格式合法\n（不算 1 秒内的倒退）", "合法（容 1 s 内倒退）"), ("有鼓", "有鼓"),
                   ("有没有鼓\n和描述一致", "鼓一致"), ("乐器 F1", "乐器 F1 program"))
CAPTION_SERIES = (("原模型", ("原版", "不许"), ORIG), ("只训单轨", ("l1_full_shuf ep3", "不许"), SEP),
                  ("只训多轨", ("mt_full ep3", "不许"), AQUA), ("最终模型", ("sft_v0_r10 ep3", "不许"), SFT))
CAPTION_REF = ("原曲开头（参照）", "–")


def draw_caption(fig, rect, D):
    left, top, width, height = rect
    text_in(fig, left, top, "图 4　按风格描述生成：只训新任务就坏了，混进原任务数据后大部分恢复", 10.5, INK, SEMI)
    legend_in(fig, left, top + 0.3, [Patch(facecolor=c, label=n) for n, _, c in CAPTION_SERIES]
              + [Line2D([0], [0], color=INK, lw=1.2, ls=(0, (3, 2)), label="原曲开头")])
    head, lab = 0.8, 0.45
    ax = axes_in(fig, left + lab, top + head, width - lab, height - head - 0.45)
    tidy(ax, "y")
    bw = 0.19
    for g, (_, col) in enumerate(CAPTION_METRICS):
        for s, (name, key, color) in enumerate(CAPTION_SERIES):
            v = deg(D, *key, col)
            x = g + (s - 1.5) * bw
            ax.bar(x, v, width=bw, color=color, edgecolor=PAGE, linewidth=1.0, zorder=2)
            if name in ("原模型", "最终模型"):  # inside the bar's top, clear of the dashed line
                ax.text(x, v - 2, f"{v:.1f}", ha="center", va="top", fontsize=7, color=PAGE if color == SFT else INK)
        ref = deg(D, *CAPTION_REF, col)
        ax.hlines(ref, g - 2.3 * bw, g + 2.3 * bw, color=INK, lw=1.2, linestyles=(0, (3, 2)), zorder=3)
    ax.set_xticks(range(len(CAPTION_METRICS)))
    ax.set_xticklabels([m for m, _ in CAPTION_METRICS], fontsize=8, color=INK, linespacing=1.4)
    ax.set_xlim(-0.55, len(CAPTION_METRICS) - 0.45)
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("%", fontsize=8, color=INK2, rotation=0, labelpad=10)


# --------------------------------------------------------------------------- the PDF


class Doc:
    """A4 pages built top-down: text that wraps by measured width, tables that continue on the next page, charts."""

    ML, MR, MT, MB = 0.8, 0.8, 0.75, 0.75

    def __init__(self, pdf: PdfPages, footer: str):
        self.pdf, self.footer, self.n, self.fig = pdf, footer, 0, None
        self.ttp = TextToPath()
        self.pending: list[tuple[float, object]] = []  # (height, draw) of headings / lead-ins waiting for the next element
        self.new_page()

    @property
    def width(self) -> float:
        return A4[0] - self.ML - self.MR

    @property
    def bottom(self) -> float:
        return A4[1] - self.MB

    def new_page(self):
        if self.fig is not None:
            self._finish()
        self.fig = plt.figure(figsize=A4)
        self.fig.patch.set_facecolor(PAGE)
        self.n += 1
        self.y = self.MT

    def _finish(self):
        text_in(self.fig, self.ML, A4[1] - self.MB + 0.32, f"{self.footer}　·　第 {self.n} 页", 7.5, MUTED)
        self.pdf.savefig(self.fig, facecolor=PAGE)
        plt.close(self.fig)

    def close(self):
        self._finish()
        self.fig = None

    def ensure(self, h: float):
        """Room for ``h`` inches plus whatever is pending, which is drawn here: a heading or a lead-in paragraph
        always shares a page with the element after it."""
        if self.y + sum(ph for ph, _ in self.pending) + h > self.bottom:
            self.new_page()
        for _, draw in self.pending:
            draw()
        self.pending.clear()

    def _heading(self, s: str, size: float, before: float, after: float):
        def draw():
            self.y += before
            text_in(self.fig, self.ML, self.y, s, size, INK, SEMI)
            self.y += after
        self.pending.append((before + after, draw))

    @functools.lru_cache(maxsize=None)
    def w(self, s: str, size: float, weight, family: str = FONT) -> float:
        width, _, _ = self.ttp.get_text_width_height_descent(
            s, FontProperties(family=family, size=size, weight=weight), ismath=False)
        return width / 72

    def wrap(self, s: str, size: float, width: float, weight="normal", family: str = FONT) -> list[str]:
        """Lines of at most ``width`` inches; closing punctuation never starts a line (it may hang past the
        limit, hence the 3% kept free)."""
        width *= 0.97
        out = []
        for para in s.split("\n"):
            line = ""
            for t in re.findall(r"[A-Za-z0-9_.+\-–/%@=<>~:#'×{},*]+|\s+|.", para):  # paths, 1,383, 2–14: one word
                trial = line + t
                if line.strip() and t not in "，。；：、）」』！？,.;:)%" and self.w(trial.rstrip(), size, weight,
                                                                                family) > width:
                    line = line.rstrip()
                    carry = line[-1] if line[-1] in "（「『(" and len(line) > 1 else ""  # no opening bracket at line end
                    out.append(line[:-1] if carry else line)
                    line = carry + ("" if t.isspace() else t)
                else:
                    line = trial
            out.append(line.rstrip())
        return out

    def title(self, s: str, sub: str):
        text_in(self.fig, self.ML, self.y, s, 21, INK, SEMI)
        self.y += 0.48
        for ln in self.wrap(sub, 9, self.width):
            text_in(self.fig, self.ML, self.y, ln, 9, INK2)
            self.y += 9 * 1.5 / 72
        self.y += 0.12
        rule_in(self.fig, self.ML, self.ML + self.width, self.y, BASE, 0.8)
        self.y += 0.18

    def h2(self, s: str):
        self._heading(s, 13, 0.1, 13 * 1.75 / 72)

    def h3(self, s: str):
        self._heading(s, 10.5, 0.08, 10.5 * 1.7 / 72)

    def h4(self, s: str):
        self._heading(s, 9.5, 0.04, 9.5 * 1.65 / 72)

    def para(self, s: str, size: float = 9.5, color: str = INK, after: float = 0.1, lead: float = 1.55,
             keep: bool = False):
        """``keep``: a lead-in, drawn on the page of the next element."""
        lines = self.wrap(s, size, self.width)
        lh = size * lead / 72

        def draw():
            for ln in lines:
                text_in(self.fig, self.ML, self.y, ln, size, color)
                self.y += lh
            self.y += after

        if keep:
            self.pending.append((len(lines) * lh + after, draw))
        else:
            self.ensure(len(lines) * lh)
            draw()

    def bullets(self, items: list[str], size: float = 9.5, gap: float = 0.06):
        lh, ind = size * 1.55 / 72, 0.2
        for it in items:
            lines = self.wrap(it, size, self.width - ind)
            self.ensure(len(lines) * lh)
            text_in(self.fig, self.ML + 0.03, self.y, "•", size, INK2)
            for ln in lines:
                text_in(self.fig, self.ML + ind, self.y, ln, size, INK)
                self.y += lh
            self.y += gap
        self.y += 0.04

    def example(self, label: str, s: str, size: float = 7.8):
        """A label, then ``s`` in a monospace box."""
        self.examples([(label, s)], size)

    def examples(self, items: list[tuple[str, str]], size: float = 7.8):
        """Labelled monospace boxes, all on one page."""
        pad, lh, lab = 0.1, size * 1.5 / 72, 8 * 1.6 / 72
        boxes = []
        for label, s in items:
            lines = self.wrap(s, size, self.width - 2 * pad, family=MONO)
            boxes.append((label, lines, (len(lines) - 1) * lh + size * 1.2 / 72 + 2 * pad))
        self.ensure(sum(lab + h + 0.12 for _, _, h in boxes))
        for label, lines, h in boxes:
            text_in(self.fig, self.ML, self.y, label, 8, INK2)
            self.y += lab
            self.fig.add_artist(FancyBboxPatch((self.ML, A4[1] - self.y - h), self.width, h,
                                               boxstyle="round,pad=0,rounding_size=0.05",
                                               transform=self.fig.dpi_scale_trans, fc=CODE_BG, ec=GRID, lw=0.6))
            for j, ln in enumerate(lines):
                text_in(self.fig, self.ML + pad, self.y + pad + j * lh, ln, size, INK, family=MONO)
            self.y += h + 0.12

    def table(self, header: list[str], rows: list[list[str]], widths: list[float], align: str, size: float = 8.4):
        ws = [f * self.width for f in widths]
        xs = [self.ML + sum(ws[:i]) for i in range(len(ws))]
        pad, lh = 0.07, size * 1.45 / 72

        def cells(r, weight):
            return [self.wrap(str(c), size, w - 2 * pad, weight) for c, w in zip(r, ws)]

        def draw(lines_by_cell, color, weight):
            h = max(map(len, lines_by_cell)) * lh + 2 * pad
            for x, w, a, lines in zip(xs, ws, align, lines_by_cell):
                for j, ln in enumerate(lines):
                    if a == "r":
                        text_in(self.fig, x + w - pad, self.y + pad + j * lh, ln, size, color, weight, ha="right")
                    else:
                        text_in(self.fig, x + pad, self.y + pad + j * lh, ln, size, color, weight)
            self.y += h
            return h

        head = cells(header, SEMI)
        body = [cells(r, "normal") for r in rows]
        hh = max(map(len, head)) * lh + 2 * pad

        def draw_head():
            draw(head, INK2, SEMI)
            rule_in(self.fig, self.ML, self.ML + self.width, self.y, BASE, 0.8)

        heights = [max(map(len, b)) * lh + 2 * pad for b in body]
        total = hh + sum(heights)
        self.ensure(total if total <= 4.5 else hh + (heights[0] if heights else 0))  # small tables stay on one page
        draw_head()
        for b in body:
            h = max(map(len, b)) * lh + 2 * pad
            if self.y + h > self.bottom:
                self.new_page()
                draw_head()
            draw(b, INK, "normal")
            rule_in(self.fig, self.ML, self.ML + self.width, self.y)
        self.y += 0.12

    def chart(self, draw, height: float, D: dict):
        self.ensure(height)
        draw(self.fig, (self.ML, self.y, self.width, height), D)
        self.y += height

    def note(self, s: str):
        self.para(s, 8, INK2, after=0.14, lead=1.5)


def f1(x: float) -> str:
    return f"{x:.1f}"


def pm(x: float) -> str:
    """An interval end for running text: no plus sign, a true minus sign."""
    return "0.0" if abs(x) < 0.05 else f"{x:.1f}".replace("-", "−")


def check(ok: bool, what: str):
    """The wording of the PDF states these; stop if the reports no longer agree."""
    if not ok:
        raise SystemExit(f"[26] the text says {what!r}, but the numbers no longer do; reword build()")


def build(doc: Doc, D: dict):
    fin, n, W = D["final"], D["n"], D["data"]
    g = lambda task, split, who, col: num(fin[(task, split, who)][col])  # noqa: E731
    dd = {(x["task"], x["split"], x["mode"]): x for x in D["diffs"]}
    cap = lambda model, col: deg(D, model, "不许", col)  # noqa: E731
    VALID, DRUMS, AGREE, INST = "合法（容 1 s 内倒退）", "有鼓", "鼓一致", "乐器 F1 program"
    orig_ok, sft_ok, r20_ok = (cap(m, VALID) for m in ("原版", "sft_v0_r10 ep3", "sft_v0_r20 ep3"))
    only = ("l1_full_shuf ep3", "mt_full ep3")
    l1, mt, lt, mtt = W["l1"], W["mt"], W["l1_test"], W["mt_test"]
    total = n["l1_train"] + n["mt_train"] + n["r10"]
    c = {r["key"]: r for r in D["choices"]}
    tasks = ("L1", "MT")
    base = {t: tuple(base_score(D, t, k) for k in ("F1", "exact", "pass@4")) for t in tasks}  # original model
    on_val = D["base_split"] == "val"  # the original model not run on the test set yet: its validation scores
    test = lambda task, who, col="greedy F1": f1(g(task, "test", who, col))  # noqa: E731
    a = W["args"]
    share = 100 * W["trainable"] / W["params"]
    S = {"models": "3.1", "choices": "3.3", "caption": "3.5"}  # sections referred to from elsewhere

    # ---- title, overview, the data
    doc.title(TITLE, "把 MIDI 片段自动写成逐音的文字描述，用来微调根据文字生成 MIDI 的模型"
                     f"　·　{dt.date.today():%Y-%m-%d}")
    doc.h2("概述")
    doc.bullets([
        "MIDI-LLM 是一个根据文字生成 MIDI 的模型（基于 Llama 3.2 1B）。它原本是用「风格、情绪、乐器、调性」这类笼统的描述训练的，"
        "不会照具体的音符写：给它「第 1 拍弹中央 C，长 1 拍」这样的描述，写出来的音几乎都对不上"
        f"（{'验证集' if on_val else '测试集'}上音符 F1：单轨 {f1(base['L1'][0])}%，多轨 {f1(base['MT'][0])}%）。",
        "我们从 MidiCaps 的 MIDI 文件里切出 1–4 小节的片段，用程序把每个片段逐音写成文字，得到「音符描述 → MIDI」的配对，"
        "用它对 MIDI-LLM 做监督微调（LoRA）。片段分两种：单轨（一条乐器轨，逐音写）和多轨（几种乐器一起，逐小节写）。"
        "这样生成的结果能和描述逐音核对，后面的强化学习就靠这种可以自动验证的奖励。",
        "结果（测试集；最终模型是用单轨片段、多轨片段和原任务数据一起微调出的一个模型）："
        f"单轨片段音符 F1 {test('L1', 'sft')}%、整段全对（每个音都写对，也没有多写）"
        f"{test('L1', 'sft', 'greedy exact')}%；"
        f"多轨片段音符 F1 {test('MT', 'sft')}%、整段全对 {test('MT', 'sft', 'greedy exact')}%。"
        f"原来按风格描述生成的本事大部分保住了：生成的格式合法率 {f1(sft_ok)}%（原模型 {f1(orig_ok)}%）。"])

    doc.h2("名词解释")
    doc.table(["名词", "意思"], [
        ["MIDI", "记录演奏信息的音乐文件：每个音用什么乐器、什么时候开始、多高、多响、持续多久。它不是录音，播放时由音源合成声音。"],
        ["token", "语言模型读和写的最小单位。文字由分词器切成 token，一个常见英文单词大约是 1 个 token，"
                  "C#4@1.25 这样的音符写法会被切成好几个。MIDI-LLM 把音乐也编成 token，每个音 3 个。"],
        ["监督微调（SFT）", "在已经训练好的模型上，用「输入 → 正确输出」的配对接着训练，让它学会新任务。"],
        ["LoRA", f"一种省资源的微调方法：原模型的参数全部冻住不动，只在每个线性层旁边加一对很窄的矩阵（宽 {a['lora_r']}，"
                 f"即 rank {a['lora_r']}），训练时只更新这些新矩阵。这次要训练的参数只占全部的 {share:.1f}%。"],
        ["loss（损失）", "衡量模型离正确答案有多远：模型逐个预测答案里的下一个 token，给正确 token 的概率越低，loss 越大。"
                        "训练就是不断把它降下来。"],
        ["轮（epoch）、步", f"把全部训练数据过一遍叫一轮；每一步用 {a['batch']} 条数据算一次 loss、更新一次参数。"],
        ["训练集、验证集、测试集", "训练集用来训练；验证集在训练过程中看效果、做选择；测试集留到最后只测一次，报出来的成绩才不会偏乐观。"],
        ["贪心解码、采样", "模型每一步都给出下一个 token 的概率。贪心解码每次取概率最高的那个，结果是固定的；"
                         "采样按概率随机抽，每次结果可能不同。温度 1.0、top-p 0.98 的意思是按模型原本的概率抽，"
                         "但不抽最不可能、合计只占 2% 的那些 token。"],
        ["音符 F1", "精确率（写出来的音里有多少是对的）和召回率（答案里的音有多少写出来了）的调和平均，0–100%，越高越好。"],
        ["95% 区间、显著", "把评测用的片段有放回地重新抽 1,000 次，每次重算一遍差距，取中间 95% 的范围（这种做法叫 bootstrap）。"
                         "区间不含 0，说明差距不太可能是碰巧，叫「显著」。"],
        ["百分点", "两个百分比直接相减的差，比如 88.5% 比 98.0% 低 9.5 个百分点。"],
        ["GM 乐器名", "General MIDI 标准给 128 种乐器定的名字，如 acoustic grand piano、violin。"],
    ], [0.2, 0.8], "ll")

    doc.h2("1　用了什么数据")
    doc.para(f"所有 MIDI 都来自 MidiCaps：{W['total']:,} 个 MIDI 文件（取自 Lakh MIDI 数据集），每个配一段自动生成的英文描述，"
             "写了风格、情绪、调、拍号、速度、乐器和和弦（下文叫「风格描述」）。MIDI-LLM 原来就是用它训练的。"
             f"MidiCaps 自带的测试划分（{W['test_split']:,} 个文件，占 10%）一个都没拿来训练，"
             f"MIDI-LLM 论文评测用的 {W['eval_ids']} 个文件都在其中。", keep=True)
    doc.table(["数据", "从哪来", "多少", "做什么用"], [
        ["单轨片段", f"MidiCaps 训练划分，筛选后随机抽 {W['sampled']:,} 个文件",
         f"{l1['windows']:,} 个片段（来自 {l1['files']:,} 个文件）", "训练、验证"],
        ["多轨片段", f"同一批 {W['sampled']:,} 个文件", f"{mt['windows']:,} 个片段（来自 {mt['files']:,} 个文件）", "训练、验证"],
        ["测试片段", f"另抽 {W['test_files']} 个从没用过的文件，切法、写法同上",
         f"单轨 {lt['windows']} 个、多轨 {mtt['windows']} 个片段", "最后测一次"],
        ["原任务数据", "MidiCaps 训练划分里另取的文件，和上面的都不重叠", f"{n['r10']:,} 条（风格描述 → MIDI）",
         "混进训练，免得忘掉原来的本事"],
        ["风格描述评测", f"MIDI-LLM 评测用的 {W['eval_ids']} 个文件里抽 {W['captions']} 个",
         f"{W['captions']} 条风格描述", "检查原来的本事还在不在"],
    ], [0.15, 0.38, 0.27, 0.20], "llll")
    doc.para("起点模型是公开的 MIDI-LLM（slseanwu/MIDI-LLM_Llama-3.2-1B）。它基于 Meta 开源的语言模型 Llama 3.2 1B，"
             "在原有的 128,256 个文字 token 后面加了 55,030 个 MIDI token。MIDI 用 anticipation 编码"
             "（一种把 MIDI 转成 token 的开源方法），每个音 3 个 token：起音时间、时值（都以 10 毫秒为单位）、乐器和音高。")

    # ---- processing
    doc.h2("2　数据怎么处理的")
    doc.chart(draw_pipeline, 2.35, D)
    doc.y += 0.1

    doc.h3("2.1　筛选文件")
    doc.para(f"按下面的规则逐条筛，{W['total']:,} 个文件剩 {W['kept']:,} 个（{100 * W['kept'] / W['total']:.1f}%）。",
             keep=True)
    doc.table(["规则", "这一步去掉", "剩下"],
              [[s["name"], f"{s['dropped']:,}", f"{s['left']:,}"] for s in W["steps"]], [0.6, 0.2, 0.2], "lrr")
    doc.note(f"原曲的音不在十六分音符格子上的不筛（理由见 {S['choices']}）；拍号和速度留到切片段时按片段检查。")

    doc.h3("2.2　切片段")
    doc.bullets([
        f"从筛剩的文件里随机抽 {W['sampled']:,} 个，每个文件最多切 3 个片段。",
        "片段长 1–4 小节，从小节线开始；整段都要在 4/4 拍里，中间不变速。",
        "音的起点和时值都对齐到十六分音符的格子上（最短 1/4 拍），超出片段末尾的部分截掉。"
        "目标 MIDI 用对齐后的音重新写出来，所以文字和 MIDI 逐音一致。",
        f"单轨片段：取一条不是鼓的轨，片段里有 {l1['notes'][1]}–{l1['notes'][2]} 个音。"
        f"多轨片段：片段里所有不是鼓的声部都放进去（{mt['parts'][1]}–{mt['parts'][2]} 个，"
        "同一种乐器的几条轨合成一个声部）。鼓都不放。",
        "描述有长度上限：单轨最多 400 个 token，多轨最多 1,500 个，超了就换一段（多轨先试着缩短小节数）；"
        "描述加上 MIDI 不超过模型的上限 2,048 个 token。"])

    doc.h3("2.3　写成文字")
    doc.para("每个音写成「音名八度@拍位 (时值)」：C4@1 (1) 是第 1 拍的中央 C、长 1 拍。拍位从 1 开始，以拍为单位，"
             "可以是 1.25、1.5 这样的十六分音符位置；同一小节里的音按时间排，没有新音的小节写 rest。"
             "开头一句交代拍号、速度、小节数和乐器，有 5 种说法，每个片段固定用其中一种。")
    doc.example("单轨（乐器写 16 个大类之一，如 piano、guitar、strings）",
                "Play these notes on piano, 4/4 at 120 BPM, 2 bars. Bar 1: C4@1 (1), E4@2 (1), G4@3 (2). Bar 2: rest.")
    doc.example("多轨（按小节写，每个声部前写 GM 标准乐器名；这一小节没有新音的声部不写）",
                "A 1-bar piece in 4/4, tempo 85, with 2 parts: acoustic grand piano, violin. Notes: Bar 1: "
                "acoustic grand piano: A3@1 (3), C4@1 (3), E4@1 (3); violin: A4@1 (3).")
    doc.example("风格描述（MidiCaps 原有的，原任务数据和评测用）",
                "A melodic and relaxing electronic soundtrack featuring a brass section, piano, string ensemble, "
                "electric bass, and choir, set in the key of G major with a 4/4 time signature and a moderato tempo "
                "of 94 BPM, characterized by a recurring chord progression of D, F#aug, and Gmaj7.")
    doc.para("为了比较，同一批片段还写了另一种文字「MIDI 消息原文」，是什么样子、哪种写法模型学得好，"
             f"见 {S['choices']}。")

    doc.h3("2.4　划分和数量")
    doc.para("按文件把片段分成训练集和验证集（98% / 2%），同一个文件的片段不会同时出现在两边。"
             f"测试集从没被抽到过的 {W['kept'] - W['sampled']:,} 个文件里另抽 {W['test_files']} 个，用同样的规则切、"
             "同样的写法；它只在最后用了一次，没拿它做过任何选择。", keep=True)
    bars = lambda s: " / ".join(f"{x:.0f}%" for x in s["bars"])  # noqa: E731
    doc.table(["", "单轨片段", "多轨片段"], [
        ["片段数：训练 / 验证 / 测试", f"{n['l1_train']:,} / {n['l1_val']} / {n['l1_test']}",
         f"{n['mt_train']:,} / {n['mt_val']} / {n['mt_test']}"],
        ["来自多少个文件：训练和验证 / 测试", f"{l1['files']:,} / {lt['files']}", f"{mt['files']:,} / {mtt['files']}"],
        ["1 / 2 / 3 / 4 小节的片段各占", bars(l1), bars(mt)],
        ["每个片段的音数：中位（最多）", f"{l1['notes'][0]:g}（{l1['notes'][2]}）", f"{mt['notes'][0]:g}（{mt['notes'][2]}）"],
        ["声部数：中位（范围）", "1", f"{mt['parts'][0]:g}（{mt['parts'][1]}–{mt['parts'][2]}）"],
        ["速度 BPM：中位（范围）", f"{l1['bpm'][0]:g}（{l1['bpm'][1]:g}–{l1['bpm'][2]:g}）",
         f"{mt['bpm'][0]:g}（{mt['bpm'][1]:g}–{mt['bpm'][2]:g}）"],
        ["描述长度（token）：中位（最多）", f"{l1['text'][0]:g}（{l1['text'][1]:,}）", f"{mt['text'][0]:g}（{mt['text'][1]:,}）"],
        ["原曲不整齐的片段（不到 90% 的音本来就在十六分格子上）", f"{l1['messy']:.1f}%", f"{mt['messy']:.1f}%"],
    ], [0.5, 0.25, 0.25], "lrr")
    doc.note("除片段数和文件数外，统计的是训练和验证的片段；token 按 MIDI-LLM 的分词器数。")

    doc.h3("2.5　转成训练样本")
    doc.bullets([
        "输入：MIDI-LLM 原来的提示句「You are a world-class composer. Please compose some music according to the "
        "following description:」，后面接描述。",
        "输出：片段的 MIDI token，最后加一个结束符。原模型没有「写完」的概念，总是写满 2,048 个 token；"
        "我们的片段只有 1–4 小节，要教它写完就停。",
        "和原模型一样，每 1 秒的空白插一个「休止」token。",
        "只在输出部分算 loss。"])

    doc.h3("2.6　原任务数据")
    only_ok = [cap(m, VALID) for m in only]
    doc.para("只用单轨和多轨片段微调，模型原来按风格描述生成的本事几乎全丢了：生成的格式合法率从 "
             f"{f1(orig_ok)}% 掉到 {f1(only_ok[0])}% 和 {f1(only_ok[1])}%（见 {S['caption']}）。所以训练时混进一部分原任务数据："
             f"MidiCaps 的风格描述，加上那个文件开头的 MIDI，写满 2,048 个 token（平均约 {W['replay_s']:.0f} 秒），"
             "不加结束符，和原模型的用法一样。这些文件取自 MidiCaps 训练划分，和片段、测试用的文件都不重叠。")
    doc.para(f"最终的训练集：单轨 {n['l1_train']:,} + 多轨 {n['mt_train']:,} + 原任务 {n['r10']:,}"
             f"（占 {100 * n['r10'] / total:.0f}%）= {total:,} 条，三种混在一起训。"
             f"原任务数据也试过占 20%（{n['r20']:,} 条），没有更好（见 {S['caption']}）。")

    doc.h3("2.7　训练设置")
    doc.para(f"用 LoRA 微调：rank {a['lora_r']}，加在模型所有的线性层上，要训练的参数约 {W['trainable'] / 1e4:,.0f} 万个，"
             f"占全部约 {W['params'] / 1e8:.1f} 亿个参数的 {share:.1f}%。学习率（每一步参数改动的幅度）{a['lr']:g}："
             f"前 {100 * a['warmup_ratio']:g}% 的步数从 0 慢慢升上来，之后按余弦曲线降到 0。每步 {a['batch']} 条，"
             f"训 {a['epochs']:g} 轮共 {D['total_steps']:,} 步，在一张 NVIDIA {W['gpu']} 显卡上用了 {W['minutes'] / 60:.1f} 小时。"
             f"拿来比较的另几个模型用同样的设置，只是训练数据不同（见 {S['models']}）。")

    # ---- results
    doc.h2("3　结果")
    doc.h3(f"{S['models']}　比较的模型")
    r10_share, r20_share = 100 * n["r10"] / total, 100 * n["r20"] / (n["l1_train"] + n["mt_train"] + n["r20"])
    check(round(r10_share) == 10 and round(r20_share) == 20, "原任务数据占 10% / 20%")
    doc.para("下面比较这几个模型。微调过的四个用的训练设置都一样（2.7），只是训练数据不同。", keep=True)
    doc.table(["模型", "用什么数据微调", "用来看什么"], [
        ["原模型", "不微调：公开发布的 MIDI-LLM", "微调前的水平"],
        ["只训单轨", f"只用单轨片段（{n['l1_train']:,} 条）", "只学这一种片段能学到什么程度，和最终模型比单轨片段"],
        ["只训多轨", f"只用多轨片段（{n['mt_train']:,} 条）", "同上，比多轨片段"],
        ["最终模型", f"单轨片段、多轨片段和原任务数据混在一起训，共 {total:,} 条，其中原任务数据占 {r10_share:.0f}%",
         "本文的结果：一个模型两种片段都会写，还要保住按风格描述生成的本事"],
        ["原任务数据占 20%", f"和最终模型一样，只是原任务数据多到 {n['r20']:,} 条，占 {r20_share:.0f}%",
         f"原任务数据该混多少（{S['caption']}）"],
    ], [0.21, 0.43, 0.36], "lll")
    doc.note(f"{S['choices']} 的两组比较另外训了几个模型，在那里说明。")

    doc.h3("3.2　怎么评")
    doc.bullets([
        "把模型生成的 MIDI token 解回音符，按提示里的速度换算成拍，对齐到十六分音符，再和答案比。",
        "音符 F1：起点、音高、乐器都对才算对上一个音（单轨的乐器只比 16 个大类）。"
        "整段全对：每个音连同时值都对上，也没有多写的音。"
        "格式合法：token 三个一组完整、时间不倒退、以结束符收尾、音都在片段之内。",
        "主要看贪心解码（每一步取概率最高的 token）；另按原模型的采样设置（温度 1.0、top-p 0.98）每条采 4 个，"
        "看至少 1 个整段全对且格式合法的比例。",
        f"训练过程中和做选择时只看验证集（单轨 {n['l1_val']} 个、多轨 {n['mt_val']} 个片段）。"
        "95% 区间是按片段配对 bootstrap（重采样 1,000 次）算的。"])

    doc.h3(f"{S['choices']}　数据处理上的两个选择")
    neat, fl, fm = c["neat"], c["fmt_l1"], c["fmt_mt"]
    check(all(r["f1"][0] > r["f1"][1] and r["ex"][0] > r["ex"][1] for r in D["choices"]), "采用的做法都更好")
    check(all(r[k][1] > 0 for r in D["choices"] for k in ("d_f1", "d_ex")) and neat["neat_f1"][1] > 0,
          "三组差距都显著，只看整齐的验证片段也显著")
    doc.para("处理数据时有两处拿不准怎么做更好，各做了一组比较：每组训两个模型，只有这一处不同，训练设置和评分用的"
             "验证片段都一样，看哪个成绩好。结果见图 2。")
    doc.h4("选择一：不整齐的片段留不留")
    doc.para("描述里的拍位只写到十六分音符（第 1、1.25、1.5……拍），所以切片段时，每个音都对齐到最近的十六分音符格子上（2.2）。"
             "大多数片段的音本来就在格子上，对齐不改变什么；但有些原曲用了三连音、装饰音或很快的经过音，这些音对齐后位置变了，"
             "听起来和原曲有出入，有时几个音还会挤到同一格，变成和弦。我们把原曲里不到 90% 的音本来就在格子上的片段叫"
             f"「不整齐」，单轨片段里有 {l1['messy']:.1f}%。")
    doc.para("丢掉它们的理由是和原曲不一样。留下的理由是文字和目标 MIDI 都按对齐后的音写，两者逐音对应，对「照描述写 MIDI」"
             f"来说仍然是正确的配对；而且丢掉会少 {100 * (1 - l1['train_neat'] / n['l1_train']):.0f}% 的训练数据。"
             f"比较的两个模型都只用单轨片段训 3 轮：一个用全部 {n['l1_train']:,} 条，一个只用其中整齐的 "
             f"{l1['train_neat']:,} 条。两个模型在同样的 {n['l1_val']} 个验证片段上评分，整齐和不整齐的都有。")
    doc.para(f"结果是全部留下更好：音符 F1 {f1(neat['f1'][0])}% 对 {f1(neat['f1'][1])}%，整段全对 {f1(neat['ex'][0])}% 对 "
             f"{f1(neat['ex'][1])}%。只看其中整齐的 {neat['neat_val']} 个验证片段，全部留下的音符 F1 也高 "
             f"{f1(neat['neat_f1'][0])} 个百分点（95% 区间 {pm(neat['neat_f1'][1])} 到 {pm(neat['neat_f1'][2])}），"
             "可见不整齐的片段没有把模型带偏，多出来的数据反而有用。所以全部留下。")
    doc.h4("选择二：音符写成什么样的文字")
    ex = W["example"]
    check("bass, 1 bar." in ex["note"] and ex["note"].count("@") == 4 and "E3@" in ex["note"]
          and "note=52 " in ex["mido"] and "ticks_per_beat=480" in ex["mido"], "例子：1 小节贝斯 4 个音，52 是 E3，一拍 480 tick")
    doc.para("同样的音可以有不同的写法。我们设计的「音名写法」（2.3）把每个音直接写成「音名八度@第几拍 (长几拍)」。"
             "另一种是「MIDI 消息原文」：用 Python 的 mido 库把 MIDI 文件里的消息原样逐条打出来，不用设计，是最直接的写法。"
             "下面是同一个 1 小节贝斯片段（4 个音）的两种写法：", keep=True)
    doc.examples([("音名写法", ex["note"]), ("MIDI 消息原文", ex["mido"])])
    doc.para("MIDI 消息原文里，音高是编号（52 是 E3），一个音拆成开始（note_on）和结束（note_off）两行，time 是离上一条消息"
             "过了多少 tick（这里 480 tick 是 1 拍）：要知道一个音从第几拍开始，得把前面的 time 全加起来。"
             f"这种写法平均长 {W['mido_ratio']:.1f} 倍，多轨片段只有 {100 * W['mt_mido']['rows'] / mt['windows']:.0f}% "
             "放得进长度上限。")
    doc.para(f"单轨比较的两个模型用同一批片段，各用一种写法训 3 轮，在同样的 {n['l1_val']} 个验证片段上评。多轨只用两种写法"
             f"都放得下的片段（训练 {W['mt_mido']['train']:,} 条、验证 {W['mt_mido']['val']} 个）；数据少，训 3 轮步数不够，"
             f"两边都训了 7 轮。结果音名写法都更好，多轨上差得多：单轨音符 F1 {f1(fl['f1'][0])}% 对 {f1(fl['f1'][1])}%，"
             f"多轨 {f1(fm['f1'][0])}% 对 {f1(fm['f1'][1])}%；多轨用 MIDI 消息原文时，整段全对是 {f1(fm['ex'][1])}%。"
             "所以用音名写法。")
    doc.chart(draw_choices, 3.15, D)
    doc.note("验证集，贪心解码。三组里采用的做法都显著更好（音符 F1 和整段全对的 95% 区间都不含 0）。选择一的两个模型用的是"
             f"早期的一种训练设置（分批的方式不同），所以「全部留下」的分数（{f1(neat['f1'][0])}）和选择二单轨「音名写法」的"
             f"（{f1(fl['f1'][0])}）不完全一样；同一组里两个模型的设置相同。")

    doc.h3("3.4　照音符描述写 MIDI")
    doc.chart(draw_test, 2.9, D)
    doc.note(f"橙色：单轨一组是只训单轨的模型，多轨一组是只训多轨的模型；两组的蓝色是同一个最终模型（{S['models']}）。"
             "原模型不会自己停，评它时不要求结束符，只算起点在片段内的音（对它有利）。"
             + ("原模型还没在测试集上跑过，灰色是它在验证集上的成绩。" if on_val else ""))
    check(max(max(base[t][:2]) for t in tasks) < 5, "原模型基本不会")
    doc.para(f"微调前的原模型基本不会这个任务：{'验证集' if on_val else '测试集'}上音符 F1 只有 {f1(base['L1'][0])}% 和 "
             f"{f1(base['MT'][0])}%，整段全对 {f1(base['L1'][1])}% 和 {f1(base['MT'][1])}%。微调后，最终模型"
             f"{'在测试集上的' if on_val else '的'}音符 F1 到了 {test('L1', 'sft')}% 和 {test('MT', 'sft')}%。")
    gl, gm, sl, sm = (dd[(t, "test", mode)] for mode in ("greedy", "sample") for t in ("L1", "MT"))
    vl, vm = dd[("L1", "val", "greedy")], dd[("MT", "val", "greedy")]
    check(all(g(t, "test", "sft", col) > g(t, "test", "sep", col) for t in ("L1", "MT")
              for col in ("greedy F1", "greedy exact")), "最终模型在测试集上都更高")
    check(gm["ex"][1] > 0 and gl["ex"][1] >= 0 > gl["ex"][1] - 0.05, "多轨全对显著，单轨全对在边上")
    check(gl["f1"][1] < 0 < gl["f1"][2] and gm["f1"][1] < 0 < gm["f1"][2], "测试集贪心 F1 的区间含 0")
    check(sl["f1"][1] > 0 and sm["f1"][1] > 0 and vl["f1"][1] > 0 and vm["f1"][1] > 0, "采样和验证集 F1 的区间不含 0")
    doc.para("最终模型把三种数据混在一起训，并没有拖累新任务，反而比只训一种片段的模型好一些。测试集上，"
             "多轨的整段全对比只训多轨的模型高 "
             f"{f1(gm['ex'][0])} 个百分点（95% 区间 {pm(gm['ex'][1])} 到 {pm(gm['ex'][2])}），单轨高 {f1(gl['ex'][0])}"
             f"（{pm(gl['ex'][1])} 到 {pm(gl['ex'][2])}，在显著的边上）；音符 F1 高 {f1(gl['f1'][0])} 和 {f1(gm['f1'][0])}，"
             f"区间含 0，不算显著。采样时差距更明显：音符 F1 高 {f1(sl['f1'][0])} 和 {f1(sm['f1'][0])}，区间不含 0。"
             f"验证集上贪心解码的音符 F1 也高 {f1(vl['f1'][0])} 和 {f1(vm['f1'][0])}，区间不含 0。")
    doc.table(["测试集（%）", "单轨\n原模型", "单轨\n只训单轨", "单轨\n最终模型", "多轨\n原模型", "多轨\n只训多轨",
               "多轨\n最终模型"], [
        ["音符 F1"] + [x for t in tasks for x in (f1(base[t][0]), test(t, "sep"), test(t, "sft"))],
        ["整段全对"] + [x for t in tasks for x in (f1(base[t][1]), test(t, "sep", "greedy exact"),
                                               test(t, "sft", "greedy exact"))],
        ["格式合法"] + [x for t in tasks for x in ("–", test(t, "sep", "valid greedy / sample"),
                                               test(t, "sft", "valid greedy / sample"))],
        ["采样 4 个，至少 1 个整段全对且合法"] + [x for t in tasks for x in (f1(base[t][2]), test(t, "sep", "pass@4"),
                                                                 test(t, "sft", "pass@4"))],
    ], [0.28] + [0.12] * 6, "lrrrrrr")
    doc.note("前三行是贪心解码。原模型的格式合法率按另一套标准算（不要求结束符），和别的模型不可比，所以不列。"
             + ("原模型两列是验证集上的数。" if on_val else ""))

    doc.h3(f"{S['caption']}　按风格描述生成的本事还在不在")
    doc.para(f"用 MIDI-LLM 评测文件里的 {W['captions']} 条风格描述（这些文件谁都没训过），每条生成 1 个，"
             "按原模型的生成设置：写满 2,048 个 token，不许出结束符。看四项：格式合法（不算 1 秒以内的时间倒退，"
             "原模型的倒退几乎都是和弦里差 10 毫秒的先后颠倒）；有没有鼓；有没有鼓和描述是否一致；"
             "乐器 F1（生成里用到的乐器和描述列出的乐器比）。虚线是原曲开头本身的值，作为参照。", keep=True)
    doc.chart(draw_caption, 3.3, D)
    rows = [[name] + [f1(deg(D, *key, col)) for _, col in CAPTION_METRICS] for name, key, _ in CAPTION_SERIES]
    rows[-1][0] = "最终模型（原任务数据 10%）"
    rows.append(["原任务数据占 20%"] + [f1(deg(D, "sft_v0_r20 ep3", "不许", col)) for _, col in CAPTION_METRICS])
    rows.append(["原曲开头（参照）"] + [f1(deg(D, *CAPTION_REF, col)) for _, col in CAPTION_METRICS])
    doc.table(["模型（%）", "格式合法", "有鼓", "有没有鼓和描述一致", "乐器 F1"], rows,
              [0.34, 0.15, 0.12, 0.24, 0.15], "lrrrr")
    rv, ra = D["r10_r20"]["valid"], D["r10_r20"]["agree"]
    check(rv[1] < 0 < rv[2] and ra[1] > 0, "10% 和 20%：合法率差别不显著，鼓一致 10% 显著更好")
    doc.para(f"只训新任务后，合法率掉到 {f1(only_ok[0])}% 和 {f1(only_ok[1])}%，有鼓的只剩 "
             f"{f1(cap(only[0], DRUMS))}% 和 {f1(cap(only[1], DRUMS))}%。混进 10% 原任务数据后，合法率回到 {f1(sft_ok)}%，"
             f"有鼓 {f1(cap('sft_v0_r10 ep3', DRUMS))}%（原模型 {f1(cap('原版', DRUMS))}%）。原任务数据占 20% 时，"
             f"合法率 {f1(r20_ok)}%，和 10% 的差别不显著；有没有鼓和描述一致却从 {f1(cap('sft_v0_r10 ep3', AGREE))}% "
             f"降到 {f1(cap('sft_v0_r20 ep3', AGREE))}%（显著）。所以用 10%。")

    doc.h3("3.6　还做得不好的地方")
    nb1, nb4, p8, err = D["l1_bars"][1], D["l1_bars"][4], D["mt_parts8"], D["mt_err"]
    check(err["extra"] > err["missing"] > err["inst"], "多写的音最多，其次漏音，再次写错乐器")
    doc.bullets([
        f"按风格描述生成没有完全恢复：格式合法率比原模型低 {orig_ok - sft_ok:.1f} 个百分点，"
        f"乐器 F1 低 {cap('原版', INST) - cap('sft_v0_r10 ep3', INST):.1f}。",
        f"片段越长越难全对：单轨测试片段里，4 小节的整段全对只有 {f1(nb4[1])}%（{nb4[0]} 个片段），1 小节的是 {f1(nb1[1])}%。",
        f"声部越多越难全对：多轨测试片段里，8 个以上声部的整段全对只有 {f1(p8[1])}%（{p8[0]} 个片段）。"
        f"多轨的错里多写的音最多（{err['extra']:,} 个），其次是漏掉的（{err['missing']:,} 个）和写错乐器的"
        f"（{err['inst']:,} 个），答案共 {err['gold']:,} 个音。",
        "训练数据只有 4/4 拍、1–4 小节、片段内不变速的音乐，别的情况没有测过。"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="docs/sft_summary", help="output folder (default docs/sft_summary)")
    a = ap.parse_args(argv)
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    D = collect()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        figs = (("fig1_pipeline.png", draw_pipeline, (7.2, 2.6)), ("fig2_choices.png", draw_choices, (7.2, 3.3)),
                ("fig3_test.png", draw_test, (7.2, 3.0)), ("fig4_caption.png", draw_caption, (7.2, 3.5)))
        for name, draw, size in figs:
            fig = plt.figure(figsize=size)
            fig.patch.set_facecolor(PAGE)
            draw(fig, (0.2, 0.15, size[0] - 0.4, size[1] - 0.25), D)
            fig.savefig(out / name, dpi=200, facecolor=PAGE)
            plt.close(fig)
        pdf_path = out / "sft_summary.pdf"
        with PdfPages(pdf_path) as pdf:
            doc = Doc(pdf, TITLE)
            build(doc, D)
            doc.close()
            info = pdf.infodict()
            info["Title"] = TITLE
            info["Subject"] = "MIDI-LLM supervised fine-tuning: data, processing and results"
            pages = doc.n
    glyphs = sorted({str(w.message) for w in caught if "Glyph" in str(w.message)})
    for m in glyphs[:5]:
        print(f"[26] warning: {m}")
    show = lambda p: p.relative_to(ROOT) if p.is_relative_to(ROOT) else p  # noqa: E731
    print(f"[26] wrote {show(pdf_path)} ({pages} pages) and {len(figs)} PNGs in {show(out)}")
    return 1 if glyphs else 0


if __name__ == "__main__":
    sys.exit(main())
