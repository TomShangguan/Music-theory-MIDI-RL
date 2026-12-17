#!/usr/bin/env python
"""RL 从 SFT 模型出发（v3 配方）的报告，给项目外的人（队友）看：练的什么、怎么练的、测的什么、怎么测的、结果。

数都从项目自己的文件里读（不手抄），用 matplotlib 画七张图，和文字、表一起拼成一份 A4 PDF。正文不用内部代号。
对应关系：SFT 模型 = sft_v0（sft_v0_r10 ep3，合并后的 step 1383）；原模型 = slseanwu/MIDI-LLM_Llama-3.2-1B；
RL = runs/rl_v3_sftv0（rl_v3_sftv0_keyrange），RL 第 200 / 390 步 = 它的 step_00200 / step_00390 合并后的模型；
RL 配方 = bench/rl/grpo.py 的 v3 设置（rl_v3_keyrange 的参数，只换 --model）；基准 = bench/v3。

只读，不改任何文件：
  runs/sft_v0_r10/train_summary.md、run_args.json         SFT 模型的数据和设置
  runs/rl_v3_sftv0/args.json、log.jsonl、log_*.txt        RL 设置、每步记录、两个作业
  runs/bench_v3/v3_main_*/stats.jsonl、merge.txt          生成用时、合并检查
  runs/bench_v3/scores/v3_*                               打分报告（train/bench_v3_score.sh）
  runs/bench_v3/persample/v3_*.jsonl                      同一个打分程序的逐条结果（train/bench_v3_persample.py）：
                                                          每种组合的随机水平、按题目配对的 95% 区间
  runs/bench_v3/repeat/repeat.json、rows.jsonl            重复检查（scripts/35_bench_repeat.py）
  bench/v3/main.jsonl、main_range.jsonl                   题目
  bench/v0/reward.py                                      受限声部的跨度（只 import，不写 .pyc）
写：
  <out>/rl_v3_report.pdf、fig1_training.png、fig2_overview.png、fig3_by_k.png、fig4_types.png、fig5_combos.png、
        fig6_range.png、fig7_narrow.png（按在 PDF 里出现的顺序编号）
  --png DIR：每一页另存一张 PNG（校对用）

  python train/rl_v3_report.py [--out docs/rl_v3] [--png DIR] [--dump]   # 要有 matplotlib 的 Python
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
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Patch  # noqa: E402
from matplotlib.textpath import TextToPath  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
RUN = ROOT / "runs" / "rl_v3_sftv0"
SFT_RUN = ROOT / "runs" / "sft_v0_r10"
OUTS = ROOT / "runs" / "bench_v3"
SCORES = OUTS / "scores"
PERSAMPLE = OUTS / "persample"
REPEAT = OUTS / "repeat"

FONT, MONO = "PingFang SC", "Menlo"  # macOS; PingFang has CJK, Latin, − and →
# Colours: the dataviz reference palette, light mode, categorical slots 1-4 in order (validated: adjacent pairs pass
# CVD and normal-vision checks; slots 2-4 are under 3:1 on white, so every chart carries its numbers as labels).
PAGE, INK, INK2, MUTED, GRID, BASE = "#ffffff", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
CODE_BG = "#f6f5f2"
A4 = (8.27, 11.69)
SEMI = 600  # PingFang SC's heaviest weight
TITLE = "从 SFT 模型出发的 RL：训练过程与 v3 基准结果"
STOP = 20.0

MODELS = (  # key, name in the text, score tag, output folder, colour
    ("orig", "原模型", "v3_original", "v3_main_original", "#257de0"),
    ("sft", "SFT 模型", "v3_sft_v0_r10_step1383", "v3_main_sft_v0_r10_step1383", "#f47230"),
    ("rl200", "RL 第 200 步", "v3_rl_v3_sftv0_keyrange_step200", "v3_main_rl_v3_sftv0_keyrange_step200", "#00b894"),
    ("rl390", "RL 第 390 步", "v3_rl_v3_sftv0_keyrange_step390", "v3_main_rl_v3_sftv0_keyrange_step390", "#f2a600"),
)
KEYS = [m[0] for m in MODELS]
NAME = {m[0]: m[1] for m in MODELS}
COLOR = {m[0]: m[4] for m in MODELS}
REPEAT_NAME = {"orig": "original", "sft": "sftv0", "rl200": "step200", "rl390": "step390"}
INSTS = (("piano", "钢琴"), ("acoustic guitar", "木吉他"), ("electric guitar", "电吉他"), ("bass", "贝斯"))
KINDS = (("window", "上下限都给"), ("floor", "只给下限"), ("ceiling", "只给上限"))
FAMS = (("key", "调"), ("range", "音域"), ("polyphony", "多音"), ("intervals", "音程"))  # the scorer's order
FAM_ZH = dict(FAMS)
ALL_STOPS = (("5", "5"), ("10", "10"), ("15", "15"), ("20", "20"), ("30", "30"), ("45", "45"), ("60", "60"),
             ("90", "90"), ("full", "整条"))
K_GROUPS = (("all", "全部题目"), ("k1", "1 个约束"), ("k2", "2 个约束"), ("k3", "3 个约束"), ("k4", "4 个约束"))
COMPARE = (("rl390", "sft"), ("rl390", "rl200"))  # the paired differences the tables give
BOOT = 1000                                        # bootstrap resamples of the prompts, as the repeat check
PITCH_BINS = ((0, 8, "≤8"), (9, 12, "9–12"), (13, 16, "13–16"), (17, 20, "17–20"), (21, 24, "21–24"),
              (25, 32, "25–32"), (33, 999, "≥33"))

matplotlib.rcParams.update({"font.family": [FONT], "font.size": 9, "axes.unicode_minus": False,
                            "pdf.fonttype": 42, "svg.fonttype": "none"})


# --------------------------------------------------------------------------- reading the project's files


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def grab(pattern: str, text: str, what: str) -> re.Match:
    m = re.search(pattern, text)
    if not m:
        raise SystemExit(f"[rl_v3_report] cannot find {what} ({pattern!r})")
    return m


def as_int(s: str) -> int:
    return int(s.replace(",", ""))


def sft_facts() -> dict:
    ts = (SFT_RUN / "train_summary.md").read_text(encoding="utf-8")
    a = json.loads((SFT_RUN / "run_args.json").read_text(encoding="utf-8"))
    return {
        "single": as_int(grab(r"\(L1\): train ([\d,]+) rows", ts, "single-track rows")[1]),
        "multi": as_int(grab(r"\(MT\): train ([\d,]+) rows", ts, "multi-track rows")[1]),
        "replay": as_int(grab(r"\(REPLAY\): train ([\d,]+) rows", ts, "replay rows")[1]),
        "train": as_int(grab(r"all 3 files: train ([\d,]+) rows", ts, "train rows")[1]),
        "val": as_int(grab(r"all 3 files: train [\d,]+ rows, val ([\d,]+)", ts, "val rows")[1]),
        "steps": int(grab(r"total (\d+) steps", ts, "steps")[1]),
        "trainable": as_int(grab(r"trainable ([\d,]+) of", ts, "trainable")[1]),
        "params": as_int(grab(r"trainable [\d,]+ of ([\d,]+)", ts, "params")[1]),
        "minutes": float(grab(r"; ([\d.]+) min;", ts, "minutes")[1]),
        "gpu": grab(r"env: NVIDIA (\S+)", ts, "gpu")[1],
        "args": a,
    }


def rl_facts() -> dict:
    args = json.loads((RUN / "args.json").read_text(encoding="utf-8"))
    rows = {r["step"]: r for r in jsonl(RUN / "log.jsonl")}       # a resumed job's rows replace earlier ones
    steps = [rows[s] for s in sorted(rows)]
    resume = done = None
    for p in sorted(RUN.glob("log_*.txt")):
        t = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"resumed from step (\d+)", t)
        if m:
            resume = int(m[1])
        for m in re.finditer(r"DONE step=(\d+) elapsed_min=([\d.]+)", t):
            done = (done or []) + [(int(m[1]), float(m[2]))]
    if resume is None or not done or len(done) != 2:
        raise SystemExit("[rl_v3_report] expected two jobs (a budget stop and a resume) in runs/rl_v3_sftv0/log_*.txt")
    done.sort()
    med = lambda k, rs: statistics.median(r[k] for r in rs)  # noqa: E731
    return {"args": args, "steps": steps, "n": len(steps), "resume": resume, "jobs": done,
            "t_step": med("t_step", steps), "t_gen": med("t_gen", steps), "t_train": med("t_train", steps),
            "mem": max(r["gpu_mem_gb"] for r in steps), "kl_max": max((r["kl"], r["step"]) for r in steps)}


def block(steps: list[dict], lo: int, hi: int, key: str) -> float:
    return float(np.mean([r[key] for r in steps if lo <= r["step"] <= hi]))


def merge_facts(folder: str) -> dict:
    t = (OUTS / folder / "merge.txt").read_text(encoding="utf-8")
    m = grab(r"starting model (-?[\d.]+), adapter on top \((\d+) layers\) (-?[\d.]+), merged model (-?[\d.]+)", t, "merge")
    return {"start": float(m[1]), "layers": int(m[2]), "adapter": float(m[3]), "merged": float(m[4]),
            "ok": "CHECK OK" in t, "step": int(grab(r"step_(\d+)\.jsonl", t, "check step")[1])}


def items_facts() -> dict:
    items = jsonl(BENCH / "v3" / "main.jsonl")
    rng = [it for it in jsonl(BENCH / "v3" / "main_range.jsonl") if "parts" in it["params"].get("range", {})]
    parts = [p for it in rng for p in it["params"]["range"]["parts"]]
    ex = next(it for it in rng if it["combo"] == "key+range" and len(it["params"]["range"]["parts"]) == 2)
    ex2 = next(it for it in rng if {p["kind"] for p in it["params"]["range"]["parts"]} >= {"floor", "ceiling"})
    limits = defaultdict(Counter)                                  # combination -> polyphony limit -> prompts
    for it in items:
        if "polyphony" in it["params"]:
            limits[it["combo"]][it["params"]["polyphony"]["max"]] += 1
    return {"n": len(items), "combos": len({it["combo"] for it in items}), "range_items": len(rng),
            "by_n": Counter(len(it["params"]["range"]["parts"]) for it in rng),
            "by_inst": Counter(p["instrument"] for p in parts), "by_kind": Counter(p["kind"] for p in parts),
            "parts": len(parts), "examples": [ex, ex2], "range_items_by_id": {it["id"]: it for it in rng},
            "limits": limits}


def outputs(R, folder: str, range_items: dict) -> dict:
    """From one model's outputs: drums over the whole samples; for window ranges, the span of each restricted part
    that plays (at least 8 notes) in the sample cut at STOP s, and its requested width."""
    drum_lo = R.NOTE_OFFSET + 128 * 128
    n = drum_samples = drum_notes = notes = 0
    spans, widths = [], []
    for line in open(OUTS / folder / "out_0of1.jsonl", encoding="utf-8"):
        o = json.loads(line)
        t = o["tokens"]
        n += 1
        k = sum(drum_lo <= x < R.REST for x in t)
        drum_samples += k > 0
        drum_notes += k
        notes += sum(R.NOTE_OFFSET <= x < R.REST for x in t)
        it = range_items.get(o["id"])
        if it is None:
            continue
        v = it["params"]["range"]
        tk = t[:R.stop_index(t, STOP)[0]]
        if not R.score(tk, {"params": {"range": v}, "window_s": None})["gate"]:
            continue
        parts = R.parse_parts(tk)
        for p in v["parts"]:
            if p["kind"] != "window":
                continue
            pitches = [x.pitch for prog in p["programs"] for x in parts.get(prog, ())]
            if len(pitches) >= R.MIN_INSTRUMENT_NOTES:
                spans.append(max(pitches) - min(pitches))
                widths.append(R.v1.parse_pitch(p["high"]) - R.v1.parse_pitch(p["low"]))
    return {"n": n, "drum_samples": drum_samples / n, "drum_share": drum_notes / notes, "spans": spans,
            "widths": widths}


def drums_row(path: Path) -> tuple[float, float]:
    """(plays when named, plays when not named) at 20 s, from an instrument report's single-instrument table."""
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("Drums "):
            vals = [float(x) for x in re.findall(r"(\d+\.\d+)%", line)]
            return vals[2], vals[3]
    raise SystemExit(f"[rl_v3_report] no Drums row in {path}")


def repeat_facts() -> dict:
    rep = json.loads((REPEAT / "repeat.json").read_text(encoding="utf-8"))
    by = defaultdict(lambda: defaultdict(lambda: [0, 0]))          # model -> bin -> [samples, passed at 20 s]
    for r in jsonl(REPEAT / "rows.jsonl"):
        if r["model"] == "real clip":
            continue
        b = next(i for i, (lo, hi, _) in enumerate(PITCH_BINS) if lo <= r["pitches"] <= hi)
        by[r["model"]][b][0] += 1
        by[r["model"]][b][1] += bool(r["pass20"])
    strat = {}
    for k in KEYS:
        cells = by[REPEAT_NAME[k]]
        tot = sum(c[0] for c in cells.values())
        strat[k] = {"share": [cells[b][0] / tot for b in range(len(PITCH_BINS))],
                    "pass": [cells[b][1] / cells[b][0] if cells[b][0] else float("nan") for b in range(len(PITCH_BINS))],
                    "n": [cells[b][0] for b in range(len(PITCH_BINS))],
                    "all": sum(c[1] for c in cells.values()) / tot}

    def reweight(rates_of: str, mix_of: str) -> float:
        """rates_of's pass rate per bin, weighted by mix_of's share of samples per bin."""
        a, b = strat[rates_of], strat[mix_of]
        return sum(s * p for s, p in zip(b["share"], a["pass"]) if s > 0)
    rw = {(a, b): reweight(a, b) for a in KEYS for b in KEYS}
    return {"summary": {k: rep["summary"][REPEAT_NAME[k]] for k in KEYS}, "real": rep["summary"]["real clip"],
            "paired": rep["paired"], "strat": strat, "reweight": rw, "high": rep["high"], "strict": rep["strict"]}


def persample(tag: str, bt20: dict) -> dict:
    """One model's results per prompt at 20 s (train/bench_v3_persample.py), as arrays in the order of the prompts:
    all met, all met against the other values, and per type met / met against the other value (NaN where the prompt
    has no such constraint). Stops if their means are not the scorer's numbers (<tag>.json)."""
    ids, combo, k, am, ao = [], [], [], [], []
    tm, to = {f: [] for f, _ in FAMS}, {f: [] for f, _ in FAMS}
    for line in open(PERSAMPLE / f"{tag}.jsonl", encoding="utf-8"):
        r = json.loads(line)
        s = r["stops"]["20"]          # [gate, pitched, last onset, all met, all met (other), {type: [met, partial, other]}, ...]
        ids.append(r["id"])
        combo.append(r["combo"])
        k.append(r["k"])
        am.append(s[3])
        ao.append(s[4])
        for f, _ in FAMS:
            v = s[5].get(f)
            tm[f].append(np.nan if v is None else float(v[0]))
            to[f].append(np.nan if v is None else float(v[2]))
    P = {"ids": ids, "combo": np.array(combo), "k": np.array(k), "all": np.array(am, float), "other": np.array(ao, float),
         "type": {f: np.array(tm[f]) for f, _ in FAMS}, "type_other": {f: np.array(to[f]) for f, _ in FAMS}}
    same = lambda x, y: abs(x - y) < 1e-9  # noqa: E731
    ok = [same(P["all"].mean(), bt20["pass"]), same(P["other"].mean(), bt20["pass_shuffled"])]
    ok += [same(P["all"][P["k"] == n].mean(), bt20["by_k"][str(n)]) and
           same(P["other"][P["k"] == n].mean(), bt20["by_k_shuffled"][str(n)]) for n in (1, 2, 3, 4)]
    ok += [same(P["all"][P["combo"] == c].mean(), v) for c, v in bt20["by_combo"].items()]
    ok += [same(np.nanmean(P["type"][f]), bt20["type"][f]["pass"]) and
           same(np.nanmean(P["type_other"][f]), bt20["type"][f]["shuffled"]) and
           int((~np.isnan(P["type"][f])).sum()) == bt20["type"][f]["n"] for f, _ in FAMS]
    if not all(ok):
        raise SystemExit(f"[rl_v3_report] {tag}: the per-prompt rows do not give the scorer's numbers at 20 s")
    return P


def paired(x: np.ndarray, seed: int = 0) -> tuple[float, float, float]:
    """The mean of per-prompt differences, in points, and its 95% interval: the prompts resampled BOOT times with
    replacement (the same seed for every comparison)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    means = np.concatenate([x[rng.integers(0, n, size=(min(200, BOOT - s), n))].mean(axis=1) for s in range(0, BOOT, 200)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return 100 * float(x.mean()), 100 * float(lo), 100 * float(hi)


def breakdowns(PS: dict) -> dict:
    """At 20 s, per group of prompts (all; by number of constraints; by type, that constraint alone; by combination):
    each model's rate and chance level (%), and for each pair in COMPARE the paired difference of the rate ("met") and
    of the rate above chance ("above": per prompt, (met - met against the other values) of one model minus the
    other's)."""
    first = PS[KEYS[0]]
    order = [f for f, _ in FAMS]
    combos = sorted(set(first["combo"]), key=lambda c: (c.count("+"), [order.index(p) for p in c.split("+")]))
    groups = [("all", np.ones(len(first["all"]), bool)), *((f"k{n}", first["k"] == n) for n in (1, 2, 3, 4)),
              *((f"t:{f}", ~np.isnan(first["type"][f])) for f, _ in FAMS), *((f"c:{c}", first["combo"] == c) for c in combos)]
    out = {"combos": combos, "n": {}, "rate": {}, "diff": {}}
    for gid, m in groups:
        f = gid[2:] if gid.startswith("t:") else None
        met = {k: (PS[k]["type"][f] if f else PS[k]["all"])[m] for k in KEYS}
        oth = {k: (PS[k]["type_other"][f] if f else PS[k]["other"])[m] for k in KEYS}
        out["n"][gid] = int(m.sum())
        for k in KEYS:
            out["rate"][gid, k] = (100 * float(met[k].mean()), 100 * float(oth[k].mean()))
        for a, b in COMPARE:
            out["diff"][gid, a, b] = {"met": paired(met[a] - met[b]),
                                      "above": paired((met[a] - oth[a]) - (met[b] - oth[b]))}
    return out


def collect() -> dict:
    sys.dont_write_bytecode = True                       # the bench code is read only
    sys.path.insert(0, str(BENCH / "v0"))
    sys.path.insert(0, str(ROOT / "train"))
    import bench_v3_table as T                           # noqa: E402  (the parsers of the score reports)
    import reward as R                                   # noqa: E402
    D = {"sft": sft_facts(), "rl": rl_facts(), "items": items_facts(), "repeat": repeat_facts()}
    caps = Path(D["rl"]["args"]["captions"]).name        # the training captions, as the run's args name them
    D["train_captions"] = sum(1 for line in open(BENCH / "oscar" / "captions" / caps, encoding="utf-8") if line.strip())
    D["span_floor"] = json.loads((BENCH / "rl" / "part_stats.json").read_text(encoding="utf-8"))["span_floor"]
    ri = D["items"]["range_items_by_id"]
    D["models"] = {}
    for key, _, tag, folder, _ in MODELS:
        bt = json.loads((SCORES / f"{tag}.json").read_text(encoding="utf-8"))
        st = json.loads((OUTS / folder / "stats.jsonl").read_text(encoding="utf-8").splitlines()[-1])
        D["models"][key] = {
            "bt": bt["stops"], "samples": bt["samples"], "range": T.range_report(SCORES / f"{tag}_range.txt"),
            "respond": T.respond(SCORES / f"{tag}_range_respond.txt"), "inst": T.instruments(SCORES / f"{tag}_instruments.txt"),
            "drums_named": drums_row(SCORES / f"{tag}_instruments.txt"), "gen": st,
            "merge": merge_facts(folder) if (OUTS / folder / "merge.txt").exists() else None,
            "out": outputs(R, folder, ri)}
    widths = [R.v1.parse_pitch(p["high"]) - R.v1.parse_pitch(p["low"]) for it in ri.values()
              for p in it["params"]["range"]["parts"] if p["kind"] == "window"]
    D["width_median"], D["width_range"] = statistics.median(widths), (min(widths), max(widths))
    PS = {key: persample(tag, D["models"][key]["bt"]["20"]) for key, _, tag, _, _ in MODELS}
    if any(PS[k]["ids"] != PS[KEYS[0]]["ids"] for k in KEYS):
        raise SystemExit("[rl_v3_report] the per-prompt rows of the models are not in the same order")
    D["by"] = breakdowns(PS)
    return D


def dump(D: dict):
    """The numbers the text uses, to check them by eye."""
    rl, s = D["rl"], D["rl"]["steps"]
    print("SFT", {k: v for k, v in D["sft"].items() if k != "args"})
    print("RL steps", rl["n"], "resume", rl["resume"], "jobs", rl["jobs"], "t_step", rl["t_step"], "t_gen", rl["t_gen"],
          "t_train", rl["t_train"], "mem", rl["mem"], "kl max", rl["kl_max"])
    for lo, hi in ((1, 20), (41, 60), (191, 210), (381, 400)):
        print(f"  steps {lo}-{hi}:", {k: round(block(s, lo, hi, k), 3) for k in
                                      ("key_pass@20", "key_pass_chance@20", "range_pass@20", "range_pass_chance@20",
                                       "all_pass@20", "range_span", "kl", "pitch_classes", "range_play@20")})
    it = D["items"]
    print("items", it["n"], it["combos"], it["range_items"], dict(it["by_n"]), dict(it["by_inst"]), dict(it["by_kind"]),
          "window width median", D["width_median"])
    for k in KEYS:
        m = D["models"][k]
        b = m["bt"]
        o = m["out"]
        print(k, "all@10/20/30/full", [round(100 * b[x]["pass"], 1) for x in ("10", "20", "30", "full")],
              "chance", [round(100 * b[x]["pass_shuffled"], 1) for x in ("10", "20", "30", "full")],
              "last onset full", b["full"]["last_onset_s_median"], "gate20", round(100 * b["20"]["gate"], 1),
              "pitched20", b["20"]["pitched_median"])
        print("   range any", m["range"]["any"], "respond all", m["respond"][("all", "any")], "inst", m["inst"],
              "drums named", m["drums_named"])
        print("   window span median", statistics.median(o["spans"]), "under half",
              round(100 * np.mean([sp < w / 2 for sp, w in zip(o["spans"], o["widths"])]), 1), "drums",
              round(100 * o["drum_samples"], 1), round(100 * o["drum_share"], 1), "gen", m["gen"]["gen_s"],
              m["gen"]["tok_per_s"], "merge", m["merge"])
    rp = D["repeat"]
    for k in KEYS:
        st = rp["strat"][k]
        print("repeat", k, {x: rp["summary"][k][x] for x in ("repeat_median", "high", "strict", "pitches", "pc", "span")},
              "strat pass", [round(100 * p, 1) for p in st["pass"]], "share", [round(100 * x, 1) for x in st["share"]])
    print("reweight rl390 on sft mix", round(100 * rp["reweight"][("rl390", "sft")], 1),
          "sft on rl390 mix", round(100 * rp["reweight"][("sft", "rl390")], 1))
    by = D["by"]
    for gid in [g for g, _ in K_GROUPS] + [f"t:{f}" for f, _ in FAMS] + [f"c:{c}" for c in by["combos"]]:
        cell = lambda t: f"{t[0]:+.1f}[{t[1]:+.1f},{t[2]:+.1f}]"  # noqa: E731
        print(f"{gid:34s} n={by['n'][gid]:5d}", " ".join(f"{by['rate'][gid, k][0]:5.1f}({by['rate'][gid, k][1]:4.1f})"
                                                       for k in KEYS),
              " | ".join(f"{a}-{b} met {cell(by['diff'][gid, a, b]['met'])} above {cell(by['diff'][gid, a, b]['above'])}"
                         for a, b in COMPARE))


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
               ncol=ncol or len(handles), frameon=False, fontsize=8, handletextpad=0.4, columnspacing=1.6,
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


def smooth(ys: list[float], w: int = 15) -> list[float]:
    n = len(ys)
    return [float(np.mean(ys[max(0, i - w // 2):min(n, i + w // 2 + 1)])) for i in range(n)]


def dot_legend(fig, x: float, y: float, chance_label: str):
    legend_in(fig, x, y, [
        Line2D([], [], marker="o", ls="", color=INK2, markersize=6, label="满足率"),
        Line2D([], [], marker="o", ls="", markerfacecolor=PAGE, markeredgecolor=INK2, markeredgewidth=1.3,
               markersize=6, label=chance_label)])


def dumbbell(ax, rows: list[tuple[str, float, float]], xmax: float, step: float, names: bool = True):
    """One row per model, top to bottom: a hollow dot at chance, a filled dot at the rate, the rate as a label."""
    n = len(rows)
    for i, (k, met, ch) in enumerate(rows):
        y = n - 1 - i
        ax.plot([min(met, ch), max(met, ch)], [y, y], color=BASE, lw=1.6, zorder=1, solid_capstyle="round")
        ax.scatter([ch], [y], s=36, facecolor=PAGE, edgecolor=COLOR[k], linewidth=1.5, zorder=3)
        ax.scatter([met], [y], s=46, color=COLOR[k], edgecolor=PAGE, linewidth=0.8, zorder=4)
        ax.text(max(met, ch) + xmax * 0.04, y, f"{met:.1f}", va="center", ha="left", fontsize=7.5, color=INK)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(0, xmax * 1.17)
    ax.set_xticks(np.arange(0, xmax + 0.1, step))
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_yticks(range(n))
    ax.set_yticklabels([NAME[r[0]] for r in rows][::-1] if names else [""] * n)
    tidy(ax, "x")
    ax.spines["left"].set_visible(False)


# --------------------------------------------------------------------------- the four charts
# Each draws into ``rect`` = (left, top, width, height) in inches of ``fig``, so the same function makes the PDF's
# figure and the stand-alone PNG.


def draw_training(fig, rect, D):
    left, top, width, height = rect
    s = D["rl"]["steps"]
    x = [r["step"] for r in s]
    pct = lambda v, _: f"{v:.0f}%"  # noqa: E731
    panels = (
        ("调：满足率（训练题，20 秒）", (("key_pass@20", INK, "-", "满足率"), ("key_pass_chance@20", MUTED, "--", "随机水平")),
         100, (0, 100), pct),
        ("音域：满足率（带音域的训练题，20 秒）",
         (("range_pass@20", INK, "-", "满足率"), ("range_pass_chance@20", MUTED, "--", "随机水平")), 100, (0, 50), pct),
        ("受限声部的音高跨度（半音，30 秒）", (("range_span", INK, "-", None),), 1, (0, 24), lambda v, _: f"{v:.0f}"),
        ("KL（相对起点）", (("kl", INK, "-", None),), 1, (0, 0.08), lambda v, _: f"{v:.2f}"),
    )
    gx, gy, th, foot = 0.75, 0.42, 0.27, 0.36          # foot: the bottom row's tick labels and axis title
    pw = (width - gx) / 2 - 0.25
    ph = (height - gy - 2 * th - foot) / 2
    for i, (title, series, scale, ylim, fmt) in enumerate(panels):
        r, c = divmod(i, 2)
        x0 = left + 0.3 + c * (pw + gx)
        y0 = top + r * (ph + gy + th)
        text_in(fig, x0 - 0.3, y0, title, 8.5, INK, SEMI)
        ax = axes_in(fig, x0, y0 + th, pw, ph)
        tidy(ax, "y")
        for st in (200, 390):
            ax.axvline(st, color=BASE, lw=0.9, ls=":", zorder=1)
        for key, color, ls, lab in series:
            y = smooth([scale * row[key] for row in s])
            ax.plot(x, y, color=color, lw=1.7 if ls == "-" else 1.2, ls=ls, zorder=3)
            if lab:
                ax.text(406, y[-1], lab, fontsize=7, color=INK2, va="center", ha="left")
        ax.set_xlim(0, 400)
        ax.set_ylim(*ylim)
        ax.set_xticks([0, 100, 200, 300, 400])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(fmt))
        if i == 3:                                      # the KL panel has room under its line
            for st in (200, 390):
                ax.text(st - 5, ylim[0] + 0.03 * (ylim[1] - ylim[0]), f"第 {st} 步", fontsize=7, color=INK2,
                        ha="right", va="bottom")
        if r == 1:
            ax.set_xlabel("RL 步数", fontsize=7.5, color=INK2, labelpad=3)


def draw_overview(fig, rect, D):
    left, top, width, height = rect
    M = D["models"]
    b20 = lambda k: M[k]["bt"]["20"]  # noqa: E731
    panels = (
        ("全部约束满足（全部 15,000 道题）", [(k, 100 * b20(k)["pass"], 100 * b20(k)["pass_shuffled"]) for k in KEYS]),
        ("调（带调的题）", [(k, 100 * b20(k)["type"]["key"]["pass"], 100 * b20(k)["type"]["key"]["shuffled"]) for k in KEYS]),
        ("每件乐器的音域（8,000 道音域题）",
         [(k, 100 * b20(k)["type"]["range"]["pass"], 100 * b20(k)["type"]["range"]["shuffled"]) for k in KEYS]),
        ("乐器跟随（描述列出了乐器的题）", [(k, M[k]["inst"][1][0], M[k]["inst"][1][1]) for k in KEYS]),
    )
    lab_w, gx, gy, th, lg, foot = 0.8, 0.25, 0.36, 0.26, 0.32, 0.22
    pw = (width - 2 * lab_w - gx) / 2
    ph = (height - lg - gy - 2 * th - foot) / 2
    dot_legend(fig, left, top, "随机水平（同一条输出对照别的题）")
    for i, (title, rows) in enumerate(panels):
        r, c = divmod(i, 2)
        x0 = left + lab_w + c * (pw + lab_w + gx)
        y0 = top + lg + r * (ph + gy + th)
        text_in(fig, x0 - lab_w, y0, title, 8.5, INK, SEMI)
        dumbbell(axes_in(fig, x0, y0 + th, pw, ph), rows, 100, 25)


PCT = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%")


def bar_legend(fig, x: float, y: float):
    legend_in(fig, x, y, [Patch(facecolor=COLOR[k], label=NAME[k]) for k in KEYS]
              + [Line2D([], [], color=INK, lw=1.6, label="随机水平（同一条输出对照别的题）")])


def bars(ax, xs: list[float], groups: list[str], D, bw: float, labels: bool):
    """At each x, a bar per model (in KEYS order) at its rate in group gid, a black tick at its chance level."""
    for x, gid in zip(xs, groups):
        for j, k in enumerate(KEYS):
            xx = x + (j - (len(KEYS) - 1) / 2) * bw
            met, ch = D["by"]["rate"][gid, k]
            ax.bar(xx, met, width=bw, color=COLOR[k], edgecolor=PAGE, linewidth=0.7, zorder=2)
            ax.plot([xx - bw / 2, xx + bw / 2], [ch, ch], color=INK, lw=1.3, solid_capstyle="butt", zorder=3)
            if labels:
                ax.text(xx, max(met, ch) + 1.2, f"{met:.1f}", ha="center", va="bottom", fontsize=6.2, color=INK)


def draw_by_k(fig, rect, D):
    left, top, width, height = rect
    bar_legend(fig, left, top)
    lab_h = 0.42                                       # the two-line tick labels
    ax = axes_in(fig, left + 0.42, top + 0.38, width - 0.45, height - 0.38 - lab_h)
    tidy(ax, "y")
    bars(ax, list(range(len(K_GROUPS))), [g for g, _ in K_GROUPS], D, 0.19, True)
    ax.set_xticks(range(len(K_GROUPS)))
    ax.set_xticklabels([f"{lab}\n{D['by']['n'][g]:,} 道题" for g, lab in K_GROUPS], fontsize=7.5, color=INK, linespacing=1.4)
    ax.set_xlim(-0.55, len(K_GROUPS) - 0.45)
    ax.set_ylim(0, 70)
    ax.set_yticks([0, 20, 40, 60])
    ax.yaxis.set_major_formatter(PCT)


def draw_types(fig, rect, D):
    left, top, width, height = rect
    M = D["models"]
    legend_in(fig, left, top, [Line2D([], [], color=COLOR[k], lw=1.8, label=NAME[k]) for k in KEYS]
              + [Line2D([], [], color=INK2, lw=1.6, label="满足率"),
                 Line2D([], [], color=INK2, lw=1.1, ls=(0, (3, 2)), label="随机水平")])
    lg, lab_w, gx, gy, th, foot = 0.36, 0.42, 0.35, 0.36, 0.26, 0.36
    pw = (width - 2 * lab_w - gx) / 2
    ph = (height - lg - gy - 2 * th - foot) / 2
    xs = list(range(len(ALL_STOPS)))
    for i, (f, zh) in enumerate(FAMS):
        r, c = divmod(i, 2)
        x0 = left + lab_w + c * (pw + lab_w + gx)
        y0 = top + lg + r * (ph + gy + th)
        text_in(fig, x0 - lab_w, y0, f"{zh}（{D['by']['n']['t:' + f]:,} 道题）", 8.5, INK, SEMI)
        ax = axes_in(fig, x0, y0 + th, pw, ph)
        tidy(ax, "y")
        for k in KEYS:
            ty = [M[k]["bt"][s]["type"][f] for s, _ in ALL_STOPS]
            ax.plot(xs, [100 * t["shuffled"] for t in ty], color=COLOR[k], lw=1.1, ls=(0, (3, 2)), zorder=2)
            ax.plot(xs, [100 * t["pass"] for t in ty], color=COLOR[k], lw=1.7, marker="o", markersize=3.2,
                    markeredgecolor=PAGE, markeredgewidth=0.4, zorder=3)
        ax.set_xticks(xs)
        ax.set_xticklabels([lab for _, lab in ALL_STOPS])
        ax.set_xlim(-0.3, len(xs) - 0.7)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.yaxis.set_major_formatter(PCT)
        if r == 1:
            ax.set_xlabel("停止时间（秒）；整条 = 不截断", fontsize=7.5, color=INK2, labelpad=3)


def draw_combos(fig, rect, D):
    left, top, width, height = rect
    by = D["by"]
    bar_legend(fig, left, top)
    xs, x, spans = [], 0.0, []
    for n in (1, 2, 3, 4):                             # the combinations by number of constraints, a gap between
        first = x
        for c in by["combos"]:
            if c.count("+") + 1 == n:
                xs.append((x, c))
                x += 1
        spans.append((n, first, x - 1))
        x += 0.6
    lab_h = 0.95                                       # up to four lines of type names, then the group label
    ah = height - 0.38 - lab_h
    ax = axes_in(fig, left + 0.42, top + 0.38, width - 0.45, ah)
    tidy(ax, "y")
    bars(ax, [p for p, _ in xs], [f"c:{c}" for _, c in xs], D, 0.2, False)
    ax.set_xticks([p for p, _ in xs])
    ax.set_xticklabels(["\n".join(FAM_ZH[p] for p in c.split("+")) for _, c in xs], fontsize=7.5, color=INK,
                       linespacing=1.25)
    ax.set_xlim(-0.6, xs[-1][0] + 0.6)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(PCT)
    tr = ax.get_xaxis_transform()
    yb = -(46 / 72) / ah                               # below the tallest tick label, in axes fractions
    for n, a, b in spans:
        ax.plot([a - 0.42, b + 0.42], [yb, yb], transform=tr, clip_on=False, color=BASE, lw=0.8)
        ax.annotate(f"{n} 个约束", ((a + b) / 2, yb), xycoords=tr, xytext=(0, -3), textcoords="offset points",
                    ha="center", va="top", fontsize=7.5, color=INK2, fontweight=SEMI)


def draw_range(fig, rect, D):
    left, top, width, height = rect
    M = D["models"]
    lab_w, gx, th, lg, foot = 0.8, 0.2, 0.26, 0.32, 0.22
    pw = (width - lab_w - 2 * gx) / 3
    dot_legend(fig, left, top, "随机水平（同一件乐器、同一种音域）")
    for i, (kind, title) in enumerate(KINDS):
        rows = [(k, M[k]["respond"][("all", kind)][2], M[k]["respond"][("all", kind)][3]) for k in KEYS]
        x0 = left + lab_w + i * (pw + gx)
        text_in(fig, x0 if i else left, top + lg, title, 8.5, INK, SEMI)
        dumbbell(axes_in(fig, x0, top + lg + th, pw, height - lg - th - foot), rows, 60, 20, names=i == 0)


def draw_narrow(fig, rect, D):
    left, top, width, height = rect
    M, st = D["models"], D["repeat"]["strat"]
    gx, th = 0.55, 0.27
    pw = (width - gx) / 2 - 0.2
    ph = height - th - 0.42

    # left: spans of the restricted parts of window ranges
    x0 = left + 0.32
    text_in(fig, left, top, "上下限都给的受限声部：音高跨度（20 秒）", 8.5, INK, SEMI)
    ax = axes_in(fig, x0, top + th, pw, ph)
    tidy(ax, "y")
    data = [M[k]["out"]["spans"] for k in KEYS]
    bp = ax.boxplot(data, positions=list(range(len(KEYS))), widths=0.5, whis=(5, 95), showfliers=False,
                    patch_artist=True, medianprops={"color": INK, "lw": 1.6},
                    whiskerprops={"color": INK2, "lw": 0.9}, capprops={"color": INK2, "lw": 0.9})
    for patch, k in zip(bp["boxes"], KEYS):
        patch.set_facecolor(matplotlib.colors.to_rgba(COLOR[k], 0.45))
        patch.set_edgecolor(COLOR[k])
        patch.set_linewidth(1.0)
    for i, k in enumerate(KEYS):
        med = statistics.median(M[k]["out"]["spans"])
        ax.text(i + 0.3, med, f"{med:.0f}", fontsize=7.5, color=INK, va="center", ha="left")
    W = D["width_median"]
    ax.axhline(W, color=MUTED, lw=1.0, ls="--", zorder=1)
    ax.axhline(W / 2, color=MUTED, lw=0.9, ls=":", zorder=1)
    ax.legend(handles=[Line2D([], [], color=MUTED, lw=1.0, ls="--", label=f"要求的宽度（中位数 {W:.0f}）"),
                       Line2D([], [], color=MUTED, lw=0.9, ls=":", label="它的一半")],
              loc="upper right", frameon=False, fontsize=7, labelcolor=INK2, handlelength=2.2, borderaxespad=0.2)
    ax.set_xlim(-0.5, len(KEYS) - 0.5)
    ax.set_ylim(0, 50)
    ax.set_xticks(range(len(KEYS)))
    ax.set_xticklabels([NAME[k].replace("RL ", "RL\n") for k in KEYS])
    ax.set_ylabel("半音", fontsize=7.5, color=INK2, labelpad=2)

    # right: all met at 20 s by the number of distinct pitches in the first 30 s
    x1 = left + 0.32 + pw + gx + 0.1
    text_in(fig, x1 - 0.32, top, "按用到的音高数分组：全部约束满足（20 秒）", 8.5, INK, SEMI)
    ax = axes_in(fig, x1, top + th, pw, ph)
    tidy(ax, "y")
    xs = list(range(len(PITCH_BINS)))
    for k in KEYS:
        ys = [100 * p if n >= 100 else np.nan for p, n in zip(st[k]["pass"], st[k]["n"])]
        ax.plot(xs, ys, color=COLOR[k], lw=1.7, marker="o", markersize=4.5, markeredgecolor=PAGE,
                markeredgewidth=0.6, label=NAME[k], zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([b[2] for b in PITCH_BINS])
    ax.set_xlabel("前 30 秒用到的不同音高数", fontsize=7.5, color=INK2, labelpad=3)
    ax.set_ylim(0, 50)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.legend(loc="upper right", frameon=False, fontsize=7, labelcolor=INK2, handlelength=1.6, borderaxespad=0.2)


# --------------------------------------------------------------------------- the PDF


class Doc:
    """A4 pages built top-down: text that wraps by measured width, tables that continue on the next page, charts."""

    ML, MR, MT, MB = 0.8, 0.8, 0.75, 0.75

    def __init__(self, pdf: PdfPages, footer: str, png: Path | None = None):
        self.pdf, self.footer, self.png, self.n, self.fig = pdf, footer, png, 0, None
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
        if self.png:
            self.fig.savefig(self.png / f"page_{self.n:02d}.png", dpi=110, facecolor=PAGE)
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
            for t in re.findall(r"[A-Za-z0-9_.+\-–−/%@=<>~:#'×{},*]+|\s+|.", para):  # 1,383, 2–14, −0.21: one word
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
        text_in(self.fig, self.ML, self.y, s, 19, INK, SEMI)
        self.y += 0.46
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
    return f"{x:.1f}".replace("-", "−")


def pc(x: float) -> str:
    """A fraction as a percentage with one decimal."""
    return f1(100 * x)


def mc(met: float, chance: float) -> str:
    """A rate next to its chance level, both in %."""
    return f"{f1(met)}（{f1(chance)}）"


def sg(r: float) -> str:
    return f"{r:+.2f}".replace("-", "−")


def dr(x: float, y: float) -> float:
    """A difference of two rates as the text shows them (each rounded to 0.1), so it adds up for the reader."""
    return round(x, 1) - round(y, 1)


def ci(lo: float, hi: float) -> str:
    return f"95% 区间 {f1(lo)} 到 {f1(hi)}"


def kinds_label(item: dict) -> str:
    """'两件乐器的音域（都是上下限都给）' and the like, from an item's range parts."""
    parts = item["params"]["range"]["parts"]
    num = "一两三四"[len(parts) - 1] if len(parts) <= 4 else str(len(parts))
    count = Counter(p["kind"] for p in parts)
    zh = dict(KINDS)
    if len(count) == 1:
        kinds = f"都是{zh[parts[0]['kind']]}" if len(parts) > 1 else zh[parts[0]["kind"]]
    else:
        kinds = "、".join(f"{zh[k]} {count[k]} 个" for k, _ in KINDS if count[k])
    return f"{num}件乐器的音域（{kinds}）"


def check(ok: bool, what: str):
    """The wording of the PDF states these; stop if the numbers no longer agree."""
    if not ok:
        raise SystemExit(f"[rl_v3_report] the text says {what!r}, but the numbers no longer do; reword build()")


def build(doc: Doc, D: dict):
    S, RL, IT, RP, M = D["sft"], D["rl"], D["items"], D["repeat"], D["models"]
    a, s = RL["args"], RL["steps"]
    cols = [NAME[k] for k in KEYS]
    b = lambda k, stop="20": M[k]["bt"][stop]  # noqa: E731
    allp = lambda k, stop="20": 100 * b(k, stop)["pass"]  # noqa: E731
    allc = lambda k, stop="20": 100 * b(k, stop)["pass_shuffled"]  # noqa: E731
    typ = lambda k, f: (100 * b(k)["type"][f]["pass"], 100 * b(k)["type"][f]["shuffled"])  # noqa: E731
    rng = lambda k, key="any": M[k]["range"][key][1]  # noqa: E731  [all play, met, other]
    rsp = lambda k, g="all", kind="any": M[k]["respond"][(g, kind)]  # noqa: E731  [parts, play, met, other, share, other share, r low, r high]
    ins = lambda k: M[k]["inst"][1]  # noqa: E731  [all play, other, share playing, extra]
    out = lambda k: M[k]["out"]  # noqa: E731
    span = {k: statistics.median(out(k)["spans"]) for k in KEYS}
    narrow = {k: 100 * float(np.mean([sp < w / 2 for sp, w in zip(out(k)["spans"], out(k)["widths"])])) for k in KEYS}
    W, (wlo, whi) = D["width_median"], D["width_range"]
    rep, real, rpaired, rw = RP["summary"], RP["real"], RP["paired"], RP["reweight"]
    BY = D["by"]
    rt = lambda g, k: BY["rate"][g, k]  # noqa: E731  (rate, chance) in %
    df = lambda g, a, b, w="met": BY["diff"][g, a, b][w]  # noqa: E731  (difference, low, high) in points
    d_sft, d_200 = df("all", "rl390", "sft"), df("all", "rl390", "rl200")
    d_high = [100 * x for x in rpaired["step390 - sftv0"]["high"]]
    # the repeat check bootstrapped the same pass rates (its own resampling): the intervals must agree
    for d, key in ((d_sft, "step390 - sftv0"), (d_200, "step390 - step200")):
        check(all(abs(x - 100 * y) < 0.25 for x, y in zip(d, rpaired[key]["pass20"])), "两次 bootstrap 的区间一致")
    blk = lambda lo, hi, key, scale=100: scale * block(s, lo, hi, key)  # noqa: E731
    n = RL["n"]
    first, early, mid, last = (1, 20), (41, 60), (191, 210), (n - 19, n)
    floor20 = D["span_floor"]["20"]
    row4 = lambda f: [f(k) for k in KEYS]  # noqa: E731
    sft_gain = dr(allp("rl390"), allp("sft"))
    narrow_part = dr(100 * rw[("sft", "rl390")], allp("sft"))
    guard_low = {w: blk(*w, "range_guard_low") for w in ((1, 20), (41, 60), (191, 210), (n - 19, n))}

    check(allp("rl200") - allp("sft") > 15 and allp("rl390") - allp("sft") > 15, "RL 大幅提高全部约束满足")
    check(rsp("rl390", kind="window")[6] > 0.5 and rsp("rl390", kind="window")[7] > 0.5, "上下限都给时跟得上")
    for kind, idx in (("floor", 6), ("ceiling", 7)):
        r = rsp("rl390", kind=kind)
        check(r[idx] < 0 and r[2] - r[3] < 10, f"{kind}: 第 390 步满足率和随机水平差不多，相关为负")
    check(all(abs(rsp(k)[6]) < 0.1 and abs(rsp(k)[7]) < 0.1 for k in ("orig", "sft")), "RL 前不跟音域")
    check(span["rl390"] < span["sft"] and narrow["rl390"] > 40 and narrow["rl200"] < 20, "第 390 步变窄")
    check(out("rl390")["drum_samples"] > out("rl200")["drum_samples"] + 0.1, "第 390 步鼓更多")
    check(all(ins("orig")[0] > ins(k)[0] for k in KEYS[1:]) and ins("sft")[0] < ins("rl200")[0], "乐器跟随原模型最好")
    check(rep["rl390"]["high"] < rep["sft"]["high"] and d_high[2] < 0, "RL 第 390 步循环更少")
    check(all(abs(typ(k, f)[0] - typ(k, f)[1]) < 1.5 for k in KEYS for f in ("polyphony", "intervals")),
          "多音、音程在随机水平")
    check(blk(*early, "key_pass@20") > 80, "调在 60 步内学会")
    check(abs(blk(*early, "range_pass@20") - blk(*early, "range_pass_chance@20")) < 3, "前 60 步音域和随机一样")
    check(all(st_rl > st_sft for st_rl, st_sft, n_rl in zip(RP["strat"]["rl390"]["pass"], RP["strat"]["sft"]["pass"],
                                                           RP["strat"]["rl390"]["n"]) if n_rl >= 100),
          "音高数相同的输出里 RL 都更高")
    check(b("rl390")["polyphony_max"]["1"] < b("sft")["polyphony_max"]["1"], "同时 1 个音没有变好")
    check(d_200[1] > 0, "第 390 步比第 200 步高，区间不含 0")
    check(guard_low[last] > 2 * guard_low[first] and blk(*last, "range_span", 1) < blk(*mid, "range_span", 1) - 3,
          "防窄设置在起作用（被扣分的声部变多），但跨度照样变窄")
    check(all(abs(typ(k, "range")[0] - rng(k)[1]) < 0.05 and abs(typ(k, "range")[1] - rng(k)[2]) < 1 for k in KEYS),
          "两份打分报告的音域满足率一样，随机水平差不到 1 点")

    # the breakdowns of 5.2-5.4
    kg = [g for g, _ in K_GROUPS[1:]]
    check(all(rt(a, k)[0] > rt(b, k)[0] for k in KEYS for a, b in zip(kg, kg[1:])), "约束越多越难")
    check(all(df(g, "rl390", "sft", w)[1] > 0 for g, _ in K_GROUPS for w in ("met", "above")), "每一档 RL 都更高")
    check(df("k1", "rl390", "rl200")[1] < 0 < df("k1", "rl390", "rl200")[2]
          and all(df(g, "rl390", "rl200", "above")[1] > 0 for g, _ in K_GROUPS)
          and all(df(g, "rl390", "rl200")[1] > 0 for g in kg[1:]), "1 个约束时两步一样，高出随机的部分第 390 步多")
    for f in ("key", "range"):
        check(df(f"t:{f}", "rl390", "sft", "above")[1] > 0, f"{f}: 高出随机的部分变多")
    for f in ("polyphony", "intervals"):
        check(all(df(f"t:{f}", a, b_, "above")[1] < 0 < df(f"t:{f}", a, b_, "above")[2] for a, b_ in COMPARE),
              f"{f}: 高出随机的部分没变")
    key_stops = [100 * b(k, s)["type"]["key"]["pass"] for k in ("rl200", "rl390") for s, _ in ALL_STOPS[1:-1]]
    check(min(key_stops) > 95, "RL 的调在 10–90 秒都在 95% 以上")
    check(all(100 * b("rl390", s)["type"]["range"]["pass"] > 100 * b(k, s)["type"]["range"]["pass"]
              for s, _ in ALL_STOPS for k in KEYS[:3]), "每个停止时间音域都是第 390 步最高")
    pm = lambda k, m: 100 * b(k)["polyphony_max"][m]  # noqa: E731
    on8 = lambda k: 100 * b(k)["limit4_on_limit8_samples"]  # noqa: E731
    LINE = ("solo caption / limit 1 asked", "solo caption / limit 4 or 8 asked", "solo caption / no polyphony sentence")
    line = lambda k, g: 100 * b(k)["line"][g]  # noqa: E731
    check(all(abs(pm(k, "4") - on8(k)) < 3 for k in KEYS), "要求 4 个和要求 8 个按 4 个查差不多")
    check(all(line(k, LINE[0]) < max(line(k, g) for g in LINE[1:]) + 1.5 for k in KEYS), "要求单旋律没有用")
    shares = {c: cnt[1] / sum(cnt.values()) for c, cnt in IT["limits"].items()}
    lim1_all = sum(cnt[1] for cnt in IT["limits"].values()) / sum(sum(cnt.values()) for cnt in IT["limits"].values())
    no_iv = [c for c in shares if "intervals" not in c]
    check(all(shares[c] == 0 for c in shares if "intervals" in c) and min(shares[c] for c in no_iv) > lim1_all + 0.1,
          "上限 1 只出在不含音程的组合里")
    check(all(rt("c:polyphony", k)[0] < rt("c:polyphony", k)[1] for k in KEYS), "只有多音的组合满足率低于随机水平")
    neither = [c for c in BY["combos"] if "key" not in c and "range" not in c]
    check(all(df(f"c:{c}", "rl390", "sft", "above")[1] < 0 < df(f"c:{c}", "rl390", "sft", "above")[2] for c in neither),
          "不含调和音域的组合 RL 没有提高")
    lower = [c for c in BY["combos"] if df(f"c:{c}", "rl390", "rl200")[2] < 0]
    check(lower and all("intervals" in c and "range" not in c and rt(f"c:{c}", "rl390")[1] < rt(f"c:{c}", "rl200")[1]
                        and df(f"c:{c}", "rl390", "rl200", "above")[1] < 0 < df(f"c:{c}", "rl390", "rl200", "above")[2]
                        for c in lower), "第 390 步更低的组合都含音程、不含音域，随机水平一起降")
    with_kr = [c for c in BY["combos"] if "key" in c or "range" in c]
    check(all(df(f"c:{c}", "rl390", "sft", "above")[1] > 0 for c in with_kr), "含调或音域的组合都提高")
    half = statistics.median((df(f"c:{c}", "rl390", "sft")[2] - df(f"c:{c}", "rl390", "sft")[1]) / 2 for c in BY["combos"])

    # ---- title, overview, words
    doc.title(TITLE, "RL 配方、v3 基准和它的打分程序都原样使用，只把 RL 的起点换成我们的 SFT 模型"
                     f"　·　{dt.date.today():%Y-%m-%d}")
    doc.h2("概述")
    doc.bullets([
        f"做了什么：用 v3 基准配套的 RL 配方（训练代码、奖励和全部超参数都不改），从我们的 SFT 模型出发，在一张 L40S 上训练了 {n} 步；"
        f"然后在 v3 基准的 {IT['n']:,} 道题上测了四个模型：原模型、SFT 模型、RL 第 200 步、RL 第 390 步。四个模型的生成和打分设置完全相同。",
        f"RL 让模型明显更守约束：把生成截在 20 秒时，全部约束都满足的比例从 SFT 模型的 {f1(allp('sft'))}% 升到 "
        f"{f1(allp('rl200'))}%（第 200 步）和 {f1(allp('rl390'))}%（第 390 步），随机水平在 {f1(allc('sft'))}–"
        f"{f1(max(allc('rl200'), allc('rl390')))}% 之间。提升最大的是调：{f1(typ('sft', 'key')[0])}% → {f1(typ('rl390', 'key')[0])}%。",
        f"每件乐器的音域开始被遵循：音域满足率 {f1(typ('sft', 'range')[0])}% → {f1(typ('rl390', 'range')[0])}%"
        f"（随机水平 {f1(typ('rl390', 'range')[1])}%），"
        f"受限声部的最低音、最高音开始随要求的上下限移动（相关从 {sg(rsp('sft')[6])} 升到 {sg(rsp('rl390')[6])} 和 "
        f"{sg(rsp('rl390')[7])}），在训练时没见过的说法上也一样。但真正跟上的只有上下限都给的音域；只给下限或只给上限时，"
        "第 390 步的满足率和随机水平差不多。",
        f"拆开看：1–4 个约束的题，RL 都明显更高（4 个约束全部满足：SFT 模型 {f1(rt('k4', 'sft')[0])}%，第 390 步 "
        f"{f1(rt('k4', 'rl390')[0])}%，随机水平 {f1(rt('k4', 'rl390')[1])}%）；15 种组合里，提升都在含调或音域的组合上。"
        "多音和音程不在奖励里，四个模型都只在随机水平；按要求的上限分开看也一样，要求的上限不影响输出。",
        f"代价是声部变窄、鼓变多：第 390 步上下限都给的受限声部，音高跨度中位数只有 {span['rl390']:.0f} 个半音"
        f"（SFT 模型 {span['sft']:.0f}，要求的宽度中位数 {W:.0f}），{f1(narrow['rl390'])}% 用不到要求宽度的一半；"
        f"{pc(out('rl390')['drum_samples'])}% 的输出有鼓（第 200 步 {pc(out('rl200')['drum_samples'])}%）。"
        f"描述里列出的乐器全都在弹的比例，RL 后约 {f1(ins('rl390')[0])}%，仍低于原模型的 {f1(ins('orig')[0])}%。",
        f"提分不是靠循环或变窄换来的：RL 模型的循环比 SFT 模型还少；用到的音高数相同的输出里，RL 的满足率照样高得多；"
        f"按 SFT 模型的音高数分布重新加权后，第 390 步仍有 {pc(rw[('rl390', 'sft')])}%（实际 {f1(allp('rl390'))}%）。",
    ])

    doc.h2("名词解释")
    doc.table(["名词", "意思"], [
        ["MIDI-LLM", "根据文字描述生成 MIDI 的模型（slseanwu/MIDI-LLM_Llama-3.2-1B），基于 Llama 3.2 1B。MIDI 编成 token，"
                     "每个音 3 个：起音时间、时值、乐器和音高。它没有结束符，总是写满 2,046 个 token。下文叫「原模型」。"],
        ["LoRA", "一种省资源的微调方法：原模型的参数冻住，只训练每个线性层旁边加的一对窄矩阵（宽度叫 rank）。"],
        ["GRPO、KL", "GRPO：同一道题生成几个样本，按奖励在组内比较，奖励高于组内平均的样本被加强。"
                     "KL：训练中的模型离起点模型有多远，作为惩罚项防止跑得太远。"],
        ["停止时间", "把一条输出截在第一个起音在 T 秒及以后的音之前，当作生成在 T 秒停下；同一条输出可以按 10、20、30 秒各打一次分。"
                    "报告以 20 秒为主。"],
        ["门槛", "截下来的部分至少有 16 个有音高的音，任何时刻同时出现的事件不超过 64 个；过不了门槛就算所有约束都不满足。"],
        ["随机水平", "同一条输出拿去对照另一道题的同类要求（音域：同一件乐器的另一个音域）得到的满足率。不看题目的模型，"
                    "满足率就等于它；高出的部分才是在跟题目。表里写在括号中。"],
        ["高出随机", "满足率减随机水平。音乐的写法变了（比如更稀、更窄），满足率和随机水平会一起涨落；两个模型比较时，"
                    "比的是高出随机的部分，它才是跟着题目写的程度。"],
        ["受限声部", "题目给了音域的那件乐器（钢琴、木吉他、电吉他或贝斯）在输出里弹的所有音。"],
        ["相关 r", "要求的下限和声部最低音（或上限和最高音）之间的相关系数，两边都先减去这件乐器的均值，所以贝斯本来就比钢琴低不算数。"
                  "0 是不跟，越接近 1 越跟。"],
        ["半音、音级", "半音是相邻两个琴键的音高差，12 个半音是一个八度。音级不分八度（所有的 C 算一个），最多 12 个。"],
        ["百分点", "两个百分比直接相减的差，文中简称「点」。"],
    ], [0.14, 0.86], "ll")

    # ---- 1 what was trained
    doc.h2("1　练的什么")
    doc.h3("1.1　起点：SFT 模型")
    sa = S["args"]
    doc.para("RL 的起点是我们自己的 SFT 模型：在原模型上用 LoRA 微调，让它能照着逐音的文字描述写出对应的 MIDI"
             "（例如「Bar 1: C4@1 (1), E4@2 (1), G4@3 (2)」）。训练数据是从 MidiCaps 的 MIDI 文件里切出的 1–4 小节片段，"
             "每段用程序逐音写成文字；再混进约 10% 的原任务数据（风格描述 → MIDI），免得忘掉原来按风格描述生成的本事。"
             "它没有在带约束句（调、音域、多音、音程）的数据上训练过，v3 的约束对它是新任务。", keep=True)
    doc.table(["", "内容"], [
        ["训练数据", f"单轨片段 {S['single']:,} 条、多轨片段 {S['multi']:,} 条（片段逐音写成文字 → MIDI），"
                    f"原任务数据 {S['replay']:,} 条（风格描述 → MIDI），共 {S['train']:,} 条；另有 {S['val']} 条做验证"],
        ["训练设置", f"LoRA rank {sa['lora_r']}（alpha {sa['lora_alpha']}），学习率 {sa['lr']:g}（余弦衰减），每步 {sa['batch']} 条，"
                    f"{sa['epochs']:g} 轮共 {S['steps']:,} 步；训练的参数占全部的 {100 * S['trainable'] / S['params']:.1f}%"],
        ["用时", f"一张 NVIDIA {S['gpu']}，{S['minutes']:.0f} 分钟"],
        ["交给 RL", "LoRA 合并进模型后作为 RL 的起点；RL 在它上面再加一层新的 LoRA，KL 也以它为参照"],
    ], [0.14, 0.86], "ll")

    doc.h3("1.2　RL 配方")
    doc.para("RL 用 v3 基准配套的配方：训练代码、奖励和全部超参数都原样使用，唯一的改动是起点换成上面的 SFT 模型。", keep=True)
    doc.table(["", "设置"], [
        ["算法", f"GRPO：每步 {a['prompts_per_step']} 道题，每道题生成 {a['group']} 个样本，在组内比较；完全 on-policy，每步一次 AdamW 更新"],
        ["训练题", f"MidiCaps 训练划分的 {D['train_captions']:,} 条风格描述（去掉了调、速度、拍号、和弦），每条配 1–4 句约束，"
                  "15 种约束组合都有；约束句只用训练用的说法（每种约束留了一种说法，只在基准里出现）"],
        ["采样", f"每个样本 {a['max_tokens']:,} 个 token，温度 {a['temperature']:.1f}，top-p {a['top_p']:g}，top-k {a['top_k']}"],
        ["参数", f"LoRA rank {a['lora_r']}（alpha {a['lora_alpha']}），学习率 {a['lr']:g}（预热 {a['warmup']} 步），"
                f"梯度裁剪 {a['max_grad_norm']:g}，KL 系数 {a['beta']:g}（相对起点）"],
        ["长度", f"计划 {a['steps']} 步；每个作业有 {a['time_budget_min']:.0f} 分钟的时间预算，到点存检查点停下，下一个作业接着练"],
    ], [0.14, 0.86], "ll")
    doc.h4("奖励怎么算")
    fl = "、".join(f"{zh} {floor20[en]:g}" for en, zh in INSTS)
    doc.bullets([
        "只奖励调和音域。多音和音程的句子也出现在训练题里，但不计分。",
        "每个样本按截在 10、20、30 秒各打一次分，取平均；训练只用到 30 秒截断点之前的 token。",
        "门槛：有音高的音不到 16 个、某一时刻超过 64 个事件、或有音高的音不到四分之一，奖励为 0。",
        "要求减随机：每个约束的得分减去「把要求换成生成器的其他取值」时的期望得分（精确算出），所以不看题目的样本平均得 0，"
        "只有比别的要求更贴合这道题的样本才得分。",
        f"逐音记账：调外或音域外的每个音，在它自己的音符 token 上记一次惩罚（减去它在别的要求下也算违规的概率）；"
        f"音域按乐器分开比较。再加上整个样本的优势，权重 {a['w_seq']:g}。",
        f"防止钻空子：受限声部的音高跨度低于配方给这件乐器定的下限（20 秒时{fl} 个半音）时，在音域内得到的奖励按比例打折，"
        "低于下限的一半还要额外扣分；受限乐器到截断点还没弹满 8 个音，按最差处理。",
    ])

    # ---- 2 how it was trained
    doc.h2("2　怎么练的")
    (_, min1), (end2, min2) = RL["jobs"]
    m2, m3 = M["rl200"]["merge"], M["rl390"]["merge"]
    check(m2["ok"] and m3["ok"] and m2["step"] == 201 and m3["step"] == 391, "合并检查通过")
    doc.para(f"在 Brown 大学 OSCAR 集群的普通 gpu 分区上，用一张 NVIDIA L40S。每步约 {RL['t_step']:.0f} 秒："
             f"生成 {a['prompts_per_step'] * a['group']} 个样本约 {RL['t_gen']:.0f} 秒，训练约 {RL['t_train']:.0f} 秒；"
             f"显存峰值 {RL['mem']:.1f} GB。分两个作业：第一个作业到时间预算时停在第 {RL['resume']} 步（{min1:.0f} 分钟），"
             f"停下时存了检查点；第二个作业从第 {RL['resume']} 步接着练到第 {end2} 步（{min2:.0f} 分钟）。设置不变，没有哪一步被重练。")
    n4 = lambda x: f"{x:.4f}".replace("-", "−")  # noqa: E731
    check(abs(m2["adapter"] - m2["merged"]) < 1e-3 and abs(m3["adapter"] - m3["merged"]) < 1e-4, "合并前后一致")
    doc.para("测了两个时间点：第 200 步（原计划的长度）和第 390 步（续练后能做合并检查的最后一步，合并检查要用下一步的训练样本）。"
             "测之前把 LoRA 合并进模型，在下一步的 8 个训练样本上比较每个 token 的平均 log-prob："
             f"第 200 步合并前 {n4(m2['adapter'])}、合并后 {n4(m2['merged'])}，第 390 步合并前后都是 {n4(m3['merged'])}"
             f"（不加这层 LoRA 的起点模型是 {n4(m2['start'])} 和 {n4(m3['start'])}），合并没有改变模型。")

    doc.h3("2.1　训练过程")
    doc.chart(draw_training, 4.25, D)
    doc.note("训练题上的记录，不是基准题。每条线是相邻 15 步的平均（每步 16 道题 × 8 个样本）；虚线是随机水平，"
             "竖的点线是测了基准的两个时间点。音高跨度这里是受限声部音高的第 5 到第 95 百分位之差（配方防止变窄用的量）。")
    doc.table(["训练题上（20 秒，括号里是随机水平）", f"第 {first[0]}–{first[1]} 步", f"第 {early[0]}–{early[1]} 步",
               f"第 {mid[0]}–{mid[1]} 步", f"第 {last[0]}–{last[1]} 步"], [
        ["调满足率", *[mc(blk(*w, "key_pass@20"), blk(*w, "key_pass_chance@20")) for w in (first, early, mid, last)]],
        ["音域满足率", *[mc(blk(*w, "range_pass@20"), blk(*w, "range_pass_chance@20")) for w in (first, early, mid, last)]],
        ["全部约束满足率", *[f1(blk(*w, "all_pass@20")) for w in (first, early, mid, last)]],
        ["受限乐器全都弹满 8 个音", *[f1(blk(*w, "range_play@20")) for w in (first, early, mid, last)]],
        ["受限声部的音高跨度（30 秒，半音）", *[f1(blk(*w, "range_span", 1)) for w in (first, early, mid, last)]],
        ["跨度不到下限一半、被额外扣分的受限声部（30 秒）", *[f1(guard_low[w]) for w in (first, early, mid, last)]],
        ["平均用到的音级数", *[f1(blk(*w, "pitch_classes", 1)) for w in (first, early, mid, last)]],
        ["KL", *[f"{blk(*w, 'kl', 1):.3f}" for w in (first, early, mid, last)]],
    ], [0.36, 0.16, 0.16, 0.16, 0.16], "lrrrr")
    kl_max, kl_step = RL["kl_max"]
    doc.para(f"调学得最快：前 60 步里，训练题上的调满足率就从 {f1(blk(*first, 'key_pass@20'))}% 升到 "
             f"{f1(blk(*early, 'key_pass@20'))}%。音域慢得多：前 60 步满足率和随机水平一样"
             f"（{f1(blk(*early, 'range_pass@20'))}% 对 {f1(blk(*early, 'range_pass_chance@20'))}%），之后才拉开，"
             f"最后 20 步是 {f1(blk(*last, 'range_pass@20'))}% 对 {f1(blk(*last, 'range_pass_chance@20'))}%。"
             f"第 200 步以后受限声部明显变窄（跨度 {f1(blk(*mid, 'range_span', 1))} → {f1(blk(*last, 'range_span', 1))} 个半音）。"
             f"防止变窄的设置一直在起作用：跨度不到下限一半、被额外扣分的受限声部从 {f1(guard_low[first])}% 升到 "
             f"{f1(guard_low[last])}%，但没能拦住变窄。KL 也继续上升，最高 {kl_max:.3f}（第 {kl_step} 步）。")

    # ---- 3 what was tested
    doc.h2("3　测的什么")
    doc.para(f"v3 基准有 {IT['n']:,} 道题。每道题是一条 MidiCaps 测试划分的风格描述（去掉了调、速度、拍号、和弦，免得和约束冲突），"
             f"后面接 1–4 句约束；四种约束的 {IT['combos']} 种组合各 1,000 道。", keep=True)
    doc.table(["约束", "题目要求", "怎么算满足"], [
        ["调", "30 个调名之一（15 个大调和它们的关系小调）", "所有有音高的音都在这个调的音阶里"],
        ["音域（每件乐器）", "从描述里提到的钢琴、木吉他、电吉他、贝斯中挑 1 件到全部，各给一个音域：上下限都给，或只给下限，或只给上限",
         "这件乐器的音全在音域内，而且至少弹了 8 个音；限了几件，几件都要满足"],
        ["多音", "每件乐器同时最多 1、4 或 8 个音", "每件乐器在每个起音时刻同时发声的音不超过上限"],
        ["音程", "禁止 1–2 种音程（按半音数）", "同时发声的两个音不能正好差这些半音数"],
    ], [0.15, 0.47, 0.38], "lll")
    bi, bk, bn = IT["by_inst"], IT["by_kind"], IT["by_n"]
    doc.para(f"带音域的题 {IT['range_items']:,} 道，共 {IT['parts']:,} 个乐器音域：" +
             "、".join(f"{zh} {bi[en]:,}" for en, zh in INSTS) + "；" +
             "、".join(f"{zh} {bk[en]:,} 个" for en, zh in KINDS) +
             f"。上下限都给的音域宽 {wlo}–{whi} 个半音（中位数 {W:.0f}）。限 1 件乐器的题 {bn[1]:,} 道，2 件 {bn[2]:,} 道，"
             f"3–4 件 {bn[3] + bn[4]} 道。每种约束有 4 种说法，最后一种只在基准里出现，训练时没见过。")
    ex1, ex2 = IT["examples"]
    zh_fam = {"key": "调", "range": "音域", "polyphony": "多音", "intervals": "音程"}
    lab = lambda it: " + ".join(kinds_label(it) if f == "range" else zh_fam[f] for f in it["families"])  # noqa: E731
    doc.examples([(f"例 1：{lab(ex1)}", ex1["prompt"]), (f"例 2：{lab(ex2)}", ex2["prompt"])])
    doc.para("另外还有一个单独的「乐器跟随」分数：描述里列出的乐器（最多 5 件，含鼓）是不是都至少弹了 8 个音。它不计入「全部约束满足」。")

    # ---- 4 how it was tested
    doc.h2("4　怎么测的")
    doc.h3("4.1　生成")
    gen = [M[k]["gen"]["gen_s"] / 60 for k in KEYS]
    onset = {k: b(k, "full")["last_onset_s_median"] for k in KEYS}
    doc.bullets([
        "四个模型用完全相同的设置：每道题 1 个样本，2,046 个 token（写满为止），温度 1.0、top-p 0.98、top-k 50、随机种子 0，"
        "生成时不按时间截断。",
        f"用 vLLM 在一张 L40S 上生成，每个模型 15,000 道题约 {min(gen):.0f}–{max(gen):.0f} 分钟。原模型就是不加任何微调的 "
        "MIDI-LLM；SFT 模型和两个 RL 模型都是 LoRA 合并后的模型。",
        "整条输出的最后一个起音（中位数）：" + "，".join(f"{NAME[k]} {onset[k]:.1f} 秒" for k in KEYS) + "。",
        "生成后逐条核对过：每个模型 15,000 条，顺序和题目文件一致，每条都是 2,046 个 token；同一道题上，任意两个模型的前 64 个 "
        "token 都不相同。",
    ])
    doc.h3("4.2　打分")
    doc.bullets([
        "用 v3 基准自带的打分程序，一行没改（它会把报告写进自己的代码目录，所以在代码的副本里跑）。",
        "按停止时间打分：每条输出截在 10、20、30 秒各算一次，以 20 秒为主；过不了门槛的算不满足。",
        "每个数都配随机水平：同一条输出对照另一道题的同类要求；音域对照同一件乐器的其他音域。",
        "音域再细看一层：只看弹了至少 8 个音的受限声部，比较满足率和随机水平（这里对照同一件乐器、同一种音域），"
        "并算要求的上下限和声部最低 / 最高音的相关。满足率只说明过没过；相关才能分清是跟着要求走，还是只是弹得窄、碰巧过了。",
        "打分程序只给平均数。为了给每种组合算随机水平、给两个模型的差算区间，又用它自己的逐条打分函数、同样的随机对照，"
        "把每条输出重算了一遍；逐条结果的平均数和它的报告一个不差。",
        "另外从输出里算了：上下限都给的受限声部的音高跨度（最高音减最低音）、鼓有多少，以及每条输出前 30 秒的重复程度（见 5.8）。",
        f"误差：15,000 道题的满足率，两个模型差 1 个百分点左右就超出随机波动。例如第 390 步比第 200 步高 "
        f"{f1(dr(allp('rl390'), allp('rl200')))} 点，{ci(d_200[1], d_200[2])}（按题目配对、重抽 {BOOT:,} 次的 bootstrap，"
        f"下文的区间都这样算）。题目越少区间越宽：每种组合只有 1,000 道题，区间约 ±{half:.0f} 点。",
    ])

    # ---- 5 results
    doc.h2("5　结果")
    doc.h3("5.1　总体")
    doc.chart(draw_overview, 3.3, D)
    doc.note("20 秒时。实心点是满足率，空心点是随机水平，数字是满足率（%）。")
    doc.table(["%（括号里是随机水平）", *cols], [
        *[[f"全部约束满足，{st} 秒", *row4(lambda k, st=st: mc(allp(k, st), allc(k, st)))] for st in ("10", "20", "30")],
        ["全部约束满足，整条输出", *row4(lambda k: mc(allp(k, "full"), allc(k, "full")))],
        ["过门槛（20 秒）", *row4(lambda k: pc(b(k)["gate"]))],
        ["前 20 秒有音高的音（中位数，个）", *row4(lambda k: f"{b(k)['pitched_median']:.0f}")],
    ], [0.36, 0.16, 0.16, 0.16, 0.16], "lrrrr")
    gap = {k: dr(allp(k), allc(k)) for k in KEYS}
    pcs = {k: rep[k]["pc"] for k in KEYS}
    doc.bullets([
        "全部约束满足率高出随机水平的部分：" + "，".join(f"{NAME[k]} {f1(gap[k])} 点" for k in KEYS) +
        f"。第 390 步比 SFT 模型高 {f1(sft_gain)} 点（{ci(d_sft[1], d_sft[2])}），"
        f"比第 200 步高 {f1(dr(allp('rl390'), allp('rl200')))} 点（{ci(d_200[1], d_200[2])}）。",
        f"RL 后几乎所有输出都过门槛（{pc(b('rl200')['gate'])}% 和 {pc(b('rl390')['gate'])}%，SFT 模型 {pc(b('sft')['gate'])}%），"
        f"前 20 秒的音也比 SFT 模型多（中位数 {b('rl200')['pitched_median']:.0f} 和 {b('rl390')['pitched_median']:.0f} 个，"
        f"SFT 模型 {b('sft')['pitched_median']:.0f} 个），但比原模型（{b('orig')['pitched_median']:.0f} 个）稀。",
        "下面三节把它拆开：按一道题有几个约束（5.2），每种约束单独看（5.3），15 种约束组合逐个看（5.4）。",
    ])

    def sgn(x: float) -> str:
        return "0.0" if abs(x) < 0.05 else f"{x:+.1f}".replace("-", "−")

    def dcell(g: str, a: str, b_: str, w: str) -> str:
        """A paired difference as the table's rates show it (rounded first, so it adds up), with its interval."""
        (ma, ca), (mb, cb) = rt(g, a), rt(g, b_)
        shown = dr(ma, mb) if w == "met" else dr(ma, ca) - dr(mb, cb)
        _, lo, hi = df(g, a, b_, w)
        check(lo - 0.1 <= shown <= hi + 0.1, f"{g} {a}-{b_} {w}: 差值在区间里")
        return f"{sgn(shown)}（{f1(lo)} 到 {f1(hi)}）"

    def diff_table(groups):
        doc.table(["差值，点（95% 区间）", "第 390 步减 SFT 模型：满足率", "第 390 步减 SFT 模型：高出随机",
                   "第 390 步减第 200 步：满足率", "第 390 步减第 200 步：高出随机"],
                  [[lab, *[dcell(g, a, b_, w) for a, b_ in COMPARE for w in ("met", "above")]] for g, lab in groups],
                  [0.16, 0.21, 0.21, 0.21, 0.21], "lrrrr", size=8.0)

    # ---- 5.2 by number of constraints
    doc.h3("5.2　按约束个数分组")
    nk = BY["n"]
    doc.para(f"一道题有 1–4 个约束：1 个约束的题 {nk['k1']:,} 道，2 个的 {nk['k2']:,} 道，3 个的 {nk['k3']:,} 道，"
             f"4 个都有的 {nk['k4']:,} 道。约束越多，要同时满足的越多。20 秒时；柱子是满足率，柱子上的黑横线是同一个模型的随机水平。",
             keep=True)
    doc.chart(draw_by_k, 2.45, D)
    doc.table(["20 秒，%（括号里是随机水平）", "题数", *cols],
              [[lab, f"{nk[g]:,}", *row4(lambda k, g=g: mc(*rt(g, k)))] for g, lab in K_GROUPS],
              [0.24, 0.08, 0.17, 0.17, 0.17, 0.17], "lrrrrr")
    diff_table(K_GROUPS)
    doc.note("高出随机：每道题的「满足减随机」在两个模型之间相减再平均，扣掉了随机水平本身的变化。区间按题目配对重抽得到；"
             "差值按表里四舍五入后的数相减，所以和表对得上。")
    k1 = {k: rt("k1", k) for k in KEYS}
    iv1 = {k: rt("c:intervals", k) for k in KEYS}
    ones = [c for c in BY["combos"] if "+" not in c]
    drop1 = {c: rt(f"c:{c}", "rl200")[1] - rt(f"c:{c}", "rl390")[1] for c in ones}
    check(max(drop1, key=drop1.get) == "intervals" and drop1["intervals"] > sum(drop1.values()) / 2,
          "1 个约束的随机水平降低，一大半来自只有音程的题")
    doc.bullets([
        "四个模型都是约束越多越难。RL 在每一档都明显更高，高出随机的部分也都变多了（区间都在 0 以上）。"
        f"4 个约束全部满足的题，SFT 模型 {f1(rt('k4', 'sft')[0])}%（随机 {f1(rt('k4', 'sft')[1])}%），"
        f"第 390 步 {f1(rt('k4', 'rl390')[0])}%（随机 {f1(rt('k4', 'rl390')[1])}%）。",
        f"第 390 步比第 200 步多出来的在 2–4 个约束的题上。只有 1 个约束时，两者的满足率一样（{f1(k1['rl200'][0])}% 和 "
        f"{f1(k1['rl390'][0])}%），但第 390 步的随机水平低了 {f1(dr(k1['rl200'][1], k1['rl390'][1]))} 点，所以高出随机的部分反而多了 "
        f"{f1(dr(k1['rl390'][0], k1['rl390'][1]) - dr(k1['rl200'][0], k1['rl200'][1]))} 点。随机水平降的一大半来自只有音程一个约束的题"
        f"（{f1(iv1['rl200'][1])}% → {f1(iv1['rl390'][1])}%，见 5.4）。",
    ])

    # ---- 5.3 each type alone
    doc.h3("5.3　每种约束单独看")
    n_type = nk["t:key"]
    check(len({nk[f"t:{f}"] for f, _ in FAMS}) == 1, "每种约束的题数一样")
    doc.para(f"这里不看一道题的约束是不是全部满足，只看某一种约束本身：把含这种约束的题都拿来（每种约束出现在 15 种组合里的 8 种，"
             f"共 {n_type:,} 道题），只检查这一条，不管同一道题里的其他约束。过不了门槛的算不满足，随机水平也这样算。", keep=True)
    doc.table(["20 秒，%（括号里是随机水平）", *cols], [[zh, *row4(lambda k, f=f: mc(*rt(f"t:{f}", k)))] for f, zh in FAMS],
              [0.32, 0.17, 0.17, 0.17, 0.17], "lrrrr")
    diff_table([(f"t:{f}", zh) for f, zh in FAMS])
    doc.chart(draw_types, 4.1, D)
    doc.note("每种约束在不同停止时间的满足率（实线）和随机水平（虚线），颜色区分模型；「整条」是不截断的整条输出。")
    kf = {k: 100 * b(k, "full")["type"]["key"]["pass"] for k in KEYS}
    kgap = {k: dr(*rt("t:key", k)) for k in ("rl200", "rl390")}
    check(all(75 < g_ < 85 for g_ in kgap.values()), "调比随机水平高 80 点左右")
    pi = {f: [rt(f"t:{f}", k) for k in KEYS] for f in ("polyphony", "intervals")}
    pgap = max(abs(dr(m_, c_)) for v in pi.values() for m_, c_ in v)
    doc.bullets([
        f"调：RL 后几乎全学会了（{f1(rt('t:key', 'rl200')[0])}% 和 {f1(rt('t:key', 'rl390')[0])}%），10 到 90 秒的每个停止时间都在 "
        f"95% 以上，整条输出也有 {f1(kf['rl200'])}% 和 {f1(kf['rl390'])}%。RL 模型的随机水平也变高了"
        f"（{f1(rt('t:key', 'rl200')[1])}% 和 {f1(rt('t:key', 'rl390')[1])}%），因为它们用的音级更少（前 30 秒中位数 "
        f"{pcs['rl200']:.0f} 和 {pcs['rl390']:.0f} 个，SFT 模型 {pcs['sft']:.0f} 个），同一段音乐能同时落在更多的调里；"
        "但满足率仍比随机水平高 80 点左右。",
        f"音域：RL 后 {f1(rt('t:range', 'rl200')[0])}% 和 {f1(rt('t:range', 'rl390')[0])}%（随机 {f1(rt('t:range', 'rl200')[1])}% 和 "
        f"{f1(rt('t:range', 'rl390')[1])}%），每个停止时间都是第 390 步最高。按乐器、按音域种类拆开见 5.5。",
        f"多音和音程：满足率在模型之间差得不少（多音 {f1(min(m_ for m_, _ in pi['polyphony']))}%–"
        f"{f1(max(m_ for m_, _ in pi['polyphony']))}%，音程 {f1(min(m_ for m_, _ in pi['intervals']))}%–"
        f"{f1(max(m_ for m_, _ in pi['intervals']))}%），但随机水平跟着一起变，每个模型的满足率和随机水平都只差 {f1(pgap)} 点以内。"
        "差别来自各模型写的音乐本身（比如同时响的音多不多），不是照着要求写。RL 不奖励这两种约束，高出随机的部分也没变（区间都包含 0）。",
    ])

    doc.h4("部分得分")
    doc.para("打分程序还给每种约束算一个 0 到 1 的部分得分，看差多少：调是有音高的音里落在音阶内的比例；音域是受限乐器的音落在音域内的比例"
             "（没弹满 8 个音算 0，限了几件乐器就取平均）；多音是每件乐器的起音时刻里没超上限的比例；音程是同时发声的音对里没碰上"
             "被禁音程的比例。过不了门槛的算 0。打分程序没有给它算随机水平。", keep=True)
    part = lambda k, f: b(k)["type"][f]["partial"]  # noqa: E731
    doc.table(["部分得分（20 秒）", *cols], [[zh, *row4(lambda k, f=f: f"{part(k, f):.3f}")] for f, zh in FAMS],
              [0.32, 0.17, 0.17, 0.17, 0.17], "lrrrr")
    check(0.7 < part("rl390", "range") < 0.8 and min(part(k, "key") for k in ("rl200", "rl390")) > 0.99,
          "音域部分得分约四分之三，调接近 1")
    doc.para(f"RL 后几乎每个音都在调内（{part('rl200', 'key'):.3f} 和 {part('rl390', 'key'):.3f}）。音域的部分得分从 SFT 模型的 "
             f"{part('sft', 'range'):.3f} 升到 {part('rl200', 'range'):.3f} 和 {part('rl390', 'range'):.3f}：第 390 步受限乐器的音"
             f"平均约四分之三落在音域内，但约束要求全部落在里面，所以满足率只有 {f1(rt('t:range', 'rl390')[0])}%。")

    doc.h4("多音按上限分开看")
    nl = b("sft")["line_n"]
    lim_n = {m: sum(cnt[m] for cnt in IT["limits"].values()) for m in (1, 4, 8)}
    check(all(abs(pm(k, "1") - line(k, LINE[0])) < 1e-6 for k in KEYS) and nl[LINE[0]] == lim_n[1],
          "上限 1 的题就是独奏描述、要求上限 1 的题")
    doc.para("多音要求每件乐器同时最多 1、4 或 8 个音；上限 1 只配给独奏的描述（最多一件有音高的乐器）。按上限分开后，随机水平不好算"
             "（随机抽到的上限和题目的不一样），所以换个比法：同样的检查，题目要求时和没要求时比。", keep=True)
    doc.table(["20 秒，%", "题数", *cols], [
        ["要求最多 1 个（都是独奏描述）：满足", f"{lim_n[1]:,}", *row4(lambda k: f1(pm(k, "1")))],
        ["独奏描述、要求 4 或 8 个：按 1 个检查", f"{nl[LINE[1]]:,}", *row4(lambda k: f1(line(k, LINE[1])))],
        ["独奏描述、没有多音要求：按 1 个检查", f"{nl[LINE[2]]:,}", *row4(lambda k: f1(line(k, LINE[2])))],
        ["要求最多 4 个：满足", f"{lim_n[4]:,}", *row4(lambda k: f1(pm(k, "4")))],
        ["要求最多 8 个：按 4 个检查", f"{lim_n[8]:,}", *row4(lambda k: f1(on8(k)))],
        ["要求最多 8 个：满足", f"{lim_n[8]:,}", *row4(lambda k: f1(pm(k, "8")))],
    ], [0.36, 0.08, 0.14, 0.14, 0.14, 0.14], "lrrrrr")
    d48 = max(abs(dr(pm(k, "4"), on8(k))) for k in KEYS)
    orig_line = [line("orig", g) for g in LINE]
    check(max(orig_line) < 3.5, "原模型几乎不写单旋律")
    doc.bullets([
        f"模型不看上限：要求最多 4 个时满足的比例，和要求最多 8 个的题按 4 个检查差不多（第 390 步 {f1(pm('rl390', '4'))}% 对 "
        f"{f1(on8('rl390'))}%；四个模型都只差 {f1(d48)} 点以内）。",
        f"独奏描述里，要求「同时最多 1 个音」并没有让输出更多地写成单旋律：第 390 步要求时 {f1(line('rl390', LINE[0]))}%，没要求时 "
        f"{f1(line('rl390', LINE[1]))}% 和 {f1(line('rl390', LINE[2]))}%；SFT 模型要求时反而更低（{f1(line('sft', LINE[0]))}% 对 "
        f"{f1(line('sft', LINE[1]))}% 和 {f1(line('sft', LINE[2]))}%）。原模型几乎从不写成单旋律（3% 左右）。",
    ])

    # ---- 5.4 the 15 combinations
    doc.h3("5.4　15 种组合逐个看")
    doc.para("每种组合 1,000 道题，20 秒时。图里每组四根柱子依次是原模型、SFT 模型、RL 第 200 步、RL 第 390 步，黑横线是各自的随机水平；"
             "表里是同样的数，最后一列是第 390 步减 SFT 模型的高出随机的部分。", keep=True)
    doc.chart(draw_combos, 3.4, D)
    combo_lab = lambda c: "四种都有" if c.count("+") == len(FAMS) - 1 else " + ".join(FAM_ZH[p] for p in c.split("+"))  # noqa: E731
    doc.table(["20 秒，%（括号里是随机水平）", *cols, "第 390 步减 SFT：高出随机（95% 区间）"],
              [[combo_lab(c), *row4(lambda k, c=c: mc(*rt(f"c:{c}", k))), dcell(f"c:{c}", "rl390", "sft", "above")]
               for c in BY["combos"]], [0.17, 0.14, 0.14, 0.14, 0.14, 0.27], "lrrrrr", size=8.0)
    with_r = [c for c in BY["combos"] if "range" in c]
    check(all(df(f"c:{c}", "rl390", "rl200")[1] > 0 for c in with_r), "含音域的组合第 390 步都比第 200 步高")
    sh = [shares[c] for c in no_iv]
    lab_list = lambda cs: "、".join(combo_lab(c) for c in cs)  # noqa: E731
    doc.bullets([
        f"提升都在含调或音域的 {len(with_kr)} 种组合上：第 390 步高出随机的部分比 SFT 模型多，区间都在 0 以上。只有调一个约束时，"
        f"满足率从 SFT 模型的 {f1(rt('c:key', 'sft')[0])}% 升到 {f1(rt('c:key', 'rl390')[0])}%；含音域的 {len(with_r)} 种组合，"
        f"第 390 步又都比第 200 步高（区间都在 0 以上），例如调 + 音域 {f1(rt('c:key+range', 'rl200')[0])}% → "
        f"{f1(rt('c:key+range', 'rl390')[0])}%。",
        f"不含调也不含音域的 {len(neither)} 种组合（{lab_list(neither)}），RL 没有提高：高出随机的部分和 SFT 模型比，区间都包含 0。",
        f"第 390 步比第 200 步明显更低的 {len(lower)} 种组合（{lab_list(lower)}）都含音程、不含音域，而且随机水平一起降了"
        f"（例如只有音程时，满足率 {f1(iv1['rl200'][0])}% → {f1(iv1['rl390'][0])}%，随机水平 {f1(iv1['rl200'][1])}% → "
        f"{f1(iv1['rl390'][1])}%），高出随机的部分没变（区间包含 0）：第 390 步并没有更不守音程，只是它写的音乐更容易碰上被禁的音程。",
        f"只含多音、不含音程的组合，随机水平算高了：上限 1 只出在不含音程的组合里（占这些组合多音题的 {100 * min(sh):.0f}%–"
        f"{100 * max(sh):.0f}%，占全部多音题的 {100 * lim1_all:.0f}%），而随机对照是从全部多音题里抽上限，抽到的常常比题目要求的松。"
        f"所以只有多音一个约束时，四个模型的满足率都低于随机水平（例如 SFT 模型 {f1(rt('c:polyphony', 'sft')[0])}% 对 "
        f"{f1(rt('c:polyphony', 'sft')[1])}%）。含音程的组合从不要求上限 1，随机水平反而算低了一点。比较两个模型时，这个偏差大致抵消。",
    ])

    doc.h3("5.5　每件乐器的音域")
    rdiff = max(abs(typ(k, "range")[1] - rng(k)[2]) for k in KEYS)
    doc.para(f"{IT['range_items']:,} 道音域题，20 秒时；括号里是随机水平（同一件乐器的其他音域）。这一节的数来自 v3 的音域报告，"
             f"它按限几件乐器、按乐器拆开；随机对照是它自己另抽的，所以整体的随机水平和 5.3 节差一点（{f1(rdiff)} 点以内）。", keep=True)
    doc.table(["%", *cols], [
        ["受限乐器全都弹了（各至少 8 个音）", *row4(lambda k: f1(rng(k)[0]))],
        ["音域满足：全部音域题", *row4(lambda k: mc(rng(k)[1], rng(k)[2]))],
        ["只限 1 件乐器", *row4(lambda k: mc(rng(k, "1")[1], rng(k, "1")[2]))],
        ["限 2 件", *row4(lambda k: mc(rng(k, "2")[1], rng(k, "2")[2]))],
        ["限 3–4 件", *row4(lambda k: mc(rng(k, "3 or more")[1], rng(k, "3 or more")[2]))],
        *[[f"{zh}：它的音域满足", *row4(lambda k, en=en: mc(rng(k, (en, "all"))[1], rng(k, (en, "all"))[2]))]
          for en, zh in INSTS],
    ], [0.36, 0.16, 0.16, 0.16, 0.16], "lrrrr")
    doc.chart(draw_range, 1.9, D)
    doc.note("弹了至少 8 个音的受限声部（20 秒）按音域种类分开。实心点是满足率，空心点是随机水平（同一件乐器、同一种音域），"
             "数字是满足率（%）。")
    doc.table(["弹了的受限声部（20 秒）", *cols], [
        ["满足（随机水平）", *row4(lambda k: mc(rsp(k)[2], rsp(k)[3]))],
        ["音落在要求音域内的比例（随机水平）", *row4(lambda k: mc(rsp(k)[4], rsp(k)[5]))],
        ["相关：下限与最低音 / 上限与最高音", *row4(lambda k: f"{sg(rsp(k)[6])} / {sg(rsp(k)[7])}")],
        ["基准独有的说法：同上", *row4(lambda k: f"{sg(rsp(k, 'held out')[6])} / {sg(rsp(k, 'held out')[7])}")],
        ["上下限都给：相关（下限 / 上限）", *row4(lambda k: f"{sg(rsp(k, kind='window')[6])} / {sg(rsp(k, kind='window')[7])}")],
        ["只给下限：相关", *row4(lambda k: sg(rsp(k, kind="floor")[6]))],
        ["只给上限：相关", *row4(lambda k: sg(rsp(k, kind="ceiling")[7]))],
    ], [0.36, 0.16, 0.16, 0.16, 0.16], "lrrrr")
    w3, f3, c3 = rsp("rl390", kind="window"), rsp("rl390", kind="floor"), rsp("rl390", kind="ceiling")
    r_before = [rsp(k, g)[j] for k in ("orig", "sft") for g in ("all", "held out") for j in (6, 7)]
    doc.bullets([
        f"RL 之前没有一个模型跟音域：原模型和 SFT 模型的满足率都贴着随机水平，相关接近 0（{sg(min(r_before))} 到 "
        f"{sg(max(r_before))}）。",
        f"RL 后音域满足率 {f1(rng('rl200')[1])}% 和 {f1(rng('rl390')[1])}%，比随机水平高 {f1(dr(rng('rl200')[1], rng('rl200')[2]))} 和 "
        f"{f1(dr(rng('rl390')[1], rng('rl390')[2]))} 点；声部最低 / 最高音和要求的上下限相关 {sg(rsp('rl200')[6])} / {sg(rsp('rl200')[7])}"
        f"（第 200 步）、{sg(rsp('rl390')[6])} / {sg(rsp('rl390')[7])}（第 390 步），训练时没见过的说法上也一样"
        f"（{sg(rsp('rl390', 'held out')[6])} / {sg(rsp('rl390', 'held out')[7])}），所以模型确实读了音域句。",
        f"真正跟上的是上下限都给的音域：第 390 步满足 {f1(w3[2])}%，随机 {f1(w3[3])}%，相关 {sg(w3[6])} / {sg(w3[7])}。"
        f"只给下限或只给上限时，第 390 步满足 {f1(f3[2])}% 和 {f1(c3[2])}%，随机也有 {f1(f3[3])}% 和 {f1(c3[3])}%，"
        f"相关反而是负的（{sg(f3[6])} 和 {sg(c3[7])}）：声部很窄，不管要求的是哪个下限或上限，碰上的机会都在一半左右，"
        "而声部的位置并不随要求移动。",
        f"限的乐器越多越难：第 390 步只限 1 件时满足 {f1(rng('rl390', '1')[1])}%（随机 {f1(rng('rl390', '1')[2])}%），"
        f"2 件 {f1(rng('rl390', '2')[1])}%（{f1(rng('rl390', '2')[2])}%），3–4 件 {f1(rng('rl390', '3 or more')[1])}%"
        f"（{f1(rng('rl390', '3 or more')[2])}%）。受限乐器全都弹了的比例在第 390 步降到 {f1(rng('rl390')[0])}%"
        f"（第 200 步 {f1(rng('rl200')[0])}%）。",
    ])

    doc.h3("5.6　声部变窄、鼓变多")
    doc.chart(draw_narrow, 2.75, D)
    doc.note("左：上下限都给的音域里，弹了至少 8 个音的受限声部的音高跨度（最高音减最低音，20 秒）；方框是中间一半，横线和数字是中位数，"
             "上下的细线到第 5 和第 95 百分位。右：按每条输出前 30 秒用到的不同音高数分组的全部约束满足率（20 秒），不到 100 条的组不画。")
    st, real_pitches = RP["strat"], real["pitches"]
    bin_1720 = next(i for i, x in enumerate(PITCH_BINS) if x[2] == "17–20")
    doc.bullets([
        f"第 390 步的受限声部明显变窄：跨度中位数 {span['rl390']:.0f} 个半音（" +
        "、".join(f"{NAME[k]} {span[k]:.0f}" for k in KEYS[:3]) + f"），要求的宽度中位数是 {W:.0f}；用不到要求宽度一半的声部占 "
        f"{f1(narrow['rl390'])}%（第 200 步 {f1(narrow['rl200'])}%，SFT 模型 {f1(narrow['sft'])}%）。训练题上也是这个趋势（2.1 节）。",
        "整条输出也变窄：前 30 秒用到的不同音高中位数 " + " / ".join(f"{rep[k]['pitches']:.0f}" for k in KEYS) +
        " 个，音高跨度 " + " / ".join(f"{rep[k]['span']:.0f}" for k in KEYS) +
        f" 个半音（依次是原模型、SFT 模型、第 200 步、第 390 步；真实音乐 {real_pitches:.0f} 个、{real['span']:.0f} 个半音）。",
        f"但提分不是靠变窄：用到的音高数相同的输出里，RL 的满足率照样高得多（例如 17–20 个音高：SFT 模型 "
        f"{pc(st['sft']['pass'][bin_1720])}%，第 390 步 {pc(st['rl390']['pass'][bin_1720])}%）。按 SFT 模型的音高数分布重新加权，"
        f"第 390 步仍有 {pc(rw[('rl390', 'sft')])}%（实际 {f1(allp('rl390'))}%）；反过来把 SFT 模型按第 390 步的分布加权，"
        f"也只到 {pc(rw[('sft', 'rl390')])}%（实际 {f1(allp('sft'))}%）。{f1(sft_gain)} 点的提升里，音高变少最多解释约 "
        f"{f1(narrow_part)} 点。",
        "鼓变多：有鼓的输出 " + " / ".join(pc(out(k)["drum_samples"]) for k in KEYS) +
        "%（依次是原模型、SFT 模型、第 200 步、第 390 步），鼓占全部音符 " +
        " / ".join(pc(out(k)["drum_share"]) for k in KEYS) + f"%。描述里没提到鼓的题，第 390 步也有 "
        f"{f1(M['rl390']['drums_named'][1])}% 在打鼓（20 秒内至少 8 个鼓音；第 200 步 {f1(M['rl200']['drums_named'][1])}%，"
        f"原模型 {f1(M['orig']['drums_named'][1])}%）。鼓没有音高，不受调和音域检查，所以多打鼓不会让调或音域出错；"
        "这是不是 RL 学到的捷径，这里没有单独验证。",
    ])

    doc.h3("5.7　乐器跟随")
    n_inst = M["orig"]["inst"][0]
    doc.para(f"描述里列出了乐器的 {n_inst:,} 道题，20 秒时。", keep=True)
    doc.table(["", *cols], [
        ["列出的乐器全都在弹（随机水平）", *row4(lambda k: mc(ins(k)[0], ins(k)[1]))],
        ["列出的乐器里在弹的比例", *row4(lambda k: f1(ins(k)[2]))],
        ["没列出却在弹的乐器（平均件数）", *row4(lambda k: f"{ins(k)[3]:.2f}")],
        ["描述提到鼓时在打鼓 / 没提到时也在打鼓",
         *row4(lambda k: f"{f1(M[k]['drums_named'][0])} / {f1(M[k]['drums_named'][1])}")],
    ], [0.36, 0.16, 0.16, 0.16, 0.16], "lrrrr")
    doc.para(f"SFT 模型的乐器跟随比原模型差（{f1(ins('sft')[0])}% 对 {f1(ins('orig')[0])}%），RL 后只回升到 "
             f"{f1(ins('rl200')[0])}% 和 {f1(ins('rl390')[0])}%。第 390 步没列出却在弹的乐器变多（平均 {ins('rl390')[3]:.2f} 件，"
             f"第 200 步 {ins('rl200')[3]:.2f} 件），和鼓变多一致。")

    doc.h3("5.8　有没有靠循环过关")
    doc.para(f"模型总要写满 2,046 个 token，可能学会反复弹同一段来凑。检查方法：取每条输出前 30 秒有音高的音，平移 1–10 秒中的每个周期，"
             f"看有多少音在正好一个周期之前也出现过（误差 20 毫秒），取最高的那个周期，叫「重复度」；严格的循环是 1.0。"
             f"真实音乐本来就会重复，所以拿 {real['n']:,} 段 MidiCaps 里的真实 MIDI 片段作参照。", keep=True)
    doc.table(["", *cols, "真实音乐"], [
        ["重复度（中位数）", *row4(lambda k: f"{rep[k]['repeat_median']:.2f}"), f"{real['repeat_median']:.2f}"],
        [f"重复度 ≥ {RP['high']:g} 的输出（%）", *row4(lambda k: pc(rep[k]["high"])), pc(real["high"])],
        [f"重复度 ≥ {RP['strict']:g}，几乎是循环（%）", *row4(lambda k: pc(rep[k]["strict"])), pc(real["strict"])],
        ["前 30 秒用到的不同音高（中位数）", *row4(lambda k: f"{rep[k]['pitches']:.0f}"), f"{real['pitches']:.0f}"],
    ], [0.32, 0.136, 0.136, 0.136, 0.136, 0.136], "lrrrrr")
    doc.para(f"RL 没有学会靠循环过关：重复度 ≥ {RP['high']:g} 的输出，第 390 步 {pc(rep['rl390']['high'])}%，比 SFT 模型少 "
             f"{f1(dr(100 * rep['sft']['high'], 100 * rep['rl390']['high']))} 点（{ci(-d_high[2], -d_high[1])}），"
             f"也低于真实音乐的 {pc(real['high'])}%。")

    # ---- 6 conclusions, kept on one page
    doc.h2("6　结论")
    conclusions = [
        f"用 v3 的 RL 配方从我们的 SFT 模型出发，模型学会了调（约 {typ('rl390', 'key')[0]:.0f}%），也开始真正遵循每件乐器的音域：全部约束满足率"
        f"从 {f1(allp('sft'))}% 升到 {f1(allp('rl200'))}–{f1(allp('rl390'))}%，高出随机水平的部分从 {f1(gap['sft'])} 点变成 "
        f"{f1(gap['rl200'])}–{f1(gap['rl390'])} 点。",
        "音域只学会了一半：上下限都给时跟得上（相关约 +0.7），只给下限或只给上限时，满足率和随机水平差不多，相关为负。"
        "多音和音程不在奖励里，仍在随机水平，要求的上限也不影响输出；15 种组合里的提升都来自含调或音域的组合。",
        f"练得越久越窄：从第 200 步到第 390 步，音域满足率再升 {f1(dr(rng('rl390')[1], rng('rl200')[1]))} 点，全部约束满足率多 "
        f"{f1(dr(allp('rl390'), allp('rl200')))} 点，但上下限都给的受限声部跨度中位数从 {span['rl200']:.0f} 降到 "
        f"{span['rl390']:.0f} 个半音，用不到要求宽度一半的声部从 {f1(narrow['rl200'])}% 升到 {f1(narrow['rl390'])}%，鼓也变多。"
        f"配方里防止变窄的设置一直在起作用（训练最后 20 步，{f1(guard_low[last])}% 的受限声部因为太窄被额外扣分），但没能拦住。",
        "乐器跟随在 SFT 时下降，RL 后只回升一点，仍低于原模型。",
        "提分不是靠循环，也基本不是靠变窄：RL 模型的循环更少，在音高数相同的输出里满足率照样高得多。",
    ]
    lh = 9.5 * 1.55 / 72
    doc.ensure(sum(len(doc.wrap(c, 9.5, doc.width - 0.2)) * lh + 0.06 for c in conclusions))
    doc.bullets(conclusions)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="docs/rl_v3", help="output folder (default docs/rl_v3)")
    ap.add_argument("--png", help="also save every page as a PNG in this folder")
    ap.add_argument("--dump", action="store_true", help="print the numbers the text uses and stop")
    a = ap.parse_args(argv)
    D = collect()
    if a.dump:
        dump(D)
        return 0
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    png = Path(a.png) if a.png else None
    if png:
        png.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        figs = (("fig1_training.png", draw_training, (7.2, 4.6)), ("fig2_overview.png", draw_overview, (7.2, 3.5)),
                ("fig3_by_k.png", draw_by_k, (7.2, 2.7)), ("fig4_types.png", draw_types, (7.2, 4.4)),
                ("fig5_combos.png", draw_combos, (7.2, 3.7)), ("fig6_range.png", draw_range, (7.2, 2.1)),
                ("fig7_narrow.png", draw_narrow, (7.2, 3.0)))
        for name, draw, size in figs:
            fig = plt.figure(figsize=size)
            fig.patch.set_facecolor(PAGE)
            draw(fig, (0.2, 0.15, size[0] - 0.45, size[1] - 0.25), D)
            fig.savefig(out / name, dpi=200, facecolor=PAGE)
            plt.close(fig)
        pdf_path = out / "rl_v3_report.pdf"
        with PdfPages(pdf_path) as pdf:
            doc = Doc(pdf, TITLE, png)
            build(doc, D)
            doc.close()
            info = pdf.infodict()
            info["Title"] = TITLE
            info["Subject"] = "RL from the note-description SFT model with the benchmark-v3 recipe: training and results"
            pages = doc.n
    glyphs = sorted({str(w.message) for w in caught if "Glyph" in str(w.message)})
    for m in glyphs[:5]:
        print(f"[rl_v3_report] warning: {m}")
    show = lambda p: p.relative_to(ROOT) if p.is_relative_to(ROOT) else p  # noqa: E731
    print(f"[rl_v3_report] wrote {show(pdf_path)} ({pages} pages) and {len(figs)} PNGs in {show(out)}")
    return 1 if glyphs else 0


if __name__ == "__main__":
    sys.exit(main())
