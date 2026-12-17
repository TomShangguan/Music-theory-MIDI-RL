#!/usr/bin/env python
"""训练数据是怎么生成的：给项目外的人看的 A4 PDF（中文），按「用了什么数据 → 怎么处理的 → 得到的数据」组织。

数都从项目文件里读（不手抄），文中的说法用 check() 核对；排版、配色和读报告的工具用 scripts/26_sft_summary.py 的
（S.collect() 读数据统计、两项数据选择的成绩和按风格描述生成的检查），和之前几份 PDF 一样。
正文不用内部代号。对应关系：单轨片段 = L1，多轨片段 = MT，音名写法 = 小节版（format bars），MIDI 消息原文 = mido 写法，
原任务数据 = 回放 replay_r10，测试片段 = S5a 测试集，风格描述评测 = cap_eval200，不整齐 = win_quant < 0.9，
休止 token = REST，最终模型 = sft_v0（sft_v0_r10 ep3），只训单轨 / 只训多轨 = l1_full_shuf / mt_full ep3，轮 = epoch。

只读：
  data/index/v0_funnel.md、v0_filter_reasons.parquet、windows_{l1,mt}_files{,_test}.parquet、windows_{l1,mt}.parquet、
             windows_{l1,mt}_summary.md
  data/out/{l1,mt}_v0.jsonl、{l1,mt}_mido_v0.jsonl、{l1,mt}_test.jsonl、README.md（多轨小节线那条局限）
  data/sft/{l1,mt}_v0{,_rest}.jsonl、{l1,mt}_test_rest.jsonl、replay_r10.jsonl、cap_eval200.jsonl、summary_replay.md
  data/windows/{l1,mt}/<两个例子>.mid、data/raw/midillm_eval_lakh_ids.txt、data/raw/midicaps/train.json（例子描述的原文）
  runs/sft_v0_r10/run_args.json、runs/mt_{shared,mido_shared}_e7/run_args.json、runs/s1_checks/tokenizer_check.md
  logs/05_review_indep_check.log、06_accept_check.log、12_check_src{,_wide}.log、20_accept_check.log（核对的结论行）
  以及 26 的 collect() 读的 runs/ 报告
写：
  <out>/dataset_report.pdf
  <out>/fig1_pipeline.png、fig2_example.png（同样的两张图，200 dpi，可单独用）

  python scripts/37_dataset_report.py                 # 默认 --out docs/dataset
  python scripts/37_dataset_report.py --pages DIR     # 另把每页存成 PNG，看排版用
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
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
import mido  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load(name: str, stem: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


S = _load("sft_summary", "26_sft_summary")  # page layout, drawing helpers, fonts and colours, report readers
from relabel import mtfmt, sftfmt, textfmt  # noqa: E402

Doc, axes_in, text_in, legend_in, tidy, num = S.Doc, S.axes_in, S.text_in, S.legend_in, S.tidy, S.num
PAGE, INK, INK2, MUTED, GRID, BASE, SEMI, TINT = S.PAGE, S.INK, S.INK2, S.MUTED, S.GRID, S.BASE, S.SEMI, S.TINT
BLUE, ORANGE, AQUA = S.SFT, S.SEP, S.AQUA
TITLE = "文字 → MIDI 训练数据是怎么生成的"
EX_MT = "502a0ed86b63df56596f40627028e490_0"  # 2.5 / fig 2: 2 bars, piano + overdriven guitar + finger bass, on the grid
VALID = "合法（容 1 s 内倒退）"
FUNNEL_WHY = {  # 26's rule names -> why the rule is there
    "能正常读取": "文件损坏：读不出来，或两个 MIDI 库读出的音数不一致",
    "只用 MidiCaps 的训练划分": "测试划分里有 MIDI-LLM 论文的评测文件，用了会泄漏",
    "文件里出现过 4/4 拍": "文字写法只支持 4/4；文件里没写拍号的也去掉，不去猜",
    "没有按下后不松开的音": "这种音的长度没有定义，各个库处理得不一样，写不准",
    "时长在 10 秒到 15 分钟之间": "太短的多是空文件或残片，太长的多是异常文件",
    "至少有一条不是鼓的轨": "只有鼓的文件没有可写的音",
}
REASONS = {  # 04 / 12_make_windows reject reasons -> plain words (order = table order)
    "not_4/4_whole_window": "片段里有不是 4/4 拍的地方",
    "tempo_changes_in_window": "片段中间变速",
    "overlaps_previous_window": "和同一文件里已选的片段重叠",
    "note_count": "音数不在 4–48 个之间",
    "fewer_than_2_parts": "发声的声部不到 2 个",
    "fewer_than_4_notes": "不到 4 个音",
    "midi_tokens": "音太多：超过 166 个（MIDI 500 个 token）",
    "raw_note_count": "对齐前音就太多（超过 498 个）",
    "text_tokens": "文字超过长度上限",
    "longnote": "有 10 秒以上的长音，或整段超过 100 秒",
}

matplotlib.rcParams.update({"font.family": [S.FONT]})


def check(ok: bool, what: str):
    """The wording of the PDF states these; stop if the data no longer agree."""
    if not ok:
        raise SystemExit(f"[37] the text says {what!r}, but the data no longer agree; reword build()")


def pct(a: float, b: float) -> str:
    return f"{100 * a / b:.1f}%"


def short(s: str, n: int = 110) -> str:
    """``s`` cut at a word boundary near ``n`` characters, with an ellipsis."""
    return s if len(s) <= n else s[:s.rfind(" ", 0, n)].rstrip(",") + " …"


def log_match(path: str, pattern: str) -> tuple:
    m = re.search(pattern, (ROOT / path).read_text(encoding="utf-8"), re.M)
    if not m:
        raise SystemExit(f"[37] {path}: no line matching {pattern!r}")
    return tuple(int(x.replace(",", "")) for x in m.groups())


# --------------------------------------------------------------------------- reading the data


def sft_rows(path: str) -> dict:
    """Split counts, longest row, label lengths and per-id lengths of a data/sft file (rows hold token ids)."""
    n, lens, labels, rows = Counter(), {}, {"train": []}, []
    with (ROOT / path).open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids, k = r["input_ids"], r["n_prompt"]
            n[r["split"]] += 1
            lens[r["id"]] = len(ids)
            if r["split"] == "train":
                labels["train"].append(len(ids) - k)
            rows.append({"id": r["id"], "lakh_id": r["lakh_id"], "split": r["split"], "first": ids[0],
                         "last_prompt": ids[k - 1] if k else None, "last": ids[-1],
                         "t0": ids[k] if k < len(ids) else None, "len": len(ids), "n_prompt": k})
    return {"n": n, "max": max(lens.values()), "lens": lens, "label_mean": statistics.mean(labels["train"] or [0]),
            "rows": rows}


def midi_parts(path: Path) -> dict:
    """{program: [(pitch, start, dur)]} in ticks, read with mido; channel -> program from the program changes."""
    mf = mido.MidiFile(path)
    prog, open_, out = {}, {}, {}
    for tr in mf.tracks:
        t = 0
        for m in tr:
            t += m.time
            if m.type == "program_change":
                prog[m.channel] = m.program
            elif m.type == "note_on" and m.velocity > 0:
                open_.setdefault((m.channel, m.note), []).append(t)
            elif m.type in ("note_off", "note_on"):
                s = open_[(m.channel, m.note)].pop(0)
                out.setdefault(prog[m.channel], []).append((m.note, s, t - s))
    check(not any(open_.values()), "目标 MIDI 里每个音都有结束")
    return {p: sorted(v, key=lambda n: (n[1], n[0])) for p, v in sorted(out.items())}, mf.ticks_per_beat


def token_example(W: dict) -> dict:
    """The single-track example's training row: its MIDI tokens decoded, checked against anticipation and the text."""
    from anticipation import vocab
    from anticipation.convert import midi_to_events

    ex = S.EXAMPLE
    row = S.one(S.jsonl("data/sft/l1_v0_rest.jsonl"), f"training row {ex}", lambda r: r["id"] == ex)
    src = S.one(S.jsonl("data/out/l1_v0.jsonl"), f"segment {ex}", lambda r: r["id"] == ex)
    ids, k = row["input_ids"], row["n_prompt"]
    check(ids[-1] == sftfmt.EOS and ids[k - 1] == sftfmt.MIDI_BOS, "例子的答案以结束符收尾")
    target = [i - sftfmt.LLAMA_VOCAB_SIZE for i in ids[k:-1]]
    check(target == list(midi_to_events(str(ROOT / src["midi_path"]))), "例子的 token 就是 anticipation 编出来的")
    trip = []
    for t, d, n in zip(target[0::3], target[1::3], target[2::3]):
        check(n != vocab.REST, "例子里没有休止 token")
        prog, pitch = divmod(n - vocab.NOTE_OFFSET, 128)
        trip.append({"t": t - vocab.TIME_OFFSET, "d": d - vocab.DUR_OFFSET, "prog": prog, "pitch": pitch})
    notes = re.findall(r"([A-G]#?-?\d+@[\d.]+ \([\d.]+\))", src["text"])
    bpm = src["attrs"]["bpm"]
    check(len(notes) == len(trip) and all(textfmt.pitch_to_name(x["pitch"]) == n.split("@")[0]
                                          for x, n in zip(trip, notes)), "表里每一行的音名和文字对得上")
    for x, n in zip(trip, notes):  # onset in beats -> seconds, 10 ms ticks
        beat = float(n.split("@")[1].split()[0]) - 1
        check(abs(x["t"] - round(beat * 60 / bpm * 100)) <= 1, "开始时间是拍位换算成秒")
    return {"notes": notes, "trip": trip, "bpm": bpm, "prog": src["attrs"]["program"]}


def collect() -> dict:
    D = S.collect()  # 26: data statistics, the two data choices, caption checks, row counts
    W, X = D["data"], {}
    l1, mt = S.jsonl("data/out/l1_v0.jsonl"), S.jsonl("data/out/mt_v0.jsonl")
    l1m, mtm = S.jsonl("data/out/l1_mido_v0.jsonl"), S.jsonl("data/out/mt_mido_v0.jsonl")
    l1t, mtt = S.jsonl("data/out/l1_test.jsonl"), S.jsonl("data/out/mt_test.jsonl")

    # sampled files and files that gave no segment
    fl1, fmt = (pd.read_parquet(ROOT / f"data/index/windows_{t}_files.parquet") for t in ("l1", "mt"))
    check(len(fl1) == W["sampled"] and set(fl1.lakh_id) == set(fmt.lakh_id), "多轨片段用同一批抽出的文件")
    why = fmt.why_none.value_counts().to_dict()
    X["l1_none"] = int((fl1.n_windows == 0).sum())
    X["mt_one"] = int(why.get("fewer than 2 non-drum programs in the file", 0))
    X["mt_none"] = int(why.get("no candidate passed (see reject reasons)", 0))
    check(X["l1_none"] + W["l1"]["files"] == W["sampled"], "单轨：切出片段的文件 + 一段都没切出的 = 抽的文件")
    check(X["mt_one"] + X["mt_none"] + W["mt"]["files"] == W["sampled"], "多轨：同上")
    check(max(fl1.n_windows.max(), fmt.n_windows.max()) <= 3, "每个文件最多 3 段")
    mixed = S.one(S.table_rows("data/index/windows_l1_summary.md", "value"), "mixed files",
                  lambda r: r["value"] == "mixed/multi-tempo")
    X["mixed"] = num(mixed["share"])
    check(30 <= X["mixed"] <= 37, "约三分之一的文件中途换过拍号或速度")

    # rejected candidates
    for t in ("l1", "mt"):
        rej = {r["reason"]: int(num(r["count"])) for r in S.table_rows(f"data/index/windows_{t}_summary.md", "reason")}
        check(set(rej) <= set(REASONS), f"否掉片段的原因都有中文说法：{sorted(set(rej) - set(REASONS))}")
        X[f"rej_{t}"] = rej

    # the rules hold in the data
    a1, am = [r["attrs"] for r in l1 + l1t], [r["attrs"] for r in mt + mtt]
    check(min(a["n_notes"] for a in a1) >= 4 and max(a["n_notes"] for a in a1) <= 48, "单轨 4–48 个音")
    check(max(r["n_text_tokens"] for r in l1 + l1t) <= 400, "单轨文字最多 400 个 token")
    check(max(r["n_text_tokens"] for r in mt + mtt) <= 1500, "多轨文字最多 1,500 个 token")
    check(max(r["n_midi_tokens"] for r in mt + mtt) <= 500 and max(a["n_notes"] for a in am) <= 166,
          "多轨最多 166 个音（MIDI 500 个 token）")
    check(min(a["n_notes"] for a in am) >= 4, "多轨至少 4 个音")
    check({r["n_bars"] for r in l1 + mt + l1t + mtt} == {1, 2, 3, 4}, "片段长 1–4 小节")
    X["parts"] = (min(a["n_parts"] for a in am), max(a["n_parts"] for a in am))
    check(X["parts"][0] >= 2 and X["parts"][1] <= 15, "多轨 2–15 个声部")
    for t in ("l1", "mt"):
        idx = pd.read_parquet(ROOT / f"data/index/windows_{t}.parquet", columns=["max_note_s", "bpm", "n_bars"])
        check(idx.max_note_s.max() < 10 and (idx.n_bars * 4 * 60 / idx.bpm).max() < 100, "音短于 10 秒、整段短于 100 秒")
    X["midi_tok"] = {t: (statistics.median(r["n_midi_tokens"] for r in rows), max(r["n_midi_tokens"] for r in rows))
                     for t, rows in (("l1", l1), ("mt", mt))}
    X["rest_heavy"] = sum(r["attrs"]["n_rest_bars"] * 2 >= r["n_bars"] > 1 for r in l1) / len(l1)
    fam = Counter(r["attrs"]["instrument"] for r in l1)
    X["l1_fam"] = [(k, v / len(l1)) for k, v in fam.most_common(3)]
    inst = Counter(i for r in mt for i in set(r["attrs"]["instruments"]))
    X["mt_inst"] = [(k, v / len(mt)) for k, v in inst.most_common(3)]

    # the second way of writing (MIDI messages)
    tok1 = {r["id"]: r["n_text_tokens"] for r in l1}
    check({r["id"] for r in l1m} == set(tok1), "单轨两种写法是同一批片段")
    check(max(r["n_text_tokens"] for r in mtm) <= 1800, "多轨的 MIDI 消息原文最多 1,800 个 token")
    check({r["id"] for r in mtm} <= {r["id"] for r in mt}, "多轨 MIDI 消息原文是音名写法的一部分")
    X["mido_mt"] = len(mtm)

    # splits, test files, evaluation files
    side: dict = {}
    for r in l1 + mt + l1m + mtm:
        side.setdefault(r["lakh_id"], set()).add(r["split"])
    check(all(len(v) == 1 for v in side.values()), "同一个文件的片段在所有版本里都分在同一边")
    X["val_files"] = sum(v == {"val"} for v in side.values()) / len(side)
    check(0.015 <= X["val_files"] <= 0.025, "约 2% 的文件归验证集")
    test_files = set(pd.read_parquet(ROOT / "data/index/windows_l1_files_test.parquet").lakh_id)
    check(len(test_files) == W["test_files"] and test_files.isdisjoint(fl1.lakh_id), "测试文件都没被抽过")
    check({r["lakh_id"] for r in l1t + mtt} <= test_files, "测试片段来自那 100 个文件")
    fr = pd.read_parquet(ROOT / "data/index/v0_filter_reasons.parquet", columns=["lakh_id", "split"])
    eval_ids = {x.strip() for x in (ROOT / "data/raw/midillm_eval_lakh_ids.txt").open() if x.strip()}
    check(eval_ids <= set(fr.lakh_id[fr.split != "train"]), "评测文件都在 MidiCaps 的测试划分里")

    # training rows
    sft = {k: sft_rows(f"data/sft/{k}.jsonl") for k in ("l1_v0_rest", "mt_v0_rest", "replay_r10", "l1_test_rest",
                                                         "mt_test_rest", "cap_eval200")}
    plain = {k: sft_rows(f"data/sft/{k}.jsonl")["lens"] for k in ("l1_v0", "mt_v0")}
    X["sft"] = sft
    X["rest_rows"] = {t: sum(n > plain[f"{t}_v0"][i] for i, n in sft[f"{t}_v0_rest"]["lens"].items()) / len(plain[f"{t}_v0"])
                      for t in ("l1", "mt")}
    for k in ("l1_v0_rest", "mt_v0_rest", "l1_test_rest", "mt_test_rest"):
        rows = sft[k]["rows"]
        check(all(r["first"] == sftfmt.BOS and r["last_prompt"] == sftfmt.MIDI_BOS and r["last"] == sftfmt.EOS
                  for r in rows), "片段样本：开头标记 + 提示 + 开始写 MIDI 的标记，答案以结束符收尾")
        check(sft[k]["max"] <= 2048, "样本不超过 2,048 个 token")
    rp = sft["replay_r10"]["rows"]
    from anticipation import vocab
    check(all(r["last"] != sftfmt.EOS and r["len"] <= 2048 for r in rp), "原任务数据不加结束符，最多 2,048 个 token")
    check(all(r["t0"] - sftfmt.LLAMA_VOCAB_SIZE == vocab.TIME_OFFSET for r in rp), "原任务数据从 0 秒开始")
    rp_files = {r["lakh_id"] for r in rp}
    check(len(rp_files) == len(rp) and rp_files.isdisjoint(set(fl1.lakh_id) | test_files | eval_ids),
          "原任务数据的文件和片段、测试片段、评测文件都不重叠")
    check({r["lakh_id"] for r in sft["cap_eval200"]["rows"]} <= eval_ids, "风格描述评测取自评测文件")
    args = json.loads((ROOT / "runs/sft_v0_r10/run_args.json").read_text(encoding="utf-8"))
    check(args["data"] == ["data/sft/l1_v0_rest.jsonl", "data/sft/mt_v0_rest.jsonl", "data/sft/replay_r10.jsonl"],
          "最终模型用单轨片段、多轨片段和原任务数据训练")
    X["train_total"] = sum(sft[k]["n"]["train"] for k in ("l1_v0_rest", "mt_v0_rest", "replay_r10"))
    X["val_total"] = sum(sft[k]["n"]["val"] for k in ("l1_v0_rest", "mt_v0_rest", "replay_r10"))
    path = "data/sft/summary_replay.md"
    m = re.search(r"→ ([\d,]+) 个", (ROOT / path).read_text(encoding="utf-8"))
    if not m:
        raise SystemExit(f"[37] {path}: pool size not found")
    X["pool"] = int(m.group(1).replace(",", ""))
    check(X["pool"] == W["total"] - W["test_split"] - W["sampled"] - W["test_files"],
          "原任务数据的池子 = MidiCaps 训练划分去掉片段和测试片段用过的文件")
    r10 = S.one(S.table_rows(path, "行"), "r10 train", lambda r: r["行"] == "r10 train")
    X["rp_cut"] = r10["截断：2,048 / 100 s / 整首"].split(" / ")[0]
    X["rp_drums"] = r10["有鼓"]
    cost = S.one(S.table_rows(path, "回放占总行数"), "10% row", lambda r: r["回放占总行数"] == "10%")
    check(int(num(cost["回放行数"])) == sft["replay_r10"]["n"]["train"], "原任务数据占训练样本的 10%")
    X["rp_tok"], X["rp_lab"] = cost["回放占 token"], cost["回放占标签 token"]
    cap = S.one(S.jsonl("data/sft/replay_r10.jsonl"), "first replay row",
                lambda r: r["pick"]["rank"] == 200)  # the first training row (val = ranks 0-199)
    X["caption"], X["caption_meta"] = cap["text"], cap["meta"]
    with (ROOT / "data/raw/midicaps/train.json").open(encoding="utf-8") as f:  # MidiCaps' own entry for this file
        own = next(json.loads(line) for line in f if cap["lakh_id"] in line)
    meta = X["caption_meta"]
    check(own["caption"] == cap["text"] and all(own[k] == meta[k] for k in ("key", "tempo", "chord_summary")),
          "原任务样本的描述就是 MidiCaps 给这个文件配的原文")
    check(meta["key"] in cap["text"] and f"{meta['tempo']} BPM" in cap["text"]
          and all(ch in cap["text"] for ch in meta["chord_summary"]), "描述里的调、速度、和弦是 MidiCaps 给这个文件标的")

    # checks that were run
    X["ind_l1"] = log_match("logs/05_review_indep_check.log", r"^(\d+)/(\d+) samples pass all checks")
    X["ind_mt"] = log_match("logs/12_check_src.log", r"^(\d+)/(\d+) windows pass all independent checks")
    X["ind_wide"] = log_match("logs/12_check_src_wide.log", r"^# (\d+) windows \(seed \d+\): \{'pass': (\d+)")
    X["rebuild"] = log_match("logs/20_accept_check.log", r"^problems: (\d+)$")[0]
    X["rebuild_mido"] = log_match("logs/06_accept_check.log", r"independent rebuild mismatches: (\d+)")[0]
    X["tok_check"] = log_match("runs/s1_checks/tokenizer_check.md", r"\*\*([\d,]+) prompts, (\d+) mismatches")
    check(X["ind_l1"][0] == X["ind_l1"][1] and X["ind_mt"][0] == X["ind_mt"][1] and X["ind_wide"][0] == X["ind_wide"][1]
          and X["rebuild"] == 0 and X["rebuild_mido"] == 0 and X["tok_check"][1] == 0, "抽查和重建核对全部通过")
    summ = (ROOT / "data/out/l1_v0_summary.md").read_text(encoding="utf-8")
    readme = (ROOT / "data/out/README.md").read_text(encoding="utf-8")
    check("**assertion failures: 0**" in summ and readme.count("(all assertions, 0 failures)") >= 2, "断言失败 0 次")
    m = re.search(r"In (\d+) windows \(([\d.]+)%\) that event is not on the 1/16 grid", readme)
    if not m:
        raise SystemExit("[37] data/out/README.md: the bar-line limitation not found")
    X["offgrid"] = (int(m.group(1)), float(m.group(2)))

    # the two worked examples
    X["tok"] = token_example(W)
    row = S.one(mt, f"segment {EX_MT}", lambda r: r["id"] == EX_MT)
    parts, tpq = midi_parts(ROOT / row["midi_path"])
    from_text = {p: sorted(((n[0], n[1], n[2]) for n in ns), key=lambda n: (n[1], n[0]))
                 for p, ns in mtfmt.text_to_parts(row["text"], tpq).items()}
    check(parts == from_text, "卷帘图里的音就是文字写的音")
    X["roll"] = {"text": row["text"], "parts": parts, "tpq": tpq, "bars": row["n_bars"], "bpm": row["attrs"]["bpm"]}
    D["x"] = X
    return D


# --------------------------------------------------------------------------- the two charts
# Each draws into ``rect`` = (left, top, width, height) in inches of ``fig``, its title included, so the same
# function makes the PDF's figure and the stand-alone PNG.


def draw_pipeline(fig, rect, D):
    left, top, width, height = rect
    W, X = D["data"], D["x"]
    text_in(fig, left, top, "图 1　数据生成流程", 10.5, INK, SEMI)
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
                                    lw=lw, ls=ls, clip_on=False))
        ax.text(x0 + w / 2, y + 0.13, title, ha="center", va="top", fontsize=8.5, color=INK, fontweight=SEMI)
        for j, ln in enumerate(lines):
            ax.text(x0 + w / 2, y + 0.39 + j * 0.17, ln, ha="center", va="top", fontsize=7.5, color=INK2)

    def arrow(a, b, style="arc3"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=9, color=MUTED, lw=1,
                                     connectionstyle=style, shrinkA=0, shrinkB=0))

    sft = X["sft"]
    steps = [("MidiCaps", [f"{W['total']:,} 个 MIDI", "各配一段风格描述"]),
             ("筛选文件", [f"剩 {W['kept']:,} 个", "规则见 2.1"]),
             ("抽文件、切片段", [f"抽 {W['sampled']:,} 个文件", "每段 1–4 小节"]),
             ("对齐、写成文字", [f"单轨 {W['l1']['windows']:,} 段", f"多轨 {W['mt']['windows']:,} 段"]),
             ("训练数据", [f"训练 {X['train_total']:,} 条", f"验证 {X['val_total']} 条"])]
    for i, (title, lines) in enumerate(steps):
        last = i == len(steps) - 1
        box(x(i), y0, bw, bh, title, lines, BLUE if last else BASE, 1.3 if last else 0.8)
        if i:
            arrow((x(i) - gap + 0.03, y0 + bh / 2), (x(i) - 0.03, y0 + bh / 2))
    y1, h1 = y0 + bh + 0.32, 0.72
    lt, mtt = sft["l1_test_rest"]["n"]["test"], sft["mt_test_rest"]["n"]["test"]
    box(x(2), y1, 2 * bw + gap, h1, "测试片段（只在最后用一次）",
        [f"另抽 {W['test_files']} 个没用过的文件，同样切、同样写", f"单轨 {lt} 段、多轨 {mtt} 段"], ls=(0, (4, 2)))
    arrow((x(1) + bw / 2, y0 + bh + 0.03), (x(2) - 0.03, y1 + h1 / 2), "angle,angleA=90,angleB=0,rad=0")
    n_rp = sum(sft["replay_r10"]["n"].values())
    box(x(4), y1, bw, h1, "原任务数据", [f"另取 {n_rp:,} 个文件", "风格描述 → MIDI"])
    arrow((x(4) + bw / 2, y1 - 0.03), (x(4) + bw / 2, y0 + bh + 0.03))


def draw_example(fig, rect, D):
    x0, y0, w, h = rect
    E = D["x"]["roll"]
    tpq, bars = E["tpq"], E["bars"]
    colors = (BLUE, ORANGE, AQUA)
    check(len(E["parts"]) == len(colors), "例子有 3 个声部")
    text_in(fig, x0, y0, "图 2　多轨例子的卷帘图", 10.5, INK, SEMI)
    text_in(fig, x0, y0 + 0.26, "每个横条是一个音：左端是开始的位置，长度是时长；竖线是小节线。和上面的文字逐音对应。", 8, INK2)
    legend_in(fig, x0, y0 + 0.52, [Patch(color=c, label=mtfmt.gm_name(p)) for p, c in zip(E["parts"], colors)])
    ax = axes_in(fig, x0 + 0.45, y0 + 0.82, w - 0.5, h - 1.12)
    tidy(ax, None)
    pitches = [n[0] for ns in E["parts"].values() for n in ns]
    lo, hi = min(pitches) - 2, max(pitches) + 2
    for (p, ns), c in zip(E["parts"].items(), colors):
        for pitch, s, d in ns:
            ax.add_patch(Rectangle((s / tpq, pitch - 0.7), d / tpq, 1.4, fc=c, ec=PAGE, lw=0.6, zorder=3))
    for b in range(1, bars):
        ax.axvline(4 * b, color=MUTED, lw=0.9, zorder=1)
    for beat in range(4 * bars):
        ax.axvline(beat, color=GRID, lw=0.5, zorder=0)
    ax.set_xlim(0, 4 * bars)
    ax.set_ylim(lo, hi)
    cs = [p for p in range(lo, hi + 1) if p % 12 == 0]
    ax.set_yticks(cs, [textfmt.pitch_to_name(p) for p in cs])
    ax.set_xticks([b + 0.5 for b in range(4 * bars)],
                  [f"第 {b // 4 + 1} 小节 第 1 拍" if b % 4 == 0 else f"第 {b % 4 + 1} 拍" for b in range(4 * bars)],
                  fontsize=7)


H_PIPE, H_EX = 2.35, 2.4
CHARTS = (("fig1_pipeline.png", draw_pipeline, H_PIPE), ("fig2_example.png", draw_example, H_EX))


# --------------------------------------------------------------------------- the document


def build(doc: Doc, D: dict):
    W, X, n = D["data"], D["x"], D["n"]
    l1, mt, sft = W["l1"], W["mt"], X["sft"]
    lt, mtt = W["l1_test"], W["mt_test"]
    rp_n = sft["replay_r10"]["n"]
    n_rp = sum(rp_n.values())
    seg_rows = n["l1_train"] + n["mt_train"]
    check(seg_rows + rp_n["train"] == X["train_total"], "训练样本 = 片段样本 + 原任务样本")
    steps = {s["name"]: s for s in W["steps"]}
    c = {r["key"]: r for r in D["choices"]}
    cap = lambda model: S.deg(D, model, "不许", VALID)  # noqa: E731
    orig, only_l1, only_mt = cap("原版"), cap("l1_full_shuf ep3"), cap("mt_full ep3")
    check(orig > 90 and only_l1 < 20 and only_mt < 20, "只用片段微调后，按风格描述生成几乎都不合格")
    mido_ratio = W["mido_ratio"]

    doc.title(TITLE, "从现成的 MIDI 文件自动生成「逐音描述 → MIDI」的配对，用来微调 MIDI-LLM"
                     f"　·　{dt.date.today():%Y-%m-%d}")
    doc.h2("概述")
    doc.bullets([
        "MIDI-LLM 是一个根据文字生成 MIDI 的模型。它原本是用「风格、情绪、乐器、调性」这类笼统的描述训练的，不会照具体的音符写。"
        "要教会它，需要大量文字和 MIDI 逐音对得上的配对。人工写不现实，所以我们用程序从现成的 MIDI 文件生成："
        "切出 1–4 小节的短片段，把片段里的每个音写成文字。文字是从 MIDI 算出来的，两边逐音一致，"
        "所以模型照文字生成的结果也能逐音自动核对。",
        "和 MIDI-LLM 原来的训练数据比：输入的格式不变，但描述从笼统的风格描述换成了逐音描述，答案也从一长段音乐换成了"
        f"正好是描述里的那几个音（见 2.7）。训练集里另外放进 {pct(rp_n['train'], X['train_total'])} 原来那种"
        "「风格描述 → MIDI」的样本（每条是完整的一种，不和片段拼在一起），免得模型忘掉原来的本事（见 2.8）。",
        f"得到单轨片段 {l1['windows']:,} 段、多轨片段 {mt['windows']:,} 段（来自 MidiCaps 里随机抽的 {W['sampled']:,} 个文件），"
        f"另切了测试片段 {lt['windows'] + mtt['windows']} 段，并取了原任务数据（风格描述 → MIDI）{n_rp:,} 条。"
        f"最终模型的训练数据是三者合起来：训练 {X['train_total']:,} 条，验证 {X['val_total']} 条。",
        "流程：筛选文件 → 抽文件、切片段 → 把音对齐到十六分音符的格子上 → 写成文字 → 转成训练样本。"
        "每一步都由程序对全部数据自动核对；另用一套独立写的程序对照原曲抽查，全部通过。"])

    doc.h2("名词解释")
    doc.table(["名词", "意思"], [
        ["MIDI", "记录演奏信息的音乐文件：每个音用什么乐器、什么时候开始、多高、多响、持续多久。它不是录音，播放时由音源合成声音。"],
        ["轨、声部", "MIDI 文件里的一条轨通常是一件乐器。多轨片段里同一种乐器的几条轨合成一个声部。"],
        ["GM 乐器", f"General MIDI 标准给 128 种乐器定的编号和名字，如 0 号 {mtfmt.gm_name(0)}、33 号 {mtfmt.gm_name(33)}；"
                   "鼓另算。"],
        ["小节、拍、BPM", "4/4 拍的音乐每小节 4 拍；BPM 是每分钟多少拍，120 BPM 时一拍 0.5 秒。"],
        ["十六分音符格子", "把一拍等分成 4 份（每份 1/4 拍）的时间格子。对齐就是把每个音的开始时间和时长挪到最近的格子上。"],
        ["token", "语言模型读和写的最小单位。文字由分词器切成 token，C#4@1.25 这样一个音的写法会被切成好几个。"
                  "MIDI-LLM 把音乐也编成 token。"],
        ["anticipation 编码", "MIDI-LLM 用的开源 MIDI → token 方法。每个音 3 个 token：开始时间、时长（都以 10 毫秒为单位）、"
                             "乐器和音高。"],
        ["训练集、验证集、测试集", "训练集用来训练；验证集在训练过程中看效果、做选择；测试集留到最后只测一次。"],
    ], [0.2, 0.8], "ll")

    # ---- 1 data
    doc.h2("1　用了什么数据")
    doc.para(f"所有 MIDI 都来自 MidiCaps：{W['total']:,} 个 MIDI 文件，取自 Lakh MIDI 数据集，每个文件配一段自动生成的英文描述，"
             "写了风格、情绪、调、拍号、速度、乐器和和弦（下文叫「风格描述」）。MIDI-LLM 原来就是用它训练的。"
             "Lakh MIDI 的许可是 CC-BY 4.0，MidiCaps 的描述是 CC BY-SA 4.0。")
    doc.para(f"MidiCaps 自带的测试划分（{W['test_split']:,} 个文件，占 10%）一个都没用：MIDI-LLM 论文评测用的 {W['eval_ids']} 个文件"
             "都在里面，用了就会泄漏。片段的文字全部由程序从音符生成，不用 MidiCaps 的风格描述；只有原任务数据用它的描述。")
    doc.para("生成的数据要能直接拿来训练 MIDI-LLM，所以有几条硬限制，后面切片段、定长度都是照着它们来的：", keep=True)
    doc.bullets([
        "一条训练样本（提示加 MIDI）最多 2,048 个 token。",
        "每个音占 3 个 MIDI token，所以一段能放多少个音，受这个长度限制。",
        "一个音最长 10 秒，一段最长 100 秒（编码的上限）。",
        "乐器按 GM 编号区分，同一编号的两条轨在编码里分不开。"])

    # ---- 2 processing
    doc.h2("2　怎么处理的")
    doc.chart(draw_pipeline, H_PIPE, D)
    doc.y += 0.1

    doc.h3("2.1　筛选文件")
    doc.para(f"按下表的规则逐条筛，{W['total']:,} 个文件剩 {W['kept']:,} 个（{pct(W['kept'], W['total'])}）。", keep=True)
    doc.table(["规则", "为什么", "这一步去掉", "剩下"],
              [[s["name"], FUNNEL_WHY[s["name"]], f"{s['dropped']:,}", f"{s['left']:,}"] for s in W["steps"]],
              [0.27, 0.47, 0.13, 0.13], "llrr")
    doc.note("有两件事这一步不筛。一是整首是不是都在 4/4、中间变不变速：留到切片段时按片段检查，"
             f"因为切出片段的文件里约 {X['mixed']:.0f}% 中途换过拍号或速度，按片段查能留下其中合格的段落。"
             "二是原曲的音在不在格子上（下文叫「整不整齐」）：完全不筛，理由见 3.4。")

    doc.h3("2.2　抽文件")
    doc.bullets([
        f"从筛剩的 {W['kept']:,} 个文件里随机抽 {W['sampled']:,} 个（随机种子固定，可以重现）。这一版是试点，"
        "先用这些文件把整个流程跑通、验证效果；要扩大只需改抽的数量。",
        "每个文件最多切 3 段，段与段不重叠，免得少数长曲子占太多。",
        f"测试片段从剩下没被抽到的 {W['kept'] - W['sampled']:,} 个文件里另抽 {W['test_files']} 个，见 2.6。"])

    doc.h3("2.3　切片段")
    doc.para("在每个文件里随机挑起点和长度，检查下面的条件，不合格就换一处再试。", keep=True)
    doc.h4("两种片段共同的条件")
    doc.bullets([
        "长 1–4 小节，从小节线开始。小节线从文件里拍号出现的位置往后数。",
        "整段都在 4/4 拍里，中间不变速。速度取整数 BPM。",
        "每个音短于 10 秒，整段短于 100 秒。",
        "不放鼓。音名写法不适合鼓（鼓的「音高」其实是在选哪件鼓），鼓的时长也没有意义；"
        "而且鼓通常是最密的声部，会占掉大量长度。"])
    doc.h4("两种片段不同的条件")
    doc.table(["条件", "单轨片段", "多轨片段"], [
        ["放哪些音", "一条不是鼓的轨", "所有不是鼓的轨；同一种乐器（GM 编号相同）的几条轨合成一个声部"],
        ["声部数", "1", f"{X['parts'][0]}–{X['parts'][1]}（上限 15：每个声部要占一个 MIDI 通道）"],
        ["音数（对齐后）", "4–48 个", "至少 4 个，最多 166 个（即 MIDI 500 个 token）"],
        ["文字长度上限", "400 个 token", "1,500 个 token"],
        ["超过上限时", "换一处", "先少切一小节再试，还不行再换一处"],
    ], [0.2, 0.3, 0.5], "lll")
    doc.para("下表是候选片段被否掉的次数。同一个文件会试很多次，所以次数比文件数多。", keep=True)
    keys = [k for k in REASONS if k in X["rej_l1"] or k in X["rej_mt"]]
    show = lambda t, k: f"{X[f'rej_{t}'][k]:,}" if k in X[f"rej_{t}"] else "—"  # noqa: E731
    doc.table(["被否掉的原因", "单轨", "多轨"], [[REASONS[k], show("l1", k), show("mt", k)] for k in keys],
              [0.6, 0.2, 0.2], "lrr")
    doc.note(f"一段都没切出来的文件：单轨 {X['l1_none']} 个；多轨 {X['mt_one'] + X['mt_none']} 个，其中 {X['mt_one']} 个"
             f"整首只有一种乐器（算不上多轨），{X['mt_none']} 个找不到合格的段。")

    doc.h3("2.4　对齐到十六分音符格子")
    doc.para("片段里每个音的开始时间和时长都挪到最近的格子上，最短 1/4 拍；超出片段末尾的部分截掉。同一音高、同时开始的重复音只留最长的；"
             "同一音高前后重叠时，前一个截到后一个开始为止。然后用对齐后的音重新写出目标 MIDI 文件（整数速度，力度统一为 80），"
             "文字也从这些音写出来，所以文字和目标 MIDI 逐音一致。")
    doc.para("代价是和原曲不完全一样：三连音、摇摆节奏、装饰音会被挤到最近的格子上，力度、踏板、弯音都不保留。"
             f"原曲本来就不整齐的片段（落在格子附近、前后 1/32 拍以内的音不到 90%），单轨占 {l1['messy']:.1f}%，"
             f"多轨占 {mt['messy']:.1f}%。这些片段没有去掉，理由见 3.4。")

    doc.h3("2.5　写成文字")
    doc.para("每个音写成「音名八度@拍位 (时长)」：C4@1 (1) 是第 1 拍的中央 C、长 1 拍。音名只用升号；拍位从 1 开始，"
             "可以是 1.25、1.5 这样的十六分音符位置；时长以拍为单位，是 0.25 的倍数，可以跨过小节线。"
             "同一小节里的音按时间、再按音高排；没有新音开始的小节写 rest。开头一句交代拍号、速度、小节数和乐器，"
             "有 5 种说法，每段固定用其中一种（由片段编号算出来，重跑结果不变）。")
    doc.example("单轨片段（乐器写 16 个大类之一，如 piano、guitar、bass）", W["example"]["note"])
    doc.para("多轨片段按小节写：每个小节里依次写各声部的音，声部前写 GM 标准乐器名。多轨里常有两种不同的吉他，"
             "只写大类就分不清哪个声部是哪个；这一小节没有新音的声部不写。下面是一个 2 小节、3 个声部的例子。", keep=True)
    doc.example("多轨片段", X["roll"]["text"])
    doc.chart(draw_example, H_EX, D)
    doc.y += 0.1
    doc.h4("另一种写法：MIDI 消息原文")
    doc.para("为了比较，同一批片段还写成了另一种文字：把目标 MIDI 文件里的消息逐条照抄（用 Python 的 mido 库打印出来）。"
             "这种写法里的时间是相邻两条消息隔了多少 tick（MIDI 的时间单位，这里每拍 480 个），"
             "要一路累加才知道一个音从哪里开始。上面那个单轨例子写成这样：", keep=True)
    doc.example("单轨片段，MIDI 消息原文", W["example"]["mido"])
    doc.para(f"这种写法大约是音名写法的 {mido_ratio:.1f} 倍长（中位数）。单轨片段全部放得下；多轨片段只有 {X['mido_mt']:,} 段"
             f"（{pct(X['mido_mt'], mt['windows'])}）不超过 1,800 个 token，其余 {mt['windows'] - X['mido_mt']:,} 段放不下，"
             "没有这种写法。比较下来音名写法好得多（见 3.4），所以最终训练只用音名写法。")

    doc.h3("2.6　划分")
    doc.bullets([
        f"训练集和验证集按文件分：约 {100 * X['val_files']:.0f}% 的文件归验证集，同一个文件的所有片段都在同一边。"
        "单轨、多轨和两种写法用同一个规则，所以同一个文件在所有版本里都分在同一边。",
        f"测试片段：从没被抽到过的文件里另抽 {W['test_files']} 个，用同样的规则切、同样的写法写，得到单轨 {lt['windows']} 段"
        f"（{lt['files']} 个文件）、多轨 {mtt['windows']} 段（{mtt['files']} 个文件）。测试片段只在最后用了一次，"
        "没拿它做过任何选择。",
        f"风格描述评测：从 MIDI-LLM 论文评测用的 {W['eval_ids']} 个文件里随机抽 {W['captions']} 个，只取风格描述，"
        "用来检查模型原来按风格描述生成的本事还在不在。"])

    doc.h3("2.7　转成训练样本")
    rl1, rmt = X["rest_rows"]["l1"], X["rest_rows"]["mt"]
    T = X["tok"]
    k = len(T["trip"])
    doc.para("每条训练样本是「输入 → 答案」：模型看到输入，学着写出答案。下表把我们的片段样本和原来那种样本放在一起比。"
             "两边输入的开头是同一句固定的话，是 MIDI-LLM 本来就有的说明，原模型训练和生成时都带着它，我们照样保留；"
             "不同的是这句话后面接的描述，和要写出的答案。", keep=True)
    doc.table(["", f"我们的片段样本（新任务，占训练样本 {pct(seg_rows, X['train_total'])}）",
               f"原任务样本（风格描述 → MIDI，占 {pct(rp_n['train'], X['train_total'])}）"], [
        ["输入", sftfmt.SYSTEM + W["example"]["note"], sftfmt.SYSTEM + short(X["caption"])],
        ["描述写什么", "逐个音写：什么音、在第几拍开始、长几拍", "笼统的风格、情绪、乐器、调性，不写具体的音"],
        ["答案", f"正好是描述里那 {k} 个音的 MIDI token（每个音 3 个，共 {3 * k} 个），最后加结束符",
         f"这个文件从头开始的 MIDI token，写到整条 2,048 个 token 为止（平均约 {W['replay_s']:.0f} 秒），没有结束符"],
    ], [0.16, 0.42, 0.42], "lll")
    doc.bullets([
        "输入的开头另有一个表示「文字开始」的标记，描述后面有一个表示「开始写 MIDI」的标记，拼法和原模型生成时完全一样。",
        "答案用 anticipation 编码成 token。原模型没有「写完」的概念，总是写满 2,048 个 token；片段只有 1–4 小节，"
        "所以片段样本的答案最后加一个结束符，教它写完就停。",
        "两个音之间空出超过 1 秒时，每隔 1 秒插一个「休止」token，原模型自己生成时就会这样插。"
        f"单轨样本里有 {100 * rl1:.1f}% 插了休止，多轨样本 {100 * rmt:.1f}%。",
        f"训练时只在答案部分算 loss。最长的片段样本：单轨 {sft['l1_v0_rest']['max']:,} 个 token，"
        f"多轨 {sft['mt_v0_rest']['max']:,} 个，都在 2,048 以内。"])
    inst = mtfmt.gm_name(T["prog"])
    doc.para(f"上表里片段样本的答案，就是这 {k} 个音编成的 {3 * k} 个 token，每个音 3 个，一行一个音"
             f"（{T['bpm']} BPM 时一拍 {60 / T['bpm']:.4f} 秒；token 里的时间以 10 毫秒为单位，这里换算成秒）：", keep=True)
    doc.table(["文字里的音", "开始时间", "时长", "乐器和音高"],
              [[nt, f"{x['t'] / 100:.2f} 秒", f"{x['d'] / 100:.2f} 秒",
                f"{x['prog']} 号 {inst} · {textfmt.pitch_to_name(x['pitch'])}"] for nt, x in zip(T["notes"], T["trip"])],
              [0.22, 0.18, 0.18, 0.42], "lrrl")
    doc.note("文字里只写乐器大类（bass），目标 MIDI 和 token 里保留原曲的 GM 编号。")

    doc.h3("2.8　原任务数据")
    doc.para("只用片段微调时，模型按风格描述生成的本事几乎全丢了：生成结果格式合法的比例从原模型的 "
             f"{orig:.1f}% 掉到 {only_l1:.1f}%（只训单轨）和 {only_mt:.1f}%（只训多轨）。原因在数据：片段样本全部以结束符收尾、"
             f"一个鼓都没有，答案平均只有 {sft['l1_v0_rest']['label_mean']:.0f} 个（单轨）和 "
             f"{sft['mt_v0_rest']['label_mean']:.0f} 个（多轨）token，和原任务正好相反。"
             "所以训练集里另外放进一部分原来那种样本：MidiCaps 的风格描述 → 这个文件开头的 MIDI。"
             "两种样本各是完整的一条，放进同一个训练集一起训，不会把两段文字拼成一条。")
    doc.bullets([
        f"从 MidiCaps 训练划分里去掉片段和测试片段已经用过的 {W['sampled'] + W['test_files']:,} 个文件，剩 {X['pool']:,} 个。"
        f"随机打乱后，前 {rp_n['val']} 个做验证集，"
        f"接下来 {rp_n['train']:,} 个做训练集，占训练样本总数的 {pct(rp_n['train'], X['train_total'])}。"
        "和片段、测试片段、评测文件都不重叠。",
        "每条样本：MidiCaps 原来的风格描述 → 这个文件从头开始的 MIDI token，整条最多 2,048 个 token。"
        "时间平移到从 0 秒开始，和片段一样插休止 token。",
        f"不加结束符：原任务就是一直写到上限。{X['rp_cut']} 的样本写到 2,048 个 token 截断，平均覆盖原曲开头约 "
        f"{W['replay_s']:.0f} 秒。",
        f"保留鼓（{X['rp_drums']} 的样本有鼓），不按乐器、拍号筛。",
        f"它只占训练样本的 10%，但每条都很长，占训练 token 的 {X['rp_tok']}、答案 token 的 {X['rp_lab']}。"])
    doc.example("原任务样本的输入：MidiCaps 给这个文件配的风格描述，原文照用", X["caption"])
    cm = X["caption_meta"]
    doc.note("MidiCaps 的风格描述本来就会写调、拍号、速度和和弦：这些是它从文件里自动估出来、再写成句子的"
             f"（这个文件标的是 {cm['key']}、{cm['tempo']} BPM、和弦 {'、'.join(cm['chord_summary'])}）。"
             "它们只是对整首的概括，而且是估计值，不写具体的音；片段样本的描述则把每个音都写清楚。")

    doc.h3("2.9　核对")
    il1, imt, iw = X["ind_l1"], X["ind_mt"], X["ind_wide"]
    doc.bullets([
        "生成数据的每个程序都对全部数据做断言检查，失败 0 次：文字解析回来的音 = 目标 MIDI 读回来的音 = 从原曲重新算出的"
        "对齐结果；anticipation 编码每个音正好 3 个 token、乐器编号正确；长度不超上限；训练集、验证集、测试集按文件不重叠，"
        "也不含评测文件。",
        f"另写了一套独立的检查程序（不用生成数据的代码，换别的 MIDI 库读原曲）抽查：单轨 {il1[0]}/{il1[1]} 段、"
        f"多轨 {imt[0]}/{imt[1]} 段，加上另抽的多轨 {iw[1]}/{iw[0]} 段，小节线、速度和每个音都和原曲对上。",
        f"训练样本和 MIDI 消息原文也各用独立程序重建了一遍，不一致的地方都是 0 处。提示用 MIDI-LLM 自带的分词器、"
        f"照原版生成程序的拼法重切了 {X['tok_check'][0]:,} 条，和我们的完全一样。",
        "随机抽样都用固定种子，重跑一遍输出逐字节相同。"])

    # ---- 3 results
    doc.h2("3　得到的数据")
    doc.h3("3.1　一览")
    m_tr, m_va = W["mt_mido"]["train"], W["mt_mido"]["val"]
    doc.table(["数据", "训练", "验证", "测试", "用途"], [
        ["单轨片段", f"{n['l1_train']:,}", f"{n['l1_val']}", f"{n['l1_test']}", "训练最终模型"],
        ["多轨片段", f"{n['mt_train']:,}", f"{n['mt_val']}", f"{n['mt_test']}", "训练最终模型"],
        ["原任务数据（风格描述 → MIDI）", f"{rp_n['train']:,}", f"{rp_n['val']}", "—", "训练最终模型"],
        ["合计：最终模型的训练数据", f"{X['train_total']:,}", f"{X['val_total']}", f"{n['l1_test'] + n['mt_test']}", ""],
        ["单轨片段，MIDI 消息原文", f"{n['l1_train']:,}", f"{n['l1_val']}", "—", "只用来比较写法"],
        ["多轨片段，MIDI 消息原文", f"{m_tr:,}", f"{m_va}", "—", "只用来比较写法"],
        ["风格描述评测", "—", "—", f"{sft['cap_eval200']['n']['eval']}", "检查原来的本事还在不在"],
    ], [0.36, 0.13, 0.11, 0.11, 0.29], "lrrrl")
    check(sft["l1_test_rest"]["n"]["test"] == n["l1_test"] and sft["mt_test_rest"]["n"]["test"] == n["mt_test"],
          "测试片段数")
    doc.note("单位是条：一段片段，或一个文件的开头，算一条。")

    doc.h3("3.2　片段的样子")
    bars = lambda s: " / ".join(f"{x:.0f}%" for x in s["bars"])  # noqa: E731
    top = lambda xs: "、".join(f"{k} {100 * v:.0f}%" for k, v in xs)  # noqa: E731
    doc.table(["", "单轨片段", "多轨片段"], [
        ["来自多少个文件（训练和验证）", f"{l1['files']:,}", f"{mt['files']:,}"],
        ["1 / 2 / 3 / 4 小节的片段各占", bars(l1), bars(mt)],
        ["每段的音数：中位（最多）", f"{l1['notes'][0]:g}（{l1['notes'][2]}）", f"{mt['notes'][0]:g}（{mt['notes'][2]}）"],
        ["声部数：中位（范围）", "1", f"{mt['parts'][0]:g}（{mt['parts'][1]}–{mt['parts'][2]}）"],
        ["速度 BPM：中位（范围）", f"{l1['bpm'][0]:g}（{l1['bpm'][1]:g}–{l1['bpm'][2]:g}）",
         f"{mt['bpm'][0]:g}（{mt['bpm'][1]:g}–{mt['bpm'][2]:g}）"],
        ["文字长度（token）：中位（最多）", f"{l1['text'][0]:g}（{l1['text'][1]:,}）", f"{mt['text'][0]:g}（{mt['text'][1]:,}）"],
        ["MIDI 长度（token）：中位（最多）", f"{X['midi_tok']['l1'][0]:g}（{X['midi_tok']['l1'][1]}）",
         f"{X['midi_tok']['mt'][0]:g}（{X['midi_tok']['mt'][1]}）"],
        ["原曲不整齐的片段", f"{l1['messy']:.1f}%", f"{mt['messy']:.1f}%"],
        ["最常见的乐器（含这种乐器的片段占比）", top(X["l1_fam"]), top(X["mt_inst"])],
    ], [0.38, 0.27, 0.35], "lrr")
    doc.note("统计的是训练和验证的片段；token 按 MIDI-LLM 的分词器数。")

    doc.h3("3.3　每一步去掉了什么")
    big = ("文件里出现过 4/4 拍", "只用 MidiCaps 的训练划分", "没有按下后不松开的音")
    rest = sum(s["dropped"] for s in W["steps"] if s["name"] not in big)
    reason = (f"没有 4/4 拍 {steps[big[0]]['dropped']:,}；测试划分 {steps[big[1]]['dropped']:,}；"
              f"有不松开的音 {steps[big[2]]['dropped']:,}；其他 {rest:,}")
    doc.table(["步骤", "剩下", "去掉", "主要原因"], [
        ["MidiCaps", f"{W['total']:,} 个文件", "", ""],
        ["筛选文件", f"{W['kept']:,} 个文件", f"{W['total'] - W['kept']:,} 个文件", reason],
        ["抽文件", f"{W['sampled']:,} 个文件", f"{W['kept'] - W['sampled']:,} 个文件", "试点只用一部分（测试片段另从这里抽）"],
        ["切单轨片段", f"{l1['files']:,} 个文件，{l1['windows']:,} 段", f"{X['l1_none']} 个文件", "找不到合格的段"],
        ["切多轨片段", f"{mt['files']:,} 个文件，{mt['windows']:,} 段", f"{X['mt_one'] + X['mt_none']} 个文件",
         f"{X['mt_one']} 个只有一种乐器；{X['mt_none']} 个找不到合格的段"],
        ["多轨的 MIDI 消息原文", f"{X['mido_mt']:,} 段", f"{mt['windows'] - X['mido_mt']:,} 段", "超过 1,800 个 token"],
    ], [0.2, 0.25, 0.17, 0.38], "llrl")

    doc.h3("3.4　数据上的两个选择")
    neat, f_l1, f_mt = c["neat"], c["fmt_l1"], c["fmt_mt"]
    for r in (neat, f_l1, f_mt):
        check(r["d_f1"][1] > 0, f"{r['group']}：差距的 95% 区间不含 0")
    check(neat["neat_f1"][1] > 0, "只看整齐的验证片段，全部留下也更好")
    epochs = {int(json.loads((ROOT / f"runs/{r}/run_args.json").read_text(encoding="utf-8"))["epochs"])
              for r in ("mt_shared_e7", "mt_mido_shared_e7")}
    check(len(epochs) == 1, "多轨写法比较两边训的轮数相同")
    doc.para("下面两项都是用不同版本的数据各训一个模型、在验证片段上比出来的（贪心解码）。音符 F1：写出来的音和答案比"
             "（开始时间、音高、乐器都对才算对），综合「写的音对不对」和「该写的写没写」，0–100%；"
             "整段全对：每个音连时长都写对，也没有多写。", keep=True)
    doc.table(["选择", "采用", "另一种", "音符 F1", "整段全对"], [
        [r["group"], r["names"][0], r["names"][1], f"{S.f1(r['f1'][0])}% 对 {S.f1(r['f1'][1])}%",
         f"{S.f1(r['ex'][0])}% 对 {S.f1(r['ex'][1])}%"] for r in (neat, f_l1, f_mt)
    ], [0.27, 0.15, 0.16, 0.21, 0.21], "lllrr")
    doc.note(f"多轨写法那一行只用两种写法都有的片段（训练 {m_tr:,} 段、验证 {m_va} 段），两边各训 {epochs.pop()} 轮；"
             "另外两行用全部验证片段，各训 3 轮。三行的差距，95% 区间（把验证片段有放回地重抽 1,000 次估出来的范围）"
             "都不含 0，不是碰巧。")
    doc.bullets([
        "不整齐的片段留下反而更好：数据多了，模型学得更好，连只看整齐的验证片段也是全部留下的好"
        f"（音符 F1 高 {S.f1(neat['neat_f1'][0])} 个百分点）。所以对齐带来的偏差可以接受，不按整不整齐筛。",
        "音名写法好，主要好在时间上：MIDI 消息原文要把相邻消息的间隔一路累加才知道开始时间，一处写错，后面全错；"
        "音名写法每个小节重新起算。多轨片段音多，这个差别更大。"])

    doc.h3("3.5　已知局限")
    off_n, off_p = X["offgrid"]
    doc.bullets([
        "只有 4/4 拍；时间只精确到十六分音符，没有三连音和摇摆节奏；力度统一，没有踏板和表情。",
        "片段很短（1–4 小节），不含鼓。多轨片段偏向声部少、音稀的段落，太密的放不下。",
        f"单轨片段里有 {100 * X['rest_heavy']:.1f}% 一半以上的小节没有新音（写 rest），保留了。",
        "Lakh 里同一首歌常有好几个版本，没有去重。划分是按文件的，所以同一首歌的不同版本可能分别出现在训练集和验证集里。",
        f"小节线从拍号事件起算。约 {off_p:.1f}% 的多轨片段（{off_n} 段）所在文件的拍号事件不在格子上，"
        "整段的音被挪了最多 1/8 拍；单轨用同样的规则，也有同样的问题。",
        f"只用了筛剩文件的一小部分（{W['sampled']:,} / {W['kept']:,}）。"])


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
    ap.add_argument("--out", default="docs/dataset")
    ap.add_argument("--pages", help="also write every page as a PNG to this folder (for checking the layout)")
    a = ap.parse_args(argv)
    D = collect()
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
        pdf_path = out / "dataset_report.pdf"
        with PdfPages(pdf_path) as pdf:
            if a.pages:
                Path(a.pages).mkdir(parents=True, exist_ok=True)
            doc = Doc(_PagesToo(pdf, Path(a.pages)) if a.pages else pdf, TITLE)
            build(doc, D)
            doc.close()
            info = pdf.infodict()
            info["Title"] = TITLE
            info["Subject"] = "How the text-to-MIDI fine-tuning data was generated: source, processing, result"
            pages = doc.n
    glyphs = sorted({str(w.message) for w in caught if "Glyph" in str(w.message)})
    for m in glyphs[:5]:
        print(f"[37] warning: {m}")
    shown = pdf_path.relative_to(ROOT) if pdf_path.is_relative_to(ROOT) else pdf_path
    print(f"[37] {shown}: {pages} pages; charts {', '.join(n for n, _, _ in CHARTS)}")
    return 1 if glyphs else 0


if __name__ == "__main__":
    sys.exit(main())
