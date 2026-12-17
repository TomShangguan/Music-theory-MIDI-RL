"""Pack everything our models generated (as MIDI) and everything we measured into one folder and one zip.

    python scripts/44_export_package.py [--out export/csci2470_package_2026-12-07] [--workers 4]

Writes <out>/ and <out>.zip:
  README.md   what each part is (Chinese)
  midi/       every model output as .mid; one folder per experiment and model, each with index.csv (file, prompt, ...)
  results/    runs/ without the raw token files that midi/ replaces and without the example .mid files
  docs/       reports, figures, slides
Conversion: the tokens are read the way the benchmark's scorer reads them (bench/v0/reward.py parse_tokens: a
(time, duration, note) triple of the wrong token classes costs one token, which is skipped; REST events dropped),
then anticipation's events_to_compound + compound_to_midi write the file. For a sample with no stray token this is
byte for byte what events_to_midi writes (scripts/34's listening examples). anticipation gives each instrument its
own MIDI channel and fails past 16; such a sample is written again with the extra instruments sharing channels.
A sample with no note at all gets no .mid. index.csv says how many tokens were skipped and notes either case.
Real music (the benchmark's reference outputs, the gold answers of the SFT checks) and smoke-test outputs are left
out. Run it under nice; <out> must not exist yet.
"""
import argparse
import csv
import datetime as dt
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import mido

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
BENCH = ROOT / "bench"
LLAMA = 128256                      # MIDI-LLM's MIDI tokens start here; anticipation's vocabulary is 0-27512
MIDI_N = 27513
V3 = {"original_model": "original", "sft_model": "sft_v0_r10_step1383",
      "rl_step200": "rl_v3_sftv0_keyrange_step200", "rl_step390": "rl_v3_sftv0_keyrange_step390"}
V3_ALL_MET_20 = {"original_model": 8.4, "sft_model": 14.0, "rl_step200": 32.0, "rl_step390": 33.7}  # compare.md
SEED = {"base": "original_model", "sftv0": "sft_model", "step200": "rl_step200", "step390": "rl_step390"}
SKIP_RUNS = ("bench_v0", "bench_v0_passk", "bench_v2", "bench_v3", "degrade", "smoke", "smoke_s5d", "s5a_checks")
SFT_RUNS = {  # run folder -> what it is (README)
    "baseline": "原模型，没有微调",
    "l1_full": "单声部，全部 14,312 条训练数据",
    "l1_q90": "单声部，只用切得比较整齐的 9,098 条",
    "l1_full_shuf": "单声部，全部数据，打乱顺序训练",
    "l1_mido": "单声部，音用 mido 消息的写法",
    "mt_full": "多声部，全部 12,232 条训练数据",
    "mt_shared": "多声部，同一批 5,023 条，小节写法（和 mt_mido_shared 比写法）",
    "mt_mido_shared": "多声部，同一批 5,023 条，mido 写法",
    "mt_shared_e7": "同 mt_shared，训练 7 个 epoch",
    "mt_mido_shared_e7": "同 mt_mido_shared，训练 7 个 epoch",
    "sft_v0_r10": "我们的 SFT 模型：单声部 + 多声部 + 10% 原任务数据",
    "sft_v0_r20": "同上，原任务数据占 20%",
    "sft_all_s1383_r10": "全量数据（约 67 万条），训练步数和 SFT 模型相同（1,383 步）",
}


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", s)


NO_NOTES = "没有音（只有休止或格式不对的 token）"
SHARED = "乐器多于 MIDI 的 16 个通道，多出的乐器和别的乐器共用通道"


def clean(toks: list) -> tuple[list, int]:
    """Valid (time, duration, note) events in order, REST dropped, and the count of stray tokens skipped:
    bench/v0/reward.py parse_tokens's walk (one stray token costs that token, not every later note)."""
    ev, i, bad = [], 0, 0
    while i + 3 <= len(toks):
        t, d, n = toks[i:i + 3]
        if not (0 <= t < 10000 and 10000 <= d < 11000 and 11000 <= n <= 27512):
            bad, i = bad + 1, i + 1
            continue
        i += 3
        if n != 27512:
            ev += [t, d, n]
    return ev, bad


def compound_to_midi_shared(tokens):
    """anticipation.convert.compound_to_midi (Apache-2.0), except that past channel 15 an instrument shares a
    pitched channel instead of failing. Used only where the original raises."""
    free = [c for c in range(16) if c != 9]
    mid = mido.MidiFile()
    mid.ticks_per_beat = 100 // 2
    it = iter(tokens)
    time_index = defaultdict(list)
    for time_in_ticks, duration, note, instrument, velocity in zip(it, it, it, it, it):
        time_index[(time_in_ticks, 0)].append((note, instrument, velocity))
        time_index[(time_in_ticks + duration, 1)].append((note, instrument, velocity))
    track_idx, num_tracks = {}, 0
    for time_in_ticks, event_type in sorted(time_index.keys()):
        for note, instrument, velocity in time_index[(time_in_ticks, event_type)]:
            if event_type == 0:
                try:
                    track, previous_time, idx = track_idx[instrument]
                except KeyError:
                    idx, previous_time = num_tracks, 0
                    track = mido.MidiTrack()
                    mid.tracks.append(track)
                    if instrument == 128:
                        idx = 9
                        message = mido.Message("program_change", channel=idx, program=0)
                    else:
                        if idx > 15:
                            idx = free[(idx - 16) % len(free)]
                        message = mido.Message("program_change", channel=idx, program=instrument)
                    track.append(message)
                    num_tracks += 1
                    if num_tracks == 9:
                        num_tracks += 1
                track.append(mido.Message("note_on", note=note, channel=idx, velocity=velocity,
                                          time=time_in_ticks - previous_time))
                track_idx[instrument] = (track, time_in_ticks, idx)
            else:
                if instrument not in track_idx:
                    continue
                track, previous_time, idx = track_idx[instrument]
                track.append(mido.Message("note_off", note=note, channel=idx, time=time_in_ticks - previous_time))
                track_idx[instrument] = (track, time_in_ticks, idx)
    return mid


def to_midi(toks: list):
    """(MidiFile or None, stray tokens skipped, note for index.csv)."""
    from anticipation.convert import compound_to_midi, events_to_compound
    ev, bad = clean(toks)
    if not ev:
        return None, bad, NO_NOTES
    comp = events_to_compound(ev)
    try:
        return compound_to_midi(comp), bad, ""
    except ValueError as ex:                             # "channel must be in range 0..15"
        if "channel" not in str(ex):
            raise
        return compound_to_midi_shared(comp), bad, SHARED


def convert(job):
    """One output file -> .mid files in dst. Returns (dst, rows) in the file's order."""
    src, dst, field, multi = job
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    rows, names = [], set()
    with open(src, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            toks = d[field]
            if field == "gen_ids":                       # full vocabulary: keep the MIDI tokens before EOS
                cut = next((i for i, t in enumerate(toks) if not LLAMA <= t < LLAMA + MIDI_N), len(toks))
                toks = [t - LLAMA for t in toks[:cut]]
            name = safe(d["id"]) + (f"_s{d.get('sample', 0):02d}" if multi else "") + ".mid"
            if name in names:
                raise SystemExit(f"[44] two outputs named {name} in {src}")
            names.add(name)
            mid, bad, note = to_midi(toks)
            if mid is None:
                name = ""
            else:
                mid.save(str(dst / name))
            row = {"file": name, "id": d["id"], "sample": d.get("sample", 0), "skipped": bad, "note": note}
            for k in ("eos", "n_prefix", "reward", "prompt", "params"):
                if k in d:
                    row[k] = d[k]
            rows.append(row)
    return str(dst), rows


def jmap(path: Path, key: str = "id") -> dict:
    with open(path, encoding="utf-8") as fh:
        return {d[key]: d for d in map(json.loads, filter(str.strip, fh))}


def pj(x) -> str:
    return "" if x is None else json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def write_csv(path: Path, header: list, rows: list):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def jobs_list(midi: Path) -> list:
    J = []
    for m, tag in V3.items():
        J.append((RUNS / "bench_v3" / f"v3_main_{tag}" / "out_0of1.jsonl", midi / "benchmark_v3" / m, "tokens", False))
    for src, m in SEED.items():
        J.append((RUNS / "seedtest_rl" / "out" / src / "out_0of1.jsonl", midi / "seed_test" / m, "tokens", False))
    for src, m in (("base", "original_model"), ("sftv0r10-ep3", "sft_model")):
        J.append((RUNS / "bench_v0" / f"out_{src}.jsonl", midi / "benchmark_v0_3000" / m, "tokens", False))
        J.append((RUNS / "bench_v0_passk" / f"gen_{src}_benchv0pk20_sample.jsonl",
                  midi / "benchmark_v0_passk" / m, "gen_ids", True))
    J.append((RUNS / "bench_v2" / "out_sftv0r10-ep3.jsonl", midi / "benchmark_v2_15000" / "sft_model", "tokens", False))
    for f in sorted((RUNS / "rl_v3_sftv0" / "rollouts").glob("step_*.jsonl")):
        J.append((f, midi / "rl_training_samples" / f.stem, "tokens", True))
    for f in sorted((RUNS / "degrade").glob("*/gen_*_capeval200_sample.jsonl")):
        model = f.name[len("gen_"):-len("_capeval200_sample.jsonl")]
        J.append((f, midi / "caption_only_200" / f.parent.name / model, "gen_ids", False))
    for f in sorted(RUNS.glob("*/**/gen_*.jsonl")):
        run = f.relative_to(RUNS).parts[0]
        if run in SKIP_RUNS:
            continue
        if run not in SFT_RUNS:
            raise SystemExit(f"[44] generation file in an unknown run folder: {f}")
        J.append((f, midi / "sft_tasks" / run / f.stem, "gen_ids", True))
    for src, *_ in J:
        if not Path(src).exists():
            raise SystemExit(f"[44] missing {src}")
    return J


def indexes(midi: Path, done: dict) -> Counter:
    """index.csv for every folder; returns counts per top folder: .mid written, no notes, shared channels,
    samples with stray tokens skipped."""
    v3m, v0m = jmap(BENCH / "v3" / "main.jsonl"), jmap(BENCH / "v0" / "main.jsonl")
    tail_cols = ["跳过的token数", "备注"]
    tail = lambda r: [r["skipped"], r["note"]]  # noqa: E731
    bench_cols = ["文件", "题号", "样本", "约束组合", "约束条数", "题目", "约束参数"] + tail_cols

    def bench_row(r, meta):
        p = meta.get(r["id"], {})
        return [r["file"], r["id"], r["sample"], p.get("combo", ""), p.get("k", ""), p.get("prompt", ""),
                pj(p.get("params"))] + tail(r)

    for m, tag in V3.items():                       # v3: plus "all met at 20 s" from the per-sample scores
        rows = done[str(midi / "benchmark_v3" / m)]
        ps = jmap(RUNS / "bench_v3" / "persample" / f"v3_{tag}.jsonl")
        met = [bool(ps[r["id"]]["stops"]["20"][3]) for r in rows]
        share = 100 * sum(met) / len(met)
        if abs(share - V3_ALL_MET_20[m]) > 0.05:
            raise SystemExit(f"[44] {m}: all met at 20 s {share:.2f}%, report says {V3_ALL_MET_20[m]}%")
        write_csv(midi / "benchmark_v3" / m / "index.csv",
                  ["文件", "题号", "约束组合", "约束条数", "20秒全部满足", "题目", "约束参数"] + tail_cols,
                  [[r["file"], r["id"], v3m[r["id"]]["combo"], v3m[r["id"]]["k"], int(x), v3m[r["id"]]["prompt"],
                    pj(v3m[r["id"]]["params"])] + tail(r) for r, x in zip(rows, met)])
    seed = jmap(ROOT / "data" / "seedtest" / "gen_items.jsonl")
    for m in SEED.values():
        rows = done[str(midi / "seed_test" / m)]
        write_csv(midi / "seed_test" / m / "index.csv", ["文件", "题号", "给法", "题目", "开头给定的token数"] + tail_cols,
                  [[r["file"], r["id"], r["id"].rsplit("#", 1)[1], seed[r["id"]]["prompt"], r.get("n_prefix", 0)]
                   + tail(r) for r in rows])
    for s in ("benchmark_v0_3000", "benchmark_v0_passk", "benchmark_v2_15000"):
        for d in sorted((midi / s).iterdir()):
            write_csv(d / "index.csv", bench_cols, [bench_row(r, v0m) for r in done[str(d)]])
    rl = []
    for d in sorted((midi / "rl_training_samples").iterdir()):
        step = int(d.name.split("_")[1])
        rl += [[f"{d.name}/{r['file']}" if r["file"] else "", step, r["id"], r["sample"], round(r["reward"], 4),
                r["prompt"], pj(r["params"])] + tail(r) for r in done[str(d)]]
    write_csv(midi / "rl_training_samples" / "index.csv",
              ["文件", "第几步", "题号", "样本", "奖励", "题目", "约束参数"] + tail_cols, rl)
    cap = jmap(ROOT / "data" / "sft" / "cap_eval200.jsonl")
    for d in sorted((midi / "caption_only_200").glob("*/*")):
        write_csv(d / "index.csv", ["文件", "题号", "风格描述"] + tail_cols,
                  [[r["file"], r["id"], cap[r["id"]]["text"]] + tail(r) for r in done[str(d)]])
    out = ROOT / "data" / "out"
    plain, mido_meta = {}, {}
    for name in ("l1_v0", "mt_v0", "l1_test", "mt_test"):
        plain.update(jmap(out / f"{name}.jsonl"))
    for name in ("l1_mido_v0", "mt_mido_v0"):
        mido_meta.update(jmap(out / f"{name}.jsonl"))
    for d in sorted((midi / "sft_tasks").glob("*/*")):
        meta = mido_meta if "mido" in d.name else plain
        rows = [[r["file"], r["id"], r["sample"], {True: "是", False: "否"}.get(r.get("eos"), ""),
                 meta.get(r["id"], {}).get("split", ""), meta.get(r["id"], {}).get("text", "")] + tail(r)
                for r in done[str(d)]]
        if any(not x[5] for x in rows):
            raise SystemExit(f"[44] {d}: a prompt has no text in data/out")
        write_csv(d / "index.csv", ["文件", "题号", "样本", "自己结束", "划分", "音的文字描述"] + tail_cols, rows)
    stats = Counter()
    for key, rows in done.items():
        top = Path(key).relative_to(midi).parts[0]
        stats[top, "rows"] += len(rows)
        stats[top, "mid"] += sum(1 for r in rows if r["file"])
        stats[top, "empty"] += sum(1 for r in rows if r["note"] == NO_NOTES)
        stats[top, "shared"] += sum(1 for r in rows if r["note"] == SHARED)
        stats[top, "skipped"] += sum(1 for r in rows if r["skipped"])
    return stats


def copy_examples(midi: Path) -> int:
    n = 0
    for d in sorted(RUNS.glob("*/samples_mid")):
        dst = midi / "examples" / "sft_runs" / d.parent.name
        shutil.copytree(d, dst)
        n += len(list(dst.glob("*.mid")))
    dst = midi / "examples" / "seed_test"
    shutil.copytree(RUNS / "seedtest_rl" / "examples", dst)
    return n + len(list(dst.rglob("*.mid")))


def skip_result(rel: Path) -> bool:
    name, parts = rel.name, rel.parts
    return (name.startswith(("gen_", "out_")) and name.endswith(".jsonl")) or name.endswith(".mid") \
        or "rollouts" in parts or "samples_mid" in parts or "examples" in parts or "__pycache__" in parts \
        or name == ".DS_Store"


def copy_tree(src: Path, dst: Path, skip=lambda rel: rel.name == ".DS_Store") -> tuple[int, int]:
    n = size = 0
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        if f.is_file() and not skip(rel):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst / rel)
            n, size = n + 1, size + f.stat().st_size
    return n, size


def readme(out: Path, stats: Counter, n_examples: int, n_res: int, n_docs: int):
    c = lambda s: f"{stats[s, 'mid']:,}"  # noqa: E731
    n_mid = sum(v for (s, k), v in stats.items() if k == "mid") + n_examples
    tot = lambda k: sum(v for (s, kk), v in stats.items() if kk == k)  # noqa: E731
    n_rows, n_empty, n_shared, n_skip = tot("rows"), tot("empty"), tot("shared"), tot("skipped")
    empties = "、".join(f"`{s}` {stats[s, 'empty']} 条" for s in sorted({s for s, _ in stats}) if stats[s, "empty"])
    runs = "\n".join(f"| `{k}` | {v} |" for k, v in SFT_RUNS.items() if (out / "midi" / "sft_tasks" / k).exists())
    text = f"""# CSCI2470 项目数据包（{dt.date.today()}）

包里有三样东西：我们的模型生成的全部音乐（已转成 MIDI）、全部结果数据，以及报告、图和幻灯片。

| 文件夹 | 内容 |
|---|---|
| `midi/` | 模型生成的 MIDI，共 {n_mid:,} 个文件。每组带一个 `index.csv`，写明每个文件对应的题目 |
| `results/` | 结果数据，共 {n_res:,} 个文件：统计表、逐条打分、训练记录、OSCAR 作业记录（结构和项目里的 `runs/` 相同） |
| `docs/` | 报告（PDF）、图、幻灯片，共 {n_docs:,} 个文件 |

## midi/ 里每一组是什么

模型的名字：`original_model` 是原模型 MIDI-LLM（没有微调）；`sft_model` 是我们的 SFT 模型；`rl_step200`、`rl_step390` 是从 SFT 模型开始做 RL 的第 200、390 步。

| 文件夹 | 是什么 | 模型 | MIDI 数 |
|---|---|---|---:|
| `benchmark_v3/` | 约束基准 v3：15,000 道题（风格描述 + 1–4 条约束：调、音域、多音、音程），每题 1 条。RL 那页幻灯片和 RL 报告的结果就是这些输出打的分（只看前 20 秒）；`index.csv` 里有「20秒全部满足」 | 4 个 | {c('benchmark_v3')} |
| `seed_test/` | 开头小节测试：2,010 道题，每题 3 种给法。A 只给描述；B 给描述和开头一小节的文字；C 给描述和开头一小节的 MIDI（C 的文件开头就是给定的那一小节） | 4 个 | {c('seed_test')} |
| `benchmark_v0_3000/` | 约束基准 v0 里的 3,000 道题，每题 1 条。SFT 那页幻灯片的结果就是这些（只看前 15 秒） | 原模型、SFT 模型 | {c('benchmark_v0_3000')} |
| `benchmark_v0_passk/` | 其中 300 道题，每题 16 条（文件名 `_s00`–`_s15`） | 原模型、SFT 模型 | {c('benchmark_v0_passk')} |
| `benchmark_v2_15000/` | v0 的全部 15,000 道题，每题 1 条（v2 和 v0 是同一批题，v2 按时间截断再打分） | SFT 模型 | {c('benchmark_v2_15000')} |
| `rl_training_samples/` | RL 训练过程中的样本：每 5 步存一次（第 1、6、…、396 步），每步 16 道训练题、每题 8 条；`index.csv` 里有题目和奖励 | 训练中的 RL 模型 | {c('rl_training_samples')} |
| `caption_only_200/` | 只给风格描述、不给音的 200 道题，看微调后模型还会不会照描述写。`eos/` 允许模型自己结束，`noeos/` 不允许 | 原模型和几次 SFT 训练 | {c('caption_only_200')} |
| `sft_tasks/` | SFT 任务（给一段音的文字描述，写出这段 MIDI）在验证集、测试集上的输出，见下一节 | 原模型和各次 SFT 训练 | {c('sft_tasks')} |
| `examples/` | 报告里用的试听样例：SFT 各次训练挑的 10 道题（`*_gold.mid` 是原曲片段，其余是模型写的）；开头小节测试的 6 道题（`prompts.txt` 是题目） | | {n_examples:,} |

基准题的每条输出都是模型原样生成的 2,046 个 MIDI token（约 682 个音），没有截断；打分只看前 20 秒（v3）或前 15 秒（v0）。

### sft_tasks/ 的子文件夹

名字是 `<哪次训练>/gen_ep<第几个 epoch>_<数据>_<greedy 或 sample>`。greedy 每题 1 条（`_s00`），sample 每题随机采样 4 条（`_s00`–`_s03`）。数据：`l1…` 是单声部，`mt…` 是多声部；`v0rest` 是验证集，`testrest` 是测试集，带 `mido` 的是另一种写音的方式，`allrest` 是全量数据那次训练的验证集（题和 `v0rest` 相同）。原模型（`baseline`）的文件名里没有 epoch。

| 训练 | 是什么 |
|---|---|
{runs}

## index.csv

每个文件一行：文件名、题号、题目或描述，以及这组特有的列（约束、20 秒是否全部满足、奖励、模型是否自己结束等）。CSV 是 UTF-8 带 BOM，Excel 能直接打开。

## 怎么转成 MIDI 的

模型输出的是 MIDI token，每 3 个 token 是一个音（开始时间、时长、乐器和音高）。转换分两步：

1. 按基准打分程序的读法把 token 读成音：格式不对的 token 单个跳过，后面的音不受影响；休止符号去掉。{n_rows:,} 条输出里有 {n_skip:,} 条跳过了 token，个数在 `index.csv` 的「跳过的token数」列。
2. 用 anticipation 库写成 .mid。没有跳过 token 的输出，结果和报告里导出试听样例的方法（`events_to_midi`）逐字节相同。

另外两种情况写在 `index.csv` 的「备注」列：
- {n_shared:,} 条用到的乐器超过 MIDI 的 16 个通道，多出来的乐器和别的乐器共用通道（音色可能被换掉，音都在）。
- {n_empty:,} 条一个音都没有，没有 .mid 文件{('（' + empties + '）') if empties else ''}。

## results/ 里常用的文件

- `bench_v3/scores/compare.md`：v3 基准四个模型并排的表；`bench_v3/persample/`：每条输出在 10/20/30 秒的打分
- `rl_v3_sftv0/log.jsonl`：RL 每一步的训练记录；`rl_v3_sftv0/to400/`：训练过程的分段统计
- `seedtest_rl/summary.json`、`seedtest_rl/repeat.json`：开头小节测试的结果
- `bench_v0/`、`bench_v0_passk/`、`bench_v2/`：v0 / v2 基准的结果表
- 各次 SFT 训练文件夹里的 `metrics*.md`、`compare_*.md`：验证集、测试集上的分数
- `oscar_usage/usage.md`：OSCAR 用量

## 没放进来的

- 原始 MidiCaps 数据集（公开，7.4 GB），以及我们做的 SFT 训练数据（项目里的 `release/`、`data/sft/`）
- 原曲：基准里拿来对照的真实乐曲，和评分检查用的标准答案
- 冒烟测试（只训练几步）的输出
- 模型权重：SFT 模型、RL 每 10 步的 adapter（都在 OSCAR 上）
- 已作废的 v2 配方 RL 的输出（在 OSCAR 上）
- 模型输出的原始 token 文件（这里的 MIDI 就是从它们转换的，在项目的 `runs/` 里）
"""
    (out / "README.md").write_text(text, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=f"export/csci2470_package_{dt.date.today()}")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = (ROOT / a.out).resolve()
    if out.exists() or out.with_suffix(".zip").exists():
        raise SystemExit(f"[44] {out} (or its .zip) already exists; remove it first")
    midi = out / "midi"
    J = sorted(jobs_list(midi), key=lambda j: -Path(j[0]).stat().st_size)   # big files first
    print(f"[44] {len(J)} output files -> MIDI with {a.workers} workers", flush=True)
    done = {}
    with Pool(a.workers) as pool:
        for k, (dst, rows) in enumerate(pool.imap_unordered(convert, J), 1):
            done[dst] = rows
            if k % 25 == 0 or k == len(J):
                print(f"[44]   {k}/{len(J)} files", flush=True)
    stats = indexes(midi, done)
    n_ex = copy_examples(midi)
    n_res, s_res = copy_tree(RUNS, out / "results", skip_result)
    n_docs, s_docs = copy_tree(ROOT / "docs", out / "docs")
    readme(out, stats, n_ex, n_res, n_docs)
    for (s, k), v in sorted(stats.items()):
        print(f"[44] {s:22s} {k} {v:,}")
    print(f"[44] examples {n_ex}; results {n_res} files {s_res / 2**20:.0f} MB; docs {n_docs} files {s_docs / 2**20:.0f} MB")
    z = out.with_suffix(".zip")
    subprocess.run(["zip", "-r", "-q", "-X", z.name, out.name], cwd=out.parent, check=True)
    print(f"[44] {z.relative_to(ROOT)} {z.stat().st_size / 2**20:.0f} MB", flush=True)


if __name__ == "__main__":
    sys.exit(main())
