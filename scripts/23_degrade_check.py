#!/usr/bin/env python
"""S5b degradation check (PLAN.md task card S5b; S5d reuses it): how much worse do the SFT checkpoints write music
from a MidiCaps description than the original MIDI-LLM?

Subcommands (Mac, midi-data env; no model):
  captions  --n captions (default 200) drawn with --seed from MIDI-LLM's 896 evaluation ids
            (data/raw/midillm_eval_lakh_ids.txt; all MidiCaps test_set); caption + metadata from MidiCaps train.json;
            the original prompt [BOS] + tok(SYSTEM + caption + " ") + [183282] with Meta's Llama 3.2 tokenizer (S1:
            identical to MIDI-LLM's; train/generate.py checks it again on OSCAR)
            -> data/sft/cap_eval<n>.jsonl (prompt-only rows, level CAP, split eval; relabel/capeval.caption_row).
            A larger --n with the same seed keeps the smaller sample ("不够再加").
  report    every generation file under <dir>/noeos/ and <dir>/eos/ (train/jobs/degrade.sbatch: one sample per
            caption with the original sampling settings; EOS not allowed / allowed) described with
            relabel/capeval.describe; means per model, each model minus the original (<dir>/noeos, name "base")
            paired over captions with a bootstrap CI; where the EOS runs stop; the caption's own MIDI file in the
            same token budget as a reference row (data/raw/midicaps, --no-reference to skip); the replay ratios
            the recommendation is about (rows and tokens per epoch, from the L1 / MT token files)
            -> <dir>/degrade_check.md (+ --notes file appended as the recommendation) and <dir>/degrade_rows.tsv
            (one line per generation; elsewhere with --out / --tsv). Checks: every file covers exactly the caption ids; settings agree with the
            directory (EOS allowed or not); no-EOS generations end exactly at their batch cap.

Usage:
  python scripts/23_degrade_check.py captions                      # -> data/sft/cap_eval200.jsonl
  python scripts/23_degrade_check.py report --dir runs/degrade --notes runs/degrade/recommendation.md
  S5d (the two runs' ep3 next to S5b's models, S5b's files left as they are; no section 5 without --train-data):
  python scripts/23_degrade_check.py report --dir runs/degrade --models l1fullshuf-ep3 mtfull-ep3 sftv0r10-ep3 \\
      sftv0r20-ep3 --train-data --out runs/degrade/degrade_check_s5d.md --tsv runs/degrade/degrade_rows_s5d.tsv \\
      --title "S5d 退化检查：两个合训 run（回放 10% / 20%）的 ep3" --notes runs/degrade/notes_s5d.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relabel import capeval, sftdata  # noqa: E402
from relabel.capeval import FIELDS, nanmean, paired_diff  # noqa: E402
from relabel.sftfmt import MAX_LEN  # noqa: E402

EVAL_IDS = ROOT / "data" / "raw" / "midillm_eval_lakh_ids.txt"
MIDICAPS = ROOT / "data" / "raw" / "midicaps" / "train.json"
MIDI_ROOT = ROOT / "data" / "raw" / "midicaps"
TRAIN_DATA = (ROOT / "data" / "sft" / "l1_v0_rest.jsonl", ROOT / "data" / "sft" / "mt_v0_rest.jsonl")
SUBDIRS = {"noeos": False, "eos": True}  # sub-directory -> EOS allowed
BASE = "base"
RATIOS = (0, 5, 10, 15, 20, 25, 30)
_LOC = re.compile(r'"location":\s*"([^"]+)"')


# --------------------------------------------------------------------------- captions


def cmd_captions(a: argparse.Namespace) -> int:
    from relabel.sftfmt import load_tokenizer

    eval_ids = [s.strip() for s in Path(a.ids).read_text().splitlines() if s.strip()]
    pick = capeval.pick_ids(eval_ids, a.n, a.seed)
    want = set(pick)
    recs: dict[str, dict] = {}
    with Path(a.midicaps).open(encoding="utf-8") as fh:
        for line in fh:
            m = _LOC.search(line[:300])
            if not m or Path(m.group(1)).stem not in want:
                continue
            r = json.loads(line)
            lakh = Path(r["location"]).stem
            if lakh in recs:
                sys.exit(f"[cap] {lakh} appears twice in {a.midicaps}")
            recs[lakh] = r
    missing = want - recs.keys()
    if missing:
        sys.exit(f"[cap] {len(missing)} picked ids not in {a.midicaps}: {sorted(missing)[:3]}")
    not_test = [i for i in pick if not recs[i].get("test_set")]
    if not_test:
        sys.exit(f"[cap] {len(not_test)} picked ids are not MidiCaps test_set: {not_test[:3]}")
    tok = load_tokenizer(a.tokenizer)
    how = {"n": a.n, "seed": a.seed, "of": len(set(eval_ids)), "ids": Path(a.ids).name}
    rows = [capeval.caption_row(recs[i], tok, how) for i in pick]
    for r in rows:
        sftdata.check_row(r)
    out = Path(a.out or ROOT / "data" / "sft" / f"cap_eval{a.n}.jsonl")
    sftdata.write_jsonl(out, rows)
    plen = sorted(r["n_prompt"] for r in rows)
    caps = sorted(sftdata.max_new_tokens_for(capeval.CAP_LEVEL, n) for n in plen)
    lists = [r["meta"]["instrument_numbers_sorted"] or [] for r in rows]
    print(f"[cap] {len(rows)} of {len(set(eval_ids))} eval ids (seed {a.seed}), all MidiCaps test_set -> {out}")
    print(f"[cap] prompt ids {plen[0]} / {statistics.median(plen):g} / {plen[-1]} (min / median / max); own new-token "
          f"cap {caps[0]:,}-{caps[-1]:,} (a batch uses its longest prompt)")
    print(f"[cap] instrument_numbers_sorted: empty {sum(not x for x in lists)}, distinct programs median "
          f"{statistics.median(len(set(x)) for x in lists):g}, drums (128) {sum(128 in x for x in lists)}; caption "
          f"names drums {sum('Drums' in (r['meta']['instrument_summary'] or []) for r in rows)}")
    print(f"[cap] md5 {hashlib.md5(out.read_bytes()).hexdigest()}")
    return 0


# --------------------------------------------------------------------------- report: data


@dataclass
class Model:
    key: str  # unique: <sub>/<name>, or "ref"
    label: str  # shown in tables
    sub: str  # noeos / eos / ref
    name: str
    path: Path | None = None
    meta: dict = field(default_factory=dict)
    rows: list[dict] = field(default_factory=list)  # capeval.describe + id + sample
    notes: list[str] = field(default_factory=list)  # check results (shown in the report)
    problems: list[str] = field(default_factory=list)  # failed checks (also printed)


def _label(name: str, meta: dict) -> str:
    if name == BASE and not meta.get("adapter"):
        return "原版"
    adapter = meta.get("adapter")
    ck = name.rsplit("-", 1)[-1] if "-" in name else name
    return f"{Path(adapter).parent.name} {ck}" if adapter else name


def discover(d: Path, tag: str, only: set[str] | None) -> list[Model]:
    """Generation files ``<d>/<sub>/gen_<name>_<tag>_<mode>.jsonl`` (+ ``gen_meta/<stem>.json``)."""
    found = []
    for sub, eos in SUBDIRS.items():
        for p in sorted((d / sub).glob(f"gen_*_{tag}_*.jsonl")):
            m = re.fullmatch(rf"gen_(.+)_{re.escape(tag)}_([a-z]+)\.jsonl", p.name)
            if not m or (only and m.group(1) not in only):
                continue
            mp = p.parent / "gen_meta" / f"{p.stem}.json"
            meta = json.loads(mp.read_text()) if mp.exists() else {}
            if meta and meta.get("allow_eos") is not eos:
                sys.exit(f"[degrade] {p}: allow_eos={meta.get('allow_eos')} but the file is in {sub}/")
            found.append(Model(f"{sub}/{m.group(1)}", _label(m.group(1), meta), sub, m.group(1), p, meta))
    found.sort(key=lambda x: (x.sub != "noeos", x.name != BASE, x.name))
    return found


def load_gen(m: Model, caps: dict[str, dict]) -> None:
    with m.path.open(encoding="utf-8") as fh:
        recs = [json.loads(line) for line in fh if line.strip()]
    ids = {r["id"] for r in recs}
    if ids != caps.keys():
        sys.exit(f"[degrade] {m.path}: covers {len(ids)} ids, the caption file {len(caps)} "
                 f"({len(ids - caps.keys())} unknown, {len(caps.keys() - ids)} missing)")
    m.rows = [{"id": r["id"], "sample": r.get("sample", 0), **capeval.describe(r["gen_ids"], caps[r["id"]]["meta"])}
              for r in recs]
    # caps: no-EOS generations run to their batch's cap (sftdata.batch_plan, as generate.py / hf_common.generate)
    samples = int(m.meta.get("samples") or 1)
    per = max(1, int(m.meta.get("batch_seqs") or 64) // samples)
    order = sorted(caps)
    plan = sftdata.batch_plan([caps[i]["n_prompt"] for i in order], per,
                              lambda n: sftdata.max_new_tokens_for(capeval.CAP_LEVEL, n))
    cap_of = {order[i]: c for idx, c in plan for i in idx}
    at_cap = sum(r["n_tokens"] == cap_of[r["id"]] for r in m.rows)
    early = sum(r["n_tokens"] < cap_of[r["id"]] and not r["eos"] for r in m.rows)
    over = sum(r["n_tokens"] > cap_of[r["id"]] for r in m.rows)
    if m.meta.get("batch_caps") and [c for _, c in m.meta["batch_caps"]] != [c for _, c in plan]:
        m.problems.append(f"batch caps in gen_meta {m.meta['batch_caps']} ≠ recomputed "
                          f"{[[len(i), c] for i, c in plan]}")
    if over or early:
        m.problems.append(f"{over} generations longer than their batch cap, {early} shorter without EOS")
    n_eos = sum(1 for r in m.rows if r["eos"])
    m.notes.append(f"{len(m.rows)} generations ({len(caps)} captions); {at_cap} end exactly at their batch cap "
                   f"({min(cap_of.values()):,}–{max(cap_of.values()):,} new tokens), {n_eos} with EOS"
                   + (f"; **{'; '.join(m.problems)}**" if m.problems else ""))


def reference(caps: dict[str, dict], midi_root: Path) -> Model | None:
    m = Model("ref", "原曲开头（参照）", "ref", "reference")
    missing, lens, short = 0, [], 0
    for i in sorted(caps):
        r = caps[i]
        p = midi_root / r["location"]
        if not p.exists():
            missing += 1
            continue
        cap = sftdata.max_new_tokens_for(capeval.CAP_LEVEL, r["n_prompt"])
        ids = capeval.reference_ids(p, cap)
        m.rows.append({"id": i, "sample": 0, **capeval.describe(ids, r["meta"])})
        lens.append(r["n_prompt"] + len(ids))
        short += len(ids) < cap - cap % 3
    if not m.rows:
        return None
    m.notes.append(f"{len(m.rows)} MIDI files ({missing} missing); {short} shorter than the cap (the file ends, or "
                   f"100 s -- the end of anticipation's time tokens -- comes first); prompt + reference ids per row: "
                   f"mean {np.mean(lens):,.0f}, median {statistics.median(lens):,.0f}")
    return m


def _rel(p) -> str:
    """Path relative to the repo root when inside it (report text)."""
    p = Path(p).resolve()
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def per_caption(m: Model, ids: list[str], f: str) -> np.ndarray:
    """One value per caption (mean over its samples, NaN-aware), in the order of ``ids``."""
    acc: dict[str, list[float]] = {}
    for r in m.rows:
        acc.setdefault(r["id"], []).append(r[f])
    return np.array([nanmean(acc.get(i, [])) for i in ids])


def train_sizes(paths) -> list[tuple[str, int, int, int]]:
    """(file name, train rows, tokens, label tokens = tokens after the prompt) of each existing file."""
    out = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        rows = sftdata.load_rows(p, split="train")
        out.append((p.name, len(rows), sum(len(r["input_ids"]) for r in rows),
                    sum(len(r["input_ids"]) - r["n_prompt"] for r in rows)))
    return out


# --------------------------------------------------------------------------- report: formatting

PCT = {"valid", "valid_1s", "eos", "rest_share", "inst_p", "inst_r", "inst_f1", "fam_p", "fam_r", "fam_f1", "has_drums",
       "drums_agree", "ref_drums", "open_inst_p", "open_fam_p", "open_drums"}
NAMES = {
    "valid": "合法", "valid_1s": "合法（容 1 s 内倒退）", "clean_tokens": "出问题前的 token", "n_notes": "音数", "duration_s": "时长 s", "span_s": "覆盖时间 s（含 REST）",
    "notes_per_s": "每秒音数（差的中位）", "n_instruments": "乐器数", "inst_f1": "乐器 F1（program）",
    "fam_f1": "乐器 F1（大类）", "inst_p": "乐器 P（program）", "inst_r": "乐器 R（program）",
    "fam_p": "乐器 P（大类）", "fam_r": "乐器 R（大类）", "has_drums": "有鼓", "drums_agree": "鼓与元数据一致",
    "pitch_range": "音高范围（半音）", "rest_share": "REST 占比", "open_inst_p": "开头 8 个音：乐器 P（program）",
    "open_fam_p": "开头 8 个音：乐器 P（大类）", "open_drums": "开头 8 个音：有鼓", "open_n_instruments": "开头 8 个音：乐器数", "eos": "结束符", "n_tokens": "生成 token",
}
MEDIAN = {"notes_per_s"}  # rare huge values (hundreds of notes inside 0.1 s): medians, not means
DIFF_FIELDS = ("valid", "valid_1s", "clean_tokens", "n_notes", "duration_s", "span_s", "notes_per_s", "n_instruments", "inst_f1", "inst_p",
               "inst_r", "fam_f1", "fam_p", "fam_r", "has_drums", "drums_agree", "pitch_range", "rest_share",
               "open_inst_p", "open_drums", "open_n_instruments")


def num(x: float, d: int = 1, pct: bool = False, sign: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    x = 100 * x if pct else x
    return f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"


def mean_of(m: Model, f: str) -> float:
    return nanmean(r[f] for r in m.rows)


def median_of(m: Model, f: str) -> float:
    xs = [r[f] for r in m.rows if not math.isnan(r[f])]
    return float(statistics.median(xs)) if xs else float("nan")


def rate(m: Model, pred) -> float:
    return sum(1 for r in m.rows if pred(r)) / len(m.rows) if m.rows else float("nan")


def quart(xs) -> str:
    xs = sorted(x for x in xs if not math.isnan(x))
    if not xs:
        return "–"
    q = np.percentile(xs, [25, 50, 75])
    return f"{q[1]:,.1f} [{q[0]:,.1f}–{q[2]:,.1f}]"


def settings_rows(models: list[Model]) -> list[str]:
    out = ["| 文件 | 模型 | 结束符 | 采样 | 每条 | 新 token 上限 | GPU | job | 用时 | token/s | 时间 |",
           "|---|---|---|---|---:|---|---|---|---:|---:|---|"]
    for m in models:
        if m.sub == "ref":
            continue
        g = m.meta
        st, env = g.get("stats") or {}, g.get("env") or {}
        caps = [c for _, c in g.get("batch_caps") or []]
        samp = (f"T {g.get('temperature')}, top-p {g.get('top_p')}, top-k {g.get('top_k') or 'off'}"
                if g.get("mode") == "sample" else g.get("mode", "?"))
        out.append(f"| `{m.sub}/{m.path.name}` | {g.get('adapter') or g.get('model', '?')} | "
                   f"{'允许' if g.get('allow_eos') else '不许'} | {samp}{' **(dry run)**' if g.get('dry_run') else ''} | "
                   f"{g.get('samples', '?')} | {f'{min(caps):,}–{max(caps):,}' if caps else '?'} | "
                   f"{env.get('gpu', '–')} | {env.get('slurm_job') or '–'} | {num(st.get('seconds', float('nan')) / 60, 1)} 分 | "
                   f"{num(st.get('tokens_per_s', float('nan')), 0)} | {g.get('time', '–')} |")
    return out


def main_table(models: list[Model]) -> list[str]:
    out = ["| 模型 | 结束符 | 条数 | 合法 | 合法（容 1 s 内倒退） | 音数 | 时长 s | 覆盖 s | 每秒音数（中位） | 乐器数 "
           "| 乐器 F1 program "
           "| 乐器 F1 大类 | 有鼓 | 鼓一致 | 音高范围 | REST 占比 | 以结束符停 |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in models:
        eos = {"noeos": "不许", "eos": "允许", "ref": "–"}[m.sub]
        cells = [m.label, eos, f"{len(m.rows)}", num(mean_of(m, "valid"), pct=True),
                 num(mean_of(m, "valid_1s"), pct=True), num(mean_of(m, "n_notes")),
                 num(mean_of(m, "duration_s")), num(mean_of(m, "span_s")), num(median_of(m, "notes_per_s"), 2),
                 num(mean_of(m, "n_instruments"), 2), num(mean_of(m, "inst_f1"), pct=True),
                 num(mean_of(m, "fam_f1"), pct=True), num(mean_of(m, "has_drums"), pct=True),
                 num(mean_of(m, "drums_agree"), pct=True), num(mean_of(m, "pitch_range")),
                 num(mean_of(m, "rest_share"), pct=True), num(mean_of(m, "eos"), pct=True) if m.sub != "ref" else "–"]
        out.append("| " + " | ".join(cells) + " |")
    return out


def detail_table(models: list[Model]) -> list[str]:
    out = ["| 模型 | 结束符 | 乐器 P / R（program） | 乐器 P / R（大类） | 音数中位 [四分位] | 时长 s 中位 [四分位] "
           "| 没有音 | 三元组不完整 | 非事件 id | 时间倒退 | 倒退 ≥ 1 s | 出问题前 token 中位 [四分位] | 生成 token |",
           "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for m in models:
        eos = {"noeos": "不许", "eos": "允许", "ref": "–"}[m.sub]
        out.append(f"| {m.label} | {eos} | {num(mean_of(m, 'inst_p'), pct=True)} / {num(mean_of(m, 'inst_r'), pct=True)} "
                   f"| {num(mean_of(m, 'fam_p'), pct=True)} / {num(mean_of(m, 'fam_r'), pct=True)} "
                   f"| {quart(r['n_notes'] for r in m.rows)} | {quart(r['duration_s'] for r in m.rows)} "
                   f"| {num(rate(m, lambda r: r['n_notes'] == 0), pct=True)} "
                   f"| {num(rate(m, lambda r: r['bad_triplet'] > 0), pct=True)} "
                   f"| {num(rate(m, lambda r: r['non_event'] > 0), pct=True)} "
                   f"| {num(rate(m, lambda r: r['time_backwards'] > 0), pct=True)} "
                   f"| {num(rate(m, lambda r: r['big_backwards'] > 0), pct=True)} "
                   f"| {quart(r['clean_tokens'] for r in m.rows)} | {num(mean_of(m, 'n_tokens'), 0)} |")
    return out


def opening_table(models: list[Model]) -> list[str]:
    out = [f"| 模型 | 结束符 | 乐器 P（program） | 乐器 P（大类） | 有鼓 | 乐器数 | 不到 {capeval.OPEN_NOTES} 个音 |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for m in models:
        eos = {"noeos": "不许", "eos": "允许", "ref": "–"}[m.sub]
        out.append(f"| {m.label} | {eos} | {num(mean_of(m, 'open_inst_p'), pct=True)} | {num(mean_of(m, 'open_fam_p'), pct=True)} "
                   f"| {num(mean_of(m, 'open_drums'), pct=True)} | {num(mean_of(m, 'open_n_instruments'), 2)} "
                   f"| {num(rate(m, lambda r: r['n_notes'] < capeval.OPEN_NOTES), pct=True)} |")
    return out


def diff_table(models: list[Model], base: Model, ids: list[str], n_boot: int, seed: int) -> tuple[list[str], dict]:
    others = [m for m in models if m.sub != "ref" and m is not base]
    head = "| 指标 | " + " | ".join(f"{m.label}（结束符{'允许' if m.sub == 'eos' else '不许'}）− 原版" for m in others) + " |"
    out = [head, "|---|" + "---:|" * len(others)]
    res: dict = {}
    for f in DIFF_FIELDS:
        b = per_caption(base, ids, f)
        cells = []
        for m in others:
            d, lo, hi, n = paired_diff(per_caption(m, ids, f), b, n_boot=n_boot, seed=seed, median=f in MEDIAN)
            res[(m.key, f)] = (d, lo, hi, n)
            pct = f in PCT
            star = " *" if (lo > 0 or hi < 0) else ""
            cells.append(f"{num(d, pct=pct, sign=True)} [{num(lo, pct=pct, sign=True)}, {num(hi, pct=pct, sign=True)}]"
                         f"{star}" + (f" (n={n})" if n != len(ids) else ""))
        unit = "（百分点）" if f in PCT else ""
        out.append(f"| {NAMES.get(f, f)}{unit} | " + " | ".join(cells) + " |")
    return out, res


def stop_table(models: list[Model]) -> list[str]:
    out = ["| 模型 | 以结束符停 | 停时 token 中位 [四分位] | 停时音数 | 停时 s | 停时小节（caption 速度、4/4） | ≤ 1 小节 "
           "| 1–2 | 2–4 | 4–8 | > 8 | 到上限没停 |",
           "|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for m in models:
        if m.sub != "eos":
            continue
        st = [r for r in m.rows if r["eos"]]
        bars = [r["stop_bars"] for r in st if not math.isnan(r["stop_bars"])]
        nb = len(m.rows)

        def share(lo, hi):
            return num(sum(1 for x in bars if lo < x <= hi) / nb, pct=True)
        out.append(f"| {m.label} | {num(len(st) / nb, pct=True)} | {quart(r['stop_tokens'] for r in st)} "
                   f"| {quart(r['n_notes'] for r in st)} | {quart(r['stop_s'] for r in st)} | {quart(bars)} "
                   f"| {share(-1, 1)} | {share(1, 2)} | {share(2, 4)} | {share(4, 8)} | {share(8, math.inf)} "
                   f"| {num(1 - len(st) / nb, pct=True)} |")
    return out


def ratio_table(sizes: list[tuple[str, int, int, int]], replay_tokens: int, replay_labels: int, tps: float,
                batch: int) -> list[str]:
    n_sft = sum(s[1] for s in sizes)
    t_sft = sum(s[2] for s in sizes)
    l_sft = sum(s[3] for s in sizes)
    out = ["| 回放占总行数 | 回放行数 | 总行数 | 回放 token / epoch | 回放占 token | 回放占标签 token | 每 epoch token "
           f"| 每 epoch 步数（回放约占） | 每 epoch 用时（{tps:,.0f} token/s） |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in RATIOS:
        n_rep = round(r / (100 - r) * n_sft)
        tok = n_rep * replay_tokens
        lab = n_rep * replay_labels
        total = t_sft + tok
        steps = math.ceil((n_sft + n_rep) / batch)
        out.append(f"| {r}% | {n_rep:,} | {n_sft + n_rep:,} | {tok / 1e6:,.1f}M | {100 * tok / total:.1f}% "
                   f"| {100 * lab / (l_sft + lab):.1f}% | {total / 1e6:,.1f}M | {steps:,}（{n_rep / batch:,.0f}） "
                   f"| {total / tps / 60:,.0f} 分 |")
    return out


# --------------------------------------------------------------------------- report


def cmd_report(a: argparse.Namespace) -> int:
    d = Path(a.dir)
    cap_rows = sftdata.load_rows(a.cap)
    if {r["level"] for r in cap_rows} != {capeval.CAP_LEVEL}:
        sys.exit(f"[degrade] {a.cap} is not a caption (CAP) file")
    caps = {r["id"]: r for r in cap_rows}
    ids = sorted(caps)
    tag = sftdata.data_tag(a.cap)
    models = discover(d, tag, set(a.models) if a.models else None)
    if not models:
        sys.exit(f"[degrade] no gen_*_{tag}_*.jsonl under {d}/noeos or {d}/eos")
    for m in models:
        load_gen(m, caps)
    base = next((m for m in models if m.sub == "noeos" and m.name == a.base), None)
    ref = None if a.no_reference else reference(caps, Path(a.midi_root))
    shown = ([ref] if ref else []) + models

    tsv = Path(a.tsv) if a.tsv else d / "degrade_rows.tsv"
    tsv_name = tsv.name if tsv.resolve().parent == d.resolve() else _rel(tsv)  # report text: as before by default
    with tsv.open("w", encoding="utf-8") as fh:
        fh.write("\t".join(("model", "sub", "name", "id", "sample") + FIELDS) + "\n")
        for m in shown:
            for r in m.rows:
                vals = [("" if isinstance(r[f], float) and math.isnan(r[f]) else
                         f"{r[f]:.4g}" if isinstance(r[f], float) else str(r[f])) for f in FIELDS]
                fh.write("\t".join([m.label, m.sub, m.name, r["id"], str(r["sample"])] + vals) + "\n")

    lists = [caps[i]["meta"]["instrument_numbers_sorted"] or [] for i in ids]
    plen = sorted(caps[i]["n_prompt"] for i in ids)
    named_drums = sum("Drums" in (caps[i]["meta"].get("instrument_summary") or []) for i in ids)
    tempos = sorted(caps[i]["meta"].get("tempo") or 0 for i in ids)
    pick = caps[ids[0]].get("pick") or {}
    rep = [
        f"# {a.title}", "",
        f"`scripts/23_degrade_check.py report`（{time.strftime('%Y-%m-%d %H:%M')}）。描述文件 `{_rel(a.cap)}`；生成文件在 "
        f"`{_rel(d)}/noeos/`（不许结束符，原版的设置）和 `{_rel(d)}/eos/`（许结束符）；每条生成的明细在 `{tsv_name}`。", "",
        "## 1. 抽样和设置", "",
        f"- 描述：MIDI-LLM 的 {pick.get('of', 896)} 个评测 ID（`{pick.get('ids', 'midillm_eval_lakh_ids.txt')}`，全部是 "
        f"MidiCaps `test_set`）里按种子 {pick.get('seed', '?')} 抽 {len(ids)} 条（`capeval.pick_ids`：同一种子加大 n 时，"
        "前面的样本不变）。caption 和元数据取自 MidiCaps `train.json`。",
        f"- 提示 = 原版写法 `[BOS] + tok(SYSTEM + caption + \" \") + [183282]`，长 {plen[0]}–{plen[-1]} 个 id（中位 "
        f"{statistics.median(plen):g}）；生成上限 = 2048 − 同批最长的提示，按整数个三元组截（同 MT）。",
        f"- 元数据 `instrument_numbers_sorted`（每条轨一个 program，128 = 鼓；这里去重）：空的 {sum(not x for x in lists)} 条"
        f"（乐器重合、鼓一致不算这些）；不同 program 数中位 {statistics.median(len(set(x)) for x in lists):g}；"
        f"含鼓 {sum(128 in x for x in lists)} 条；caption 里点名鼓（`instrument_summary` 有 Drums）{named_drums} 条。"
        f"caption 速度中位 {statistics.median(tempos):g} BPM。",
        "- 生成：原版批量脚本的设置（温度 1.0、top-p 0.98、不用 top-k），只许原版的 `ALLOWED_TOKEN_IDS`"
        "（「许结束符」时另加 128001），每条描述采 1 个。", "",
        *settings_rows(models), "",
        "核对：", "",
    ]
    rep += [f"- `{m.key}`：{'；'.join(m.notes)}" for m in models]
    if ref:
        rep += [f"- 参照行：{'；'.join(ref.notes)}"]
    rep += [
        "", "## 2. 每个模型的平均值", "",
        "每条生成算一份指标再取平均（没定义的不算，比如没有音的生成没有每秒音数）；每秒音数取中位，因为个别生成把几百个音"
        "写在 0.1 秒里（S5b 的 L1 有一条每秒 5,400 个），平均值没有意义，配对差也用差的中位。时长 = 最后一个音结束的时间；"
        "覆盖时间把 REST 也算上（写完音以后一直写 REST，覆盖时间就比时长长）。乐器 F1：生成里出现的乐器集合 vs 元数据列表"
        "（program 或 16 个 GM 大类 + 鼓）。鼓一致 = 有没有鼓和元数据一样。音高范围只算非鼓的音。"
        "合法 = 三元组完整、时间不倒退；「容 1 s 内倒退」不算 1 秒以内的倒退（原版的倒退几乎都是和弦里 10 ms 的先后颠倒）；"
        "出问题前 token = 第一个不完整三元组或 ≥ 1 s 倒退之前的生成长度（没有问题就是全长）。"
        "**原曲开头（参照）**：描述对应的 MIDI 文件从头转成 anticipation token（加 REST，同 S0 `--pad-rest`），"
        "截到同样的上限，最多到 100 秒（anticipation 的时间 token 只到 100 秒）；表示「真实音乐」在这些指标上是什么样，"
        "不参与配对差。注意元数据的乐器列表是整首曲子的，开头不一定用到全部乐器，所以参照行的乐器 R 也不是 100%。", "",
        *main_table(shown), "",
        *detail_table(shown), "",
        f"开头 {capeval.OPEN_NOTES} 个音（按生成顺序的前 {capeval.OPEN_NOTES} 个音）：模型想停之前写的部分，不受后面写坏的影响，"
        "看它对 caption 里乐器的理解还在不在（P = 用到的乐器有多少在元数据列表里）。同一模型许 / 不许结束符的开头几乎一样"
        "（同样的种子，结束符的概率在开头很小）。", "",
        *opening_table(shown), "",
    ]
    if base and len(models) > 1:
        diff_lines, _ = diff_table(shown, base, ids, a.n_boot, a.seed)
        rep += [
            "## 3. 配对差：各模型 − 原版（不许结束符）", "",
            f"按 caption 配对（每条描述各采 1 个），差的平均值和 95% bootstrap 区间（重采样 caption，{a.n_boot:,} 次，"
            f"种子 {a.seed}）；* = 区间不含 0；百分比类指标的差是百分点。n = 两边都有定义的 caption 数（不足 {len(ids)} 时标出）。"
            "「许结束符」的列也减原版不许结束符的那份（原版在 S1 里允许结束符时也从来不出），这几列的音数和时长因为提前停而小，"
            "主要看比例类指标。", "",
            *diff_lines, "",
        ]
    else:
        rep += [f"（没有 `noeos/gen_{a.base}_{tag}_*.jsonl`，或者只有它：不出配对差）", ""]
    if any(m.sub == "eos" for m in models):
        rep += [
            "## 4. 许结束符时停在哪", "",
            "停时 = 结束符之前的生成；小节数按 caption 的速度（MidiCaps 估计值）和 4/4 换算，只作参考。"
            "各区间的百分比以全部生成为分母（没停的算在最后一列）。", "",
            *stop_table(models), "",
        ]
    sizes = train_sizes(a.train_data)
    replay_prompt = round(statistics.mean(plen))
    if sizes:
        rep += [
            "## 5. 合训时掺回放数据的代价（S5c / S5d）", "",
            "比例按「回放占合训总行数」算；L1 / MT 的行数和 token 数取自 "
            + "、".join(f"`{n}` train（{r:,} 行，{t / 1e6:.2f}M token，其中标签 {lab / 1e6:.2f}M）" for n, r, t, lab in sizes)
            + f"；回放每行按 {a.replay_tokens:,} token 估（PLAN；参照行的实际长度见第 1 节核对），其中标签 = 减去提示"
            f"（描述文件平均 {replay_prompt:,} 个 id）= {a.replay_tokens - replay_prompt:,}；有效 batch {a.batch}；"
            f"用时按 {a.tokens_per_s:,.0f} token/s（S3/S4 实测 4,500–5,300）。", "",
            "三种「份量」：①**步数**——每步 64 行按长度分批（`sftdata.shuffled_length_batches`），回放行都在 2,000 "
            "token 上下，基本自成一批；loss 是每步自己的标签 token 的平均，所以回放占的优化步数 ≈ 行比例（括号里的数）；"
            "②**算力**——用时和「回放占 token」成正比；③**标签 token**——SFT 行的提示很长（标签只占 "
            f"{100 * sum(x[3] for x in sizes) / sum(x[2] for x in sizes):.0f}%），回放行几乎全是标签，"
            "所以按 loss 里的 token 算，回放占得比行比例多得多（只有回放行和 SFT 行混在同一批时才按这个比例加权）。", "",
            *ratio_table(sizes, a.replay_tokens, a.replay_tokens - replay_prompt, a.tokens_per_s, a.batch), "",
        ]
    rep += ["## 6. 结论和建议", ""]
    notes = Path(a.notes) if a.notes else None
    if notes and notes.exists():
        rep += [notes.read_text(encoding="utf-8").strip(), ""]
    else:
        rep += ["（还没写：看了上面的结果再写，放进 `--notes` 文件。**比例由用户定。**）", ""]
    out = Path(a.out) if a.out else d / "degrade_check.md"
    out.write_text("\n".join(rep), encoding="utf-8")

    print(f"[degrade] {len(ids)} captions; {len(models)} generation files" + (" + reference" if ref else ""))
    for m in shown:
        print(f"[degrade] {m.key:22s} valid {num(mean_of(m, 'valid'), pct=True):>5} / {num(mean_of(m, 'valid_1s'), pct=True):>5}"
              f" notes {num(mean_of(m, 'n_notes')):>6}"
              f" dur {num(mean_of(m, 'duration_s')):>5}s inst F1 {num(mean_of(m, 'inst_f1'), pct=True):>5}"
              f" fam F1 {num(mean_of(m, 'fam_f1'), pct=True):>5} drums {num(mean_of(m, 'has_drums'), pct=True):>5}"
              f" REST {num(mean_of(m, 'rest_share'), pct=True):>5} EOS {num(mean_of(m, 'eos'), pct=True):>5}")
    for m in models:
        if m.problems:
            print(f"[degrade] CHECK {m.key}: {'; '.join(m.problems)}")
        if m.meta.get("dry_run"):
            print(f"[degrade] note: {m.key} is a dry run (filler, not a model)")
    print(f"[degrade] wrote {out}, {tsv}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S5b degradation check: caption prompts and the report")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("captions", help="(Mac) caption prompt file data/sft/cap_eval<n>.jsonl")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ids", default=str(EVAL_IDS))
    p.add_argument("--midicaps", default=str(MIDICAPS))
    p.add_argument("--tokenizer", default=None, help="Llama 3.2 tokenizer.json (default: the HF cache)")
    p.add_argument("--out", default=None, help="default data/sft/cap_eval<n>.jsonl")
    p = sub.add_parser("report", help="metrics + report of runs/degrade")
    p.add_argument("--dir", default=str(ROOT / "runs" / "degrade"))
    p.add_argument("--cap", default=str(ROOT / "data" / "sft" / "cap_eval200.jsonl"))
    p.add_argument("--models", nargs="+", default=None, help="only these generation names (+ the base)")
    p.add_argument("--base", default=BASE, help="name of the original model's no-EOS file")
    p.add_argument("--out", default=None, help="default <dir>/degrade_check.md")
    p.add_argument("--tsv", default=None, help="one line per generation; default <dir>/degrade_rows.tsv")
    p.add_argument("--title", default="S5b 退化检查：按 MidiCaps 描述生成（SFT 版 vs 原版）", help="report heading")
    p.add_argument("--notes", default=None, help="markdown appended as section 6 (conclusions, recommendation)")
    p.add_argument("--no-reference", action="store_true", help="skip the caption's own MIDI as a reference row")
    p.add_argument("--midi-root", default=str(MIDI_ROOT))
    p.add_argument("--train-data", nargs="*", default=[str(x) for x in TRAIN_DATA])
    p.add_argument("--replay-tokens", type=int, default=2000)
    p.add_argument("--tokens-per-s", type=float, default=5000.0)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if a.cmd == "report" and a.models and a.base not in a.models:
        a.models.append(a.base)
    return {"captions": cmd_captions, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
