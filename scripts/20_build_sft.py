#!/usr/bin/env python
"""S0: SFT token files for MIDI-LLM (PLAN.md section 1 "SFT 规范"; task card S0).

For every line of data/out/<name>.jsonl (l1_v0, l1_mido_v0, mt_v0, mt_mido_v0) writes one line of
data/sft/<name>.jsonl, same order:

  id, lakh_id, split, level, format ("bars" | "mido"), n_bars, bpm, win_quant, n_notes, programs,
  input_ids (prompt + MIDI tokens + EOS, relabel.sftfmt.build_example), n_prompt (labels: -100 on these)

plus data/sft/summary.md (rows, lengths, label tokens, training tokens per epoch, md5 of every file).

Assertions -- any failure: logs/20_failures*.tsv, exit 1, nothing written to data/sft/:
  * every row: prompt = [BOS] + text ids (no special id) + [MIDI_BOS]; total length <= 2048;
    label tokens (input_ids[n_prompt:]) = n_midi_tokens + 1: MIDI event ids, then one EOS;
    the target decoded by relabel.sfteval.ids_to_notes is valid and equals, note by note on the 1/16 grid
    (onset, duration, pitch, program), textfmt.parse_body / mtfmt.parse_parts_body of the bar-format text
    (the mido datasets use the bar text of the same id in l1_v0 / mt_v0, which must share the .mid);
    n_bars, n_notes, instrument / programs agree with the source jsonl;
  * mido datasets: target ids identical to the bar dataset's for the same id (same .mid);
  * --n-orig-check rows per dataset (default 20, seeded): the prompt rebuilt the way MIDI-LLM's
    generate_transformers.py builds it (see orig_prompt_ids) is identical token by token, and decodes back
    to the prompt string;
  * full run: row counts = the source jsonl (14,591 / 14,591 / 12,469 / 5,118).

Usage (midi-data env; workers default to half the cores):
  nice -n 10 python scripts/20_build_sft.py --limit 200    # dev: 200 seeded rows per dataset -> *_limit200.*
  nice -n 10 python scripts/20_build_sft.py                # all rows
  --pad-rest   insert anticipation REST events (S1 decides; writes *_rest.jsonl, the label-count check then
               becomes 3 x (notes + rests) + 1)
  S5a test set (data/out/l1_test.jsonl, mt_test.jsonl; split "test" on every row; bar text only):
  nice -n 10 python scripts/20_build_sft.py --datasets l1_test,mt_test --pad-rest
               -> data/sft/l1_test_rest.jsonl, mt_test_rest.jsonl, summary_test_rest.md (the default --datasets are
               the four v0 files; v0 and test datasets are built in separate runs, each with its own summary)
  Full-data build (2026-12-06; tagged datasets l1_<tag> / mt_<tag> = data/out/<name>.jsonl, bar text, train/val):
  python scripts/20_build_sft.py --datasets l1_all,mt_all --pad-rest
               -> data/sft/l1_all_rest.jsonl, mt_all_rest.jsonl, summary_all_rest.md (no fixed row counts)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anticipation.vocab import AUTOREGRESS, REST  # noqa: E402

from relabel import sftfmt  # noqa: E402
from relabel.mtfmt import parse_parts_body  # noqa: E402
from relabel.sfteval import ENote, ids_to_notes  # noqa: E402
from relabel.textfmt import instrument_name, parse_body  # noqa: E402
from relabel.tokens import find_tokenizer  # noqa: E402

SRC_DIR = ROOT / "data" / "out"
OUT_DIR = ROOT / "data" / "sft"
LOG_DIR = ROOT / "logs"
PLAN = ROOT / "PLAN.md"

# name -> (level, format, bar-format dataset with the same windows' bar text)
DATASETS = {
    "l1_v0": ("L1", "bars", None),
    "l1_mido_v0": ("L1", "mido", "l1_v0"),
    "mt_v0": ("MT", "bars", None),
    "mt_mido_v0": ("MT", "mido", "mt_v0"),
    "l1_test": ("L1", "bars", None),  # S5a test set (04/12 --tag test, 05/12_render --split test)
    "mt_test": ("MT", "bars", None),
}
V0_DATASETS = ("l1_v0", "l1_mido_v0", "mt_v0", "mt_mido_v0")  # the default --datasets
GROUP = {"l1_test": "test", "mt_test": "test"}  # summary_<group>*.md; v0 datasets: summary*.md
GROUP_SPLITS = {"": ("train", "val"), "test": ("test",)}  # any other group (a tag below): train / val
# Full-data build (2026-12-06): data/out/{l1,mt}_<tag>.jsonl from 05_render_l1.py / 12_render_mt.py --name l1_<tag> /
# mt_<tag> (bar text, train/val) are datasets too, group <tag> (summary_<tag>*.md); e.g. l1_all,mt_all.
TAGGED = re.compile(r"^(l1|mt)_([A-Za-z0-9]+)$")


def dataset_info(name: str) -> tuple[str, str, str | None]:
    """(level, format, bar dataset) of a listed dataset or of a tagged one (l1_<tag> / mt_<tag>: bar text)."""
    if name in DATASETS:
        return DATASETS[name]
    m = TAGGED.match(name)
    if not m or m.group(2) in ("v0", "test", "mido"):
        raise KeyError(name)
    return ("L1" if m.group(1) == "l1" else "MT"), "bars", None


def group_of(name: str) -> str:
    return GROUP.get(name, "") if name in DATASETS else TAGGED.match(name).group(2)
BUILD_ORDER = ("l1_v0", "mt_v0", "l1_mido_v0", "mt_mido_v0", "l1_test", "mt_test")  # bar datasets first (mido targets are compared)
EXPECTED_ROWS = {"l1_v0": 14_591, "l1_mido_v0": 14_591, "mt_v0": 12_469, "mt_mido_v0": 5_118, "l1_test": 296, "mt_test": 267}
PLAN_MAX_LEN = {"l1_v0": 562, "l1_mido_v0": 1_700, "mt_v0": 1_989, "mt_mido_v0": 1_990}
PLAN_SYSTEM_TOKENS = 18
QUANT_OK = 0.9
TEXT_TPQ = 4  # parse the bar text at 4 ticks per beat: one tick = one 1/16 step, like sfteval.ENote

# ---- MIDI-LLM's generate_transformers.py prompt, rebuilt independently of relabel.sftfmt (as recorded in
# PLAN.md "SFT 规范"; no local copy of the script): the description goes after the system prompt, plus one
# space ("consistent with training"); the tokenizer is called with its defaults (adds <|begin_of_text|>);
# AMT_GPT2_BOS_ID = Llama vocab size + anticipation's AUTOREGRESS is appended.
ORIG_SYSTEM_PROMPT = ("You are a world-class composer. Please compose some music according to the following "
                      "description: ")


def orig_prompt_ids(tok, description: str) -> list[int]:
    prompt = ORIG_SYSTEM_PROMPT + description + " "
    input_ids = list(tok.encode(prompt).ids)
    amt_gpt2_bos_id = tok.get_vocab_size(with_added_tokens=True) + AUTOREGRESS
    return input_ids + [amt_gpt2_bos_id]


# --------------------------------------------------------------------------- per-row work (in workers)

_TOK = None


def _init_worker(tok_path: str) -> None:
    global _TOK
    _TOK = sftfmt.load_tokenizer(tok_path)


def _expected(level: str, bar_text: str, attrs: dict):
    """(n_bars, sorted ENotes, programs) from the bar-format text."""
    if level == "L1":
        nb, notes = parse_body(bar_text, TEXT_TPQ)
        prog = int(attrs["program"])
        return nb, sorted(ENote(n.start, n.dur, n.pitch, prog) for n in notes), [prog]
    nb, parts = parse_parts_body(bar_text, TEXT_TPQ)
    return nb, sorted(ENote(n.start, n.dur, n.pitch, p) for p, ns in parts.items() for n in ns), sorted(parts)


def _first_diff(got: list, exp: list) -> str:
    for i, (g, e) in enumerate(zip(got, exp)):
        if g != e:
            return f"note #{i}: decoded {tuple(g)} vs text {tuple(e)} (start, dur, pitch, program)"
    return f"{len(got)} decoded notes vs {len(exp)} from the text"


def build_row(task):
    """-> (id, json line, failures, stats, target hash); an exception becomes an 'error' failure (line None)."""
    try:
        return _build_row(task)
    except Exception as ex:  # noqa: BLE001 -- reported as a failure, never swallowed
        return task[0].get("id"), None, [(task[0].get("id"), "error", f"{type(ex).__name__}: {ex}")], None, None


def _build_row(task):
    rec, level, fmt, bar, pad_rest = task
    rid, attrs = rec["id"], rec["attrs"]
    fails: list[tuple[str, str, str]] = []

    def fail(check: str, detail="") -> None:
        fails.append((rid, check, str(detail)))

    n_bars, bpm = int(rec["n_bars"]), attrs["bpm"]
    if rec["level"] != level:
        fail("level", rec["level"])
    if rec.get("format", "bars") != fmt:
        fail("format", rec.get("format"))
    bar_text = rec["text"]
    if bar is not None:
        bar_text, bar_midi = bar
        if bar_midi != rec["midi_path"]:
            fail("midi_path_vs_bar", f"{rec['midi_path']} != {bar_midi}")

    ids, n_prompt = sftfmt.build_example(rec["text"], ROOT / rec["midi_path"], _TOK, pad_rest=pad_rest)
    prompt, target = ids[:n_prompt], ids[n_prompt:]
    if n_prompt < 3 or prompt[0] != sftfmt.BOS or prompt[-1] != sftfmt.MIDI_BOS:
        fail("prompt_ends", f"{prompt[:2]} ... {prompt[-2:]}")
    if any(x >= sftfmt.BOS for x in prompt[1:-1]):
        fail("special_in_text", [x for x in prompt[1:-1] if x >= sftfmt.BOS][:5])
    if len(ids) > sftfmt.MAX_LEN:
        fail("too_long", len(ids))
    if not target or target[-1] != sftfmt.EOS or sftfmt.EOS in target[:-1]:
        fail("eos", f"last={target[-1:]}, EOS count={target.count(sftfmt.EOS)}")
    lo, hi = sftfmt.LLAMA_VOCAB_SIZE, sftfmt.LLAMA_VOCAB_SIZE + REST
    if any(not lo <= x <= hi for x in target[:-1]):
        fail("non_event_target", [x for x in target[:-1] if not lo <= x <= hi][:5])
    labels = sftfmt.labels_for(ids, n_prompt)
    n_label = sum(1 for x in labels if x != sftfmt.IGNORE_INDEX)

    dec = ids_to_notes(target, bpm, n_bars)
    want_label = 3 * (int(attrs["n_notes"]) + dec.n_rest) + 1 if pad_rest else int(rec["n_midi_tokens"]) + 1
    if n_label != want_label or n_label != len(target):
        fail("label_count", f"{n_label} labels, {len(target)} target ids, expected {want_label}")
    if dec.n_rest and not pad_rest:
        fail("rest_tokens", dec.n_rest)
    if not dec.valid:
        fail("gold_invalid", dec.errors)

    nb, exp, programs = _expected(level, bar_text, attrs)
    got = sorted(dec.notes)
    if nb != n_bars:
        fail("n_bars", f"text {nb} != {n_bars}")
    if got != exp:
        fail("gold_notes", _first_diff(got, exp))
    if len(got) != int(attrs["n_notes"]):
        fail("n_notes", f"{len(got)} != {attrs['n_notes']}")
    if level == "L1":
        if instrument_name(programs[0]) != attrs["instrument"]:
            fail("instrument", f"{instrument_name(programs[0])} != {attrs['instrument']}")
    elif programs != [int(p) for p in attrs["programs"]]:
        fail("programs", f"{programs} != {attrs['programs']}")

    out = {"id": rid, "lakh_id": rec["lakh_id"], "split": rec["split"], "level": level, "format": fmt,
           "n_bars": n_bars, "bpm": bpm, "win_quant": attrs.get("win_quant"), "n_notes": int(attrs["n_notes"]),
           "programs": programs, "input_ids": ids, "n_prompt": n_prompt}
    line = json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    stats = (rec["split"], attrs.get("win_quant"), n_prompt, len(ids), n_label, int(rec["n_text_tokens"]))
    digest = hashlib.sha1(",".join(map(str, target)).encode()).hexdigest()
    return rid, line, fails, stats, digest


# --------------------------------------------------------------------------- main process


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _select(rows: list[dict], limit: int, seed: int, name: str, prefer: list[str] | None) -> list[int]:
    """Row indices to build: all, or (--limit) a seeded sample, preferring ids already picked elsewhere."""
    if not limit or limit >= len(rows):
        return list(range(len(rows)))
    rng = random.Random(f"{seed}:{name}")
    if prefer is None:
        return sorted(rng.sample(range(len(rows)), limit))
    want = set(prefer)
    first = [i for i, r in enumerate(rows) if r["id"] in want]
    others = [i for i, r in enumerate(rows) if r["id"] not in want]
    rng.shuffle(others)
    return sorted((first + others)[:limit])


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _q(xs) -> str:
    a = np.asarray(xs, dtype=float)
    if not len(a):
        return "| – | – | – | – | – | – | – |"
    q = np.percentile(a, [5, 50, 95, 99])
    return (f"| {a.min():,.0f} | {q[0]:,.0f} | {q[1]:,.0f} | {q[2]:,.0f} | {q[3]:,.0f} | {a.max():,.0f} "
            f"| {a.mean():,.1f} |")


def write_summary(path: Path, built: dict, info: dict) -> None:
    events = "ops.pad(midi_to_events(.mid))" if info["pad_rest"] else "midi_to_events(.mid)"
    n_labels = ("3 × (notes + REST events) + 1 (MIDI event ids with `anticipation.ops.pad`'s REST triplets, "
                "then EOS)" if info["pad_rest"] else "`n_midi_tokens` + 1 (MIDI event ids, then EOS)")
    group = info.get("group", "")
    splits = GROUP_SPLITS.get(group, ("train", "val"))
    title = {"": "# SFT token files (S0)", "test": "# SFT token files: test set (S5a)"}.get(
        group, f"# SFT token files: `{group}` (full-data build, 2026-12-06)")
    L = [title, "",
         "Built by `scripts/20_build_sft.py` from `data/out/<name>.jsonl` and the window `.mid` files; "
         "format in `relabel/sftfmt.py`, decoding and checks in `relabel/sfteval.py`. "
         "Same order as the source jsonl." + info["limit_note"], "",
         "- Sequence: `[128000] + tok(SYSTEM + text + \" \") + [183282] + [128256 + e for e in "
         f"{events}] + [128001]` (`input_ids`); the first `n_prompt` ids are the prompt "
         "(labels -100), the rest are MIDI tokens + EOS (labels = ids). Pad with 128009, labels -100.",
         f"- SYSTEM = `{sftfmt.SYSTEM}` ({PLAN_SYSTEM_TOKENS} tokens, trailing space). "
         f"REST padding: {'**on**' if info['pad_rest'] else 'off'}. Tokenizer: `{info['tokenizer']}`.",
         "- Row fields: `id, lakh_id, split, level, format, n_bars, bpm, win_quant, n_notes, programs, "
         "input_ids, n_prompt` (`programs` sorted; L1 has one; `format` is `bars` or `mido`).",
         "- **Assertion failures: 0.** Every row: prompt = BOS + text ids + 183282; length <= 2048; "
         f"label tokens = {n_labels}; the target decoded by "
         "`sfteval.ids_to_notes` is valid and equals the bar text's notes on the 1/16 grid (onset, duration, "
         "pitch, program; the mido datasets use the bar text of the same id); n_bars / n_notes / instruments "
         "agree with the source.",
         f"- Original-style prompt (MIDI-LLM `generate_transformers.py` as recorded in PLAN): "
         f"{info['orig']}. mido targets identical to the bar dataset's: {info['cross']}.", "",
         "## Files", "",
         "| file | rows | " + " | ".join(splits) + " | level | format | md5 |",
         "|---|---:|" + "---:|" * len(splits) + "---|---|---|"]
    for name, b in built.items():
        sp = Counter(s[0] for s in b["stats"])
        L.append(f"| `{b['file']}` | {len(b['stats']):,} | " + " | ".join(f"{sp.get(s, 0):,}" for s in splits)
                 + f" | {dataset_info(name)[0]} | {dataset_info(name)[1]} | `{b['md5']}` |")
    L += ["", "## Lengths (tokens)", "",
          "Total = all of `input_ids` (special tokens included; budget 2048, no truncation). "
          "PLAN max = the longest sequence in PLAN.md \"SFT 规范\".", "",
          "| dataset | what | min | q5 | q50 | q95 | q99 | max | mean |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, b in built.items():
        st = b["stats"]
        for what, col in (("total", 3), ("prompt (`n_prompt`)", 2), ("label tokens", 4)):
            L.append(f"| {name} | {what} " + _q([s[col] for s in st]))
    L += ["", "| dataset | max total | PLAN max | rows > 2048 |", "|---|---:|---:|---:|"]
    for name, b in built.items():
        plan = f"{PLAN_MAX_LEN[name]:,}" if name in PLAN_MAX_LEN else "–"
        L.append(f"| {name} | {max(s[3] for s in b['stats']):,} | {plan} "
                 f"| {sum(1 for s in b['stats'] if s[3] > sftfmt.MAX_LEN)} |")
    L += ["", "`n_prompt` − `n_text_tokens` (source jsonl, text alone without special tokens) = BOS + 18 system "
          "tokens + trailing space + 183282 − 1, because the system prompt's trailing space merges into the text's "
          "first word: usually 20; 21 when the text starts with a number (`128 BPM, ...`: the space stays a token "
          "of its own); 19 for `Instruments: ...` (MT template 2: `In`+`struments` alone, `ĠInstruments` after "
          "the space). This is why the prompt is tokenized as one string, never piece by piece.", "",
          "| dataset | value counts |", "|---|---|"]
    for name, b in built.items():
        vc = Counter(s[2] - s[5] for s in b["stats"])
        L.append(f"| {name} | " + ", ".join(f"{k}: {v:,}" for k, v in sorted(vc.items())) + " |")

    if group == "test":  # no training rows: the per-run training table is about the v0 files
        L += ["", f"Every row has split `{group}`. Score generations with `scripts/21_eval_sft.py --split {group}` and "
              f"compare runs with `scripts/22_compare_sft.py --split {group}`; generate with "
              f"`train/generate.py --split {group}`.", ""]
        path.write_text("\n".join(L), encoding="utf-8")
        return
    L += ["", "## Training tokens per epoch (train split; PLAN S2–S4 runs)" if not group else
          "## Training tokens per epoch (train split)", "",
          "| run | data | train rows | input tokens | label tokens | val rows |", "|---|---|---:|---:|---:|---:|"]
    if group:  # a tagged full-data group: one line per file
        for name, b in built.items():
            st = b["stats"]
            tr = [s for s in st if s[0] == "train"]
            L.append(f"| – | `{Path(b['file']).stem}` | {len(tr):,} | {sum(s[3] for s in tr):,} | "
                     f"{sum(s[4] for s in tr):,} | {sum(1 for s in st if s[0] == 'val'):,} |")
        path.write_text("\n".join(L + [""]), encoding="utf-8")
        return

    def run_line(run: str, name: str, desc: str, keep) -> None:
        if name not in built:
            return
        st = [s for s, i in zip(built[name]["stats"], built[name]["ids"]) if keep(s, i)]
        tr = [s for s in st if s[0] == "train"]
        L.append(f"| {run} | {desc} | {len(tr):,} | {sum(s[3] for s in tr):,} | {sum(s[4] for s in tr):,} "
                 f"| {sum(1 for s in st if s[0] == 'val'):,} |")

    def f_(name: str) -> str:  # file stem as built (l1_v0, l1_v0_rest, ...)
        return Path(built[name]["file"]).stem if name in built else name

    shared = set(built["mt_mido_v0"]["ids"]) if "mt_mido_v0" in built else set()
    run_line("l1_full (S2)", "l1_v0", f"`{f_('l1_v0')}`", lambda s, i: True)
    run_line("l1_q90 (S2)", "l1_v0", f"`{f_('l1_v0')}`, win_quant ≥ 0.9",
             lambda s, i: s[1] is not None and s[1] >= QUANT_OK)
    run_line("l1_mido (S3)", "l1_mido_v0", f"`{f_('l1_mido_v0')}`", lambda s, i: True)
    run_line("mt_full (S4)", "mt_v0", f"`{f_('mt_v0')}`", lambda s, i: True)
    if shared:
        run_line("mt_shared (S4)", "mt_v0", f"`{f_('mt_v0')}` ∩ `mt_mido_v0` ids", lambda s, i: i in shared)
    run_line("mt_mido_shared (S4)", "mt_mido_v0", f"`{f_('mt_mido_v0')}`", lambda s, i: True)
    L += ["", "Subsets are not separate files: filter by column at training time (`--min-win-quant 0.9`, "
          "`--ids-from <file>`).", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="S0: SFT token files (prompt + MIDI tokens + EOS) for MIDI-LLM")
    ap.add_argument("--limit", type=int, default=0, help="dev run on N seeded rows per dataset")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--datasets", default=",".join(V0_DATASETS),
                    help="comma-separated, from " + ",".join(DATASETS) + " (default: the four v0 files; the test "
                         "datasets go in a run of their own)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="default: half the cores")
    ap.add_argument("--tokenizer", default=None, help="Llama 3.2 tokenizer.json (default: HF cache)")
    ap.add_argument("--pad-rest", action="store_true", help="insert anticipation REST events (off by default)")
    ap.add_argument("--n-orig-check", type=int, default=20, help="rows per dataset rebuilt the original way")
    a = ap.parse_args()
    asked = [n for n in a.datasets.split(",") if n]
    unknown = []
    for n in asked:
        try:
            dataset_info(n)
        except KeyError:
            unknown.append(n)
    names = [n for n in BUILD_ORDER if n in asked] + [n for n in dict.fromkeys(asked) if n not in DATASETS]
    if unknown or not names:
        sys.exit(f"[20] unknown datasets: {sorted(unknown)}")
    groups = {group_of(n) for n in names}
    if len(groups) != 1:
        sys.exit("[20] build the v0 datasets, the test datasets and each tagged group (l1_<tag>,mt_<tag>) in separate "
                 "runs (each writes its own summary)")
    group = groups.pop()
    gsfx = f"_{group}" if group else ""  # summary<gsfx><sfx>.md, logs/20_failures<gsfx><sfx>.tsv
    a.tokenizer = a.tokenizer or find_tokenizer()
    if not a.tokenizer or not Path(a.tokenizer).exists():
        sys.exit("[20] Llama 3.2 tokenizer.json not found; pass --tokenizer PATH")
    sfx = (f"_limit{a.limit}" if a.limit else "") + ("_rest" if a.pad_rest else "")
    t0 = time.time()

    tok = sftfmt.load_tokenizer(a.tokenizer)
    n_sys = len(tok.encode(sftfmt.SYSTEM, add_special_tokens=False).ids)
    fails: list[tuple[str, str, str]] = []
    if n_sys != PLAN_SYSTEM_TOKENS:
        fails.append(("SYSTEM", "system_tokens", f"{n_sys} != {PLAN_SYSTEM_TOKENS}"))
    if sftfmt.SYSTEM != ORIG_SYSTEM_PROMPT or (PLAN.exists() and sftfmt.SYSTEM not in PLAN.read_text("utf-8")):
        fails.append(("SYSTEM", "system_text", "sftfmt.SYSTEM differs from the original-style copy or PLAN.md"))
    print(f"[20] datasets {names}; workers {a.workers}; pad_rest {a.pad_rest}; tokenizer {a.tokenizer}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    built: dict[str, dict] = {}
    digests: dict[str, dict[str, str]] = {}
    picked: dict[str, list[str]] = {}
    orig_ok, cross_n = {}, {}
    ctx = mp.get_context("spawn")
    pool = ctx.Pool(a.workers, initializer=_init_worker, initargs=(a.tokenizer,)) if a.workers > 1 else None
    if pool is None:
        _init_worker(a.tokenizer)
    try:
        for name in names:
            level, fmt, bar_name = dataset_info(name)
            rows = _read_jsonl(SRC_DIR / f"{name}.jsonl")
            bar = None
            if bar_name:
                bar = {r["id"]: (r["text"], r["midi_path"]) for r in _read_jsonl(SRC_DIR / f"{bar_name}.jsonl")}
            sel = _select(rows, a.limit, a.seed, name, picked.get(bar_name))
            picked[name] = [rows[i]["id"] for i in sel]
            chk = set(random.Random(f"{a.seed}:orig:{name}").sample(range(len(sel)), min(a.n_orig_check, len(sel))))
            tasks = []
            for i in sel:
                r = rows[i]
                b = None
                if bar is not None:
                    b = bar.get(r["id"])
                    if b is None:
                        fails.append((r["id"], "no_bar_row", f"id not in {bar_name}"))
                        continue
                tasks.append((r, level, fmt, b, a.pad_rest))
            tmp = OUT_DIR / f".{name}{sfx}.jsonl.tmp"
            stats, ids, kept = [], [], {}
            digests[name] = {}
            every = max(len(tasks) // 2, 1)
            it = pool.imap(build_row, tasks, chunksize=32) if pool else map(build_row, tasks)
            with tmp.open("w", encoding="utf-8") as fh:
                for j, (rid, line, f, st, dg) in enumerate(it):
                    fails += f
                    if line is not None:
                        fh.write(line + "\n")
                        stats.append(st)
                        ids.append(rid)
                        digests[name][rid] = dg
                        if j in chk:
                            kept[j] = line
                    if (j + 1) % every == 0 or j + 1 == len(tasks):
                        print(f"[20] {name}: {j + 1:,}/{len(tasks):,}  failures={len(fails)}  "
                              f"{time.time() - t0:.0f}s", flush=True)

            # the prompt rebuilt the original way, token by token
            n_ok = 0
            for j, line in sorted(kept.items()):
                row, rec = json.loads(line), tasks[j][0]
                got, want = row["input_ids"][:row["n_prompt"]], orig_prompt_ids(tok, rec["text"])
                text_back = tok.decode(got[1:-1], skip_special_tokens=False)
                if got != want:
                    k = next((i for i, (x, y) in enumerate(zip(got, want)) if x != y), min(len(got), len(want)))
                    fails.append((rec["id"], "orig_prompt", f"first difference at {k}: {got[k:k + 3]} vs {want[k:k + 3]}"))
                elif text_back != ORIG_SYSTEM_PROMPT + rec["text"] + " ":
                    fails.append((rec["id"], "prompt_decode", "decoded prompt text differs"))
                else:
                    n_ok += 1
            orig_ok[name] = (n_ok, len(kept))
            # mido targets == bar targets (same .mid)
            if bar_name and bar_name in digests:
                common = [i for i in ids if i in digests[bar_name]]
                bad = [i for i in common if digests[name][i] != digests[bar_name][i]]
                fails += [(i, "mido_vs_bar_target", f"target ids differ from {bar_name}") for i in bad]
                cross_n[name] = (len(common) - len(bad), len(common))
            if not a.limit and name in EXPECTED_ROWS and len(ids) != EXPECTED_ROWS[name]:
                fails.append((name, "row_count", f"{len(ids):,} != {EXPECTED_ROWS[name]:,}"))
            if len(ids) != len(sel):
                fails.append((name, "row_count", f"{len(ids):,} built != {len(sel):,} selected"))
            built[name] = {"stats": stats, "ids": ids, "tmp": tmp, "file": f"data/sft/{name}{sfx}.jsonl"}
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    if fails:
        fpath = LOG_DIR / f"20_failures{gsfx}{sfx}.tsv"
        with fpath.open("w", encoding="utf-8") as fh:
            fh.write("id\tcheck\tdetail\n")
            fh.writelines(f"{w}\t{c}\t{d}\n" for w, c, d in fails)
        for b in built.values():
            b["tmp"].unlink(missing_ok=True)
        print(f"[20] ASSERTION FAILURES: {len(fails)} in {len({w for w, _, _ in fails})} rows -> "
              f"{fpath.relative_to(ROOT)}; by check {dict(Counter(c for _, c, _ in fails))}")
        print("[20] nothing written to data/sft/")
        return 1

    for name, b in built.items():
        final = ROOT / b["file"]
        b["tmp"].replace(final)
        # read back line by line: same ids in the same order, keys in order, lengths as built
        keys = ["id", "lakh_id", "split", "level", "format", "n_bars", "bpm", "win_quant", "n_notes", "programs",
                "input_ids", "n_prompt"]
        n_back = 0
        with final.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                s = b["stats"][n_back]
                assert list(r) == keys and r["id"] == b["ids"][n_back], (name, n_back)
                assert len(r["input_ids"]) == s[3] and r["n_prompt"] == s[2], (name, r["id"])
                n_back += 1
        assert n_back == len(b["ids"]), (name, n_back)
        b["md5"] = _md5(final)

    def fmt_counts(d: dict) -> str:
        return ", ".join(f"{k} {ok}/{n}" for k, (ok, n) in d.items()) or "–"

    info = {"pad_rest": a.pad_rest, "tokenizer": a.tokenizer, "orig": fmt_counts(orig_ok), "cross": fmt_counts(cross_n),
            "limit_note": f" Dev run: --limit {a.limit} (seed {a.seed}) rows per dataset." if a.limit else "",
            "group": group}
    summary = OUT_DIR / f"summary{gsfx}{sfx}.md"
    write_summary(summary, built, info)

    print(f"[20] assertion failures: 0; original-style prompt: {info['orig']}; mido vs bar targets: {info['cross']}")
    for name, b in built.items():
        st = b["stats"]
        print(f"[20] {b['file']}: {len(st):,} rows; total max {max(s[3] for s in st):,} "
              f"(PLAN {f'{PLAN_MAX_LEN[name]:,}' if name in PLAN_MAX_LEN else '–'}); "
              f"label q50 {int(np.median([s[4] for s in st]))}; md5 {b['md5']}")
    print(f"[20] wrote {summary.relative_to(ROOT)}; done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
