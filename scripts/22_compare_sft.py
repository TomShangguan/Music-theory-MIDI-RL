#!/usr/bin/env python
"""S2: compare SFT runs scored on the same val windows -> <run>/<--out-name> in every run directory.

PLAN.md task cards S2-S4 ("对比表"). Per run (written on OSCAR by train/sft_lora.py and train/generate.py, pulled
with train/sync.sh): train_log.jsonl (val loss at step 0 and at the end of every epoch, train_runtime),
run_args.json, env.json, gen_<ckpt>_<tag>_<mode>.jsonl and gen_meta/; the zero-shot baseline's generation files
(--baseline-gen); the token file whose val windows are compared (--data). Each run's generation files are those
tagged with the token file of its own run_args.json; a run trained on another file (S3: l1_mido_v0_rest vs
l1_v0_rest) must have the same val targets as --data (checked).

All generation files are scored again with relabel/sfteval -- the calls of scripts/21_eval_sft.py (the baseline as
there with --baseline: EOS not required, onsets outside the window dropped), so the numbers are those of each run's
metrics.md (checked against its eval_<gen>.tsv when present). Added on top of metrics.md:
  - val loss per epoch next to greedy / sampled F1, all runs and the baseline in one table;
  - the val windows split in two (default ``win_quant >= 0.9``, the l1_q90 training filter, vs the rest; windows
    without win_quant count as the rest, as in that filter), with 95% bootstrap CIs inside each part;
  - paired differences (``relabel.sfteval.bootstrap_diff``, the same resampled windows on both sides): the first
    run minus the second at every common checkpoint (``--pair-by steps``: at checkpoints paired by optimizer steps
    instead, for runs of different lengths), and every run's last checkpoint minus the baseline;
  - generation length (generated ids per window vs the gold answer, paired, with a CI): S2's epoch-1 generations
    were short because the sorted batch order ended every epoch on the shortest rows;
  - training cost: time per epoch (``train_runtime`` of the attempts that finished / the epochs they trained),
    train tokens per epoch, tokens/s; and the train-loss rhythm from train_log.jsonl (label tokens per log line,
    autocorrelation of the detrended loss at a lag of 50 steps = the sawtooth of S1/S2's sorted order);
  - MT (S4): the same tables by number of parts (last checkpoints; paired differences of the first two runs);
  - validity in detail: the share of generations with each structural problem (no EOS, onsets outside the
    window, time going back, broken triplets), greedy and sampled;
  - ``--export-mid N``: N val windows (seeded, half from each part); the greedy output of every run's last
    checkpoint written to <run>/samples_mid/<id>_<ckpt>_greedy.mid at the window's BPM (tpq 480, 4/4, velocity
    80; the generated 10 ms timing unquantized; REST dropped; notes after the window kept), next to a copy of the
    gold window (<id>_gold.mid). Each exported file is read back through anticipation and must decode to the
    same window notes as the generation.
``--ids-from`` (S4: the 95 val windows that both the bars and the mido token files have) compares only those
val windows, for every run and the baseline: generation files may cover more windows (mt_full, the baseline), and
must cover all of these. A run's val loss counts only if its own val set (token file + --ids-from of its
run_args.json, as train/sft_lora.py) is exactly the windows compared; otherwise it is marked †.
The baseline's val loss is the step-0 val loss (the original model) of a run trained on --data itself, i.e. on the
baseline's prompts; runs trained on another token file (S3: mido texts) have their own step-0 loss, listed apart.
``--pair-by steps`` (S4: mt_full, 3 epochs of 12,232 rows = 576 steps, vs mt_shared_e7, 7 epochs of 5,023 rows = 553
steps): each checkpoint of the first run is paired with the checkpoint of the second nearest in optimizer steps,
kept only when that one's nearest in the first run is it in turn (steps from each run's checkpoints.tsv).

Usage (midi-data env, repo root):
  python scripts/22_compare_sft.py --data data/sft/l1_v0_rest.jsonl --runs runs/l1_full runs/l1_q90 \\
      --baseline-gen 'runs/baseline/gen_base_l1_*.jsonl' --out-name compare_s2.md --export-mid 10
  S3: --runs runs/l1_mido runs/l1_full_shuf --out-name compare_s3.md --export-mid 10 (same --data, l1_mido found
      by its own tag); --runs runs/l1_full_shuf runs/l1_full --out-name compare_order.md (batch order only).
  S4: --data data/sft/mt_v0_rest.jsonl --baseline-gen 'runs/baseline/gen_base_mt_*.jsonl' and
      --runs runs/mt_full --out-name compare_s4_full.md --export-mid 10 (all 237 val windows), or
      --runs runs/mt_mido_shared runs/mt_shared --ids-from data/sft/mt_mido_v0_rest.jsonl
      --out-name compare_s4_format.md --export-mid 10 (the 95 shared windows); 7 epochs: --runs
      runs/mt_mido_shared_e7 runs/mt_shared_e7 --out-name compare_s4_format_e7.md; data at the same steps: --runs
      runs/mt_full runs/mt_shared_e7 --pair-by steps --out-name compare_s4_data_e7.md (same --ids-from).
  --limit N: only the first N val ids (sorted, after --ids-from), for a quick check.
``--split S`` (default val): compare on the S windows of --data. For a split other than val (S5a: the test set,
scored once at the very end of S5) every run's generation files are those tagged with --data itself
(``train/generate.py --data <test file> --split test``), not with the run's training file, and there is no
"same targets" check; val losses stay those of each run's own val set (marked †, as they are not on these windows).
  S5 final: --data data/sft/l1_test_rest.jsonl --split test --runs runs/sft_v0 runs/l1_full_shuf
      --out-name compare_test_l1.md (MT: data/sft/mt_test_rest.jsonl, runs/mt_full, compare_test_mt.md).
A run trained on several token files (S5d: run_args.json "data" = [l1_v0_rest, mt_v0_rest, replay_r10]) is compared
through the one of them that matches --data: the file with the tag of --data, else the only one of its level (then
its val targets are checked as above). Its generation files are those of that file, its val windows that file's val
rows, its val loss that file's (``eval_<tag>_token_loss`` in train_log.jsonl); train rows and tokens per epoch count
all its files.
  S5d: --data data/sft/l1_v0_rest.jsonl --runs runs/sft_v0_r10 runs/l1_full_shuf --out-name compare_s5d_l1.md
      (MT: data/sft/mt_v0_rest.jsonl, runs/mt_full, compare_s5d_mt.md).
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import mido
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from anticipation.vocab import DUR_OFFSET, MAX_PITCH, NOTE_OFFSET, REST, TIME_OFFSET  # noqa: E402

from relabel import sftdata  # noqa: E402
from relabel.sfteval import (  # noqa: E402
    BUCKET_ORDER,
    DRUM_PROGRAM,
    bootstrap_ci,
    bootstrap_diff,
    bucket,
    error_summary,
    ids_to_notes,
    score,
    summarize,
)
from relabel.sftfmt import EOS, LLAMA_VOCAB_SIZE, midi_ids  # noqa: E402

GEN_RE = re.compile(r"^gen_(?P<name>[^_]+)_(?P<tag>[^_]+)_(?P<mode>greedy|sample)\.jsonl$")
CKPT_RE = re.compile(r"checkpoint-(\d+)/?$")
MODES = ("greedy", "sample")
TSV_CHECK = ("tp", "tp_dur", "n_pred", "n_gold", "valid", "exact")
RHYTHM_STEPS = 50  # S1/S2's sorted order: megabatches of 50 steps (transformers' cap; l1_q90's 9,098 rows: 35)
STRUCTURAL = (("no_eos", "no EOS"), ("onset_outside", "onset outside the window"),
              ("time_backwards", "time backwards"), ("bad_triplet", "broken triplet"),
              ("non_event_token", "non-event token"))  # relabel.sfteval.ids_to_notes error kinds
MT_PROMPT_CHARS = 300  # MT prompts (up to 1,500 tokens) are cut to this many characters in the export list


# --------------------------------------------------------------------------- loading and scoring


def ckpt_key(name: str) -> tuple[int, int]:
    """base first, then ep<k>, then step<n>."""
    if name == "base":
        return 0, 0
    for prefix, rank in (("ep", 1), ("step", 2)):
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            return rank, int(name[len(prefix):])
    return 3, 0


def ckpt_steps(run: Path, names) -> dict[str, int | None]:
    """Optimizer steps of a run's checkpoints ``names``: base = 0, step<n> = n, the others (ep<k>) from the run's
    checkpoints.tsv (train/sft_lora.py: step, epoch, name, path per line); None when not there."""
    tsv = {}
    path = run / "checkpoints.tsv"
    if path.exists():
        for line in path.read_text().splitlines():
            f = line.split("\t")
            if len(f) >= 3 and f[0].isdigit():
                tsv[f[2]] = int(f[0])
    out = {}
    for name in names:
        if name == "base":
            out[name] = 0
        elif name.startswith("step") and name[4:].isdigit():
            out[name] = int(name[4:])
        else:
            out[name] = tsv.get(name)
    return out


def step_pairs(a: dict[str, int], b: dict[str, int]) -> list[tuple[str, str]]:
    """Checkpoints of two runs ({name: steps}) paired by optimizer steps: each of ``a`` with the checkpoint of ``b``
    nearest in steps, kept only when that one's nearest in ``a`` is it in turn (mutual nearest, so one-to-one and
    the same pairs with the runs swapped; ties go to the earlier checkpoint); in the order of ``a``'s steps."""
    if not a or not b:
        return []

    def nearest(s, other):
        return min(other, key=lambda n: (abs(other[n] - s), other[n]))

    pairs = []
    for name in sorted(a, key=a.get):
        m = nearest(a[name], b)
        if nearest(b[m], a) == name:
            pairs.append((name, m))
    return pairs


def load_gen(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def select_ids(val_ids, ids_from=None, limit: int = 0) -> set:
    """The val windows compared: the val ids of --data, only those in ``ids_from`` (--ids-from) if given, then the
    first ``limit`` of them (sorted; 0 = all)."""
    ids = sorted(i for i in val_ids if ids_from is None or i in ids_from)
    return set(ids[:limit] if limit else ids)


def score_gens(gens: list[dict], path: Path, data: dict, gold: dict, ids: set, baseline: bool,
               split: str = "val") -> list[dict]:
    """Rows as in scripts/21_eval_sft.py for the windows compared (``ids``); generations of other val (``split``)
    windows of --data (--ids-from, --limit) are skipped. Exits if an id is not a val id of --data or a window
    compared is missing."""
    rows, seen = [], defaultdict(int)
    for g in gens:
        rid = g["id"]
        if rid not in data:
            sys.exit(f"[22] {path}: id {rid} is not a {split} id of --data")
        if rid not in ids:
            continue
        r = data[rid]
        sample = int(g.get("sample", seen[rid]))
        seen[rid] += 1
        dec = ids_to_notes(g["gen_ids"], r["bpm"], r["n_bars"], require_eos=not baseline, keep_outside=not baseline)
        rows.append(score(dec, gold[rid], r["level"], id=rid, sample=sample, win_quant=r["win_quant"],
                          n_bars=r["n_bars"], n_notes=r["n_notes"], n_parts=len(r["programs"])))
    if set(seen) != ids:
        sys.exit(f"[22] {path} lacks {len(ids - set(seen))} of the {len(ids)} windows compared")
    return rows


def run_data_files(run: Path) -> list[str]:
    """The token files of a run's run_args.json "data": one (S1-S4), several (S5d), none (no run_args.json)."""
    p = run / "run_args.json"
    d = json.loads(p.read_text()).get("data") if p.exists() else None
    return list(d) if isinstance(d, list) else [d] if d else []


def file_level(name: str) -> str | None:
    """Level of a token file (its first row); None if the file is not here."""
    path = Path(name) if Path(name).is_absolute() else ROOT / name
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as fh:
        line = fh.readline()
    return json.loads(line)["level"] if line.strip() else None


def run_data_name(run: Path, default: Path, level: str | None = None) -> str:
    """The token file a run was trained on (run_args.json "data"); its generation files carry that file's tag. A run
    trained on several (S5d): the one with the tag of --data (``default``), else the only one of ``level``."""
    files = run_data_files(run)
    if len(files) <= 1:
        return files[0] if files else str(default)
    tag = sftdata.data_tag(default)
    same = [f for f in files if sftdata.data_tag(f) == tag]
    if same:
        return same[0]
    same = [f for f in files if level is not None and file_level(f) == level]
    if len(same) == 1:
        return same[0]
    sys.exit(f"[22] {run} was trained on {', '.join(files)}: none has the tag of {Path(default).name}"
             + (f" or is the only {level} file" if level else ""))


def check_same_targets(run: Path, name: str, data: dict, ids: set) -> None:
    """Exit unless the val rows of a run's own token file have the targets of --data (S3: mido vs bars text)."""
    path = Path(name) if Path(name).is_absolute() else ROOT / name
    if not path.exists():
        sys.exit(f"[22] {run} was trained on {name}, which is not here: its val targets cannot be checked")
    own = {r["id"]: r for r in sftdata.load_rows(path, split="val", ids=ids)}
    bad = [i for i in sorted(ids) if i not in own or own[i]["input_ids"][own[i]["n_prompt"]:]
           != data[i]["input_ids"][data[i]["n_prompt"]:] or (own[i]["bpm"], own[i]["n_bars"])
           != (data[i]["bpm"], data[i]["n_bars"])]
    if bad:
        sys.exit(f"[22] {run}: {len(bad)} val windows of {name} differ from --data in their target (first {bad[0]})")


def tsv_mismatches(path: Path, rows: list[dict]) -> int | None:
    """Rows that differ from 21_eval_sft.py's eval_<gen>.tsv (None if there is none)."""
    if not path.exists():
        return None
    ours = {(r["id"], int(r["sample"])): r for r in rows}
    bad = 0
    with path.open(encoding="utf-8") as fh:
        head = fh.readline().rstrip("\n").split("\t")
        for line in fh:
            t = dict(zip(head, line.rstrip("\n").split("\t")))
            r = ours.get((t["id"], int(t["sample"])))
            if r is None:
                continue  # a window not compared (--ids-from, --limit)
            if any(int(t[c]) != int(r[c]) for c in TSV_CHECK):
                bad += 1
    return bad


def val_losses(run: Path, tag: str | None = None) -> dict[float, tuple[float, int]]:
    """{epoch: (eval_token_loss, label tokens)} from train_log.jsonl (the last value of each epoch). ``tag``: a run
    trained on several token files (S5d) -- the val loss of the file with that tag (eval_<tag>_token_loss)."""
    lk, nk = ("eval_token_loss", "eval_label_tokens") if tag is None else (f"eval_{tag}_token_loss",
                                                                          f"eval_{tag}_label_tokens")
    out = {}
    p = run / "train_log.jsonl"
    if p.exists():
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if lk in r:
                out[round(float(r["epoch"]), 3)] = (float(r[lk]), int(r.get(nk) or 0))
    return out


def train_info(run: Path) -> dict:
    """GPUs, steps, and the train time and epochs of the attempts that finished: an attempt's ``train_runtime`` line
    (step, epoch) minus the checkpoint it resumed from (its "start" event); a killed attempt has no such line, so
    neither its time nor its epochs count (the next attempt redoes them from the last checkpoint)."""
    info = {"runtime": 0.0, "epochs": 0.0, "gpus": [], "steps": None, "args": {}}
    p = run / "train_log.jsonl"
    start_step = 0
    if p.exists():
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("event") == "start":
                g = (r.get("env") or {}).get("gpu")
                if g and g not in info["gpus"]:
                    info["gpus"].append(g)
                m = CKPT_RE.search(r.get("resume_from") or "")
                start_step = int(m[1]) if m else 0
            if "train_runtime" in r:
                info["runtime"] += float(r["train_runtime"])
                info["steps"] = r.get("step")
                step, epoch = int(r.get("step") or 0), float(r.get("epoch") or 0.0)
                if step > 0:
                    info["epochs"] += (step - start_step) * epoch / step  # steps per epoch = step / epoch
    if (run / "run_args.json").exists():
        info["args"] = json.loads((run / "run_args.json").read_text())
    return info


def train_rows(args: dict) -> tuple[int | None, int | None]:
    """(train rows, input tokens per epoch) of a run, recounted from its run_args.json with the filters of
    train/sft_lora.py (all its token files: S5d); (None, None) if a token file is not here."""
    files = args.get("data")
    files = files if isinstance(files, list) else [files] if files else []
    if not files or not all((ROOT / f).exists() for f in files):
        return None, None
    if args.get("ids_from") and not (ROOT / args["ids_from"]).exists():
        return None, None
    ids = sftdata.read_ids(ROOT / args["ids_from"]) if args.get("ids_from") else None
    n, tok = 0, 0
    for f in files:
        rows = sftdata.load_rows(ROOT / f, split="train", ids=ids, min_win_quant=args.get("min_win_quant"),
                                 limit=args.get("limit") or 0)
        n, tok = n + len(rows), tok + sum(len(r["input_ids"]) for r in rows)
    return n, tok


def run_val_ids(args: dict, name: str | None = None) -> set | None:
    """The val windows of a run's val loss, from its run_args.json as train/sft_lora.py picks them: the val rows of
    its token file, --ids-from applied (--min-win-quant and --limit filter train only); a run trained on several
    token files (S5d): the val rows of ``name``, the one compared. None if the token file or the id file is not here."""
    if not args.get("data"):
        return None
    data = name if isinstance(args["data"], list) else args["data"]
    if not data or not (ROOT / data).exists():
        return None
    if args.get("ids_from") and not (ROOT / args["ids_from"]).exists():
        return None
    ids = sftdata.read_ids(ROOT / args["ids_from"]) if args.get("ids_from") else None
    return {r["id"] for r in sftdata.load_rows(ROOT / data, split="val", ids=ids)}


def mean_ci(values, n_boot: int, seed: int, alpha: float = 0.05) -> tuple[float, float, float]:
    """(mean, CI low, CI high): percentile bootstrap of the mean, resampling the values (one per window)."""
    v = np.asarray(values, dtype=float)
    if not len(v):
        return float("nan"), float("nan"), float("nan")
    boots = v[np.random.default_rng(seed).integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(v.mean()), float(lo), float(hi)


def loss_rhythm(run: Path, period: int = RHYTHM_STEPS) -> dict | None:
    """The sawtooth of S1/S2's sorted batch order in train_log.jsonl. Each train-loss line holds the mean loss and
    the label tokens of the last ``every`` steps (--logging-steps; the extra step-1 line is dropped). Detrended loss
    = loss minus its centered moving average over ``period`` steps (that average cancels a ``period``-step cycle);
    its autocorrelation at a lag of ``period`` steps is ~0 without such a cycle (white noise: 0 +- 2/sqrt(lines))
    and clearly positive with one (S2 l1_full: 0.60). None if there are too few lines or ``period`` is not a
    multiple of ``every``."""
    p = run / "train_log.jsonl"
    if not p.exists():
        return None
    by_step = {}
    for line in p.open(encoding="utf-8"):
        r = json.loads(line)
        if "loss" in r and "label_tokens" in r and "event" not in r:
            by_step[int(r["step"])] = (float(r["loss"]), float(r["label_tokens"]))
    steps = sorted(by_step)
    gaps = [b - a for a, b in zip(steps, steps[1:])]
    if not gaps:
        return None
    every = max(set(gaps), key=gaps.count)
    steps = [s for s in steps if s % every == 0]
    lag = period // every
    if period % every or lag < 2 or len(steps) < 3 * lag:
        return None
    y = np.array([by_step[s][0] for s in steps])
    k = np.array([by_step[s][1] for s in steps])
    trend = np.convolve(y, np.ones(lag) / lag, mode="valid")  # trend[j] = mean of y[j : j + lag]
    res = y[lag // 2: lag // 2 + len(trend)] - trend
    res = res - res.mean()
    ac = float(np.sum(res[:-lag] * res[lag:]) / np.sum(res * res)) if np.sum(res * res) else float("nan")
    return {"every": every, "lines": len(steps), "tok_mean": float(k.mean()), "tok_cv": float(k.std() / k.mean()),
            "res_sd": float(res.std()), "autocorr": ac, "lag_lines": lag}


def gen_info(path: Path) -> dict:
    meta = path.parent / "gen_meta" / f"{path.stem}.json"
    if not meta.exists():
        return {}
    m = json.loads(meta.read_text())
    return {"seconds": (m.get("stats") or {}).get("seconds"), "gpu": (m.get("env") or {}).get("gpu"),
            "data": m.get("data"), "adapter": m.get("adapter")}


# --------------------------------------------------------------------------- .mid export


def raw_events(gen_ids) -> list[tuple[int, int, int, int]]:
    """(onset, duration in 10 ms, program, pitch) of the note triplets before the first EOS, REST dropped;
    malformed tokens skipped with the rule of ``relabel.sfteval.ids_to_notes``."""
    ids = [int(x) for x in gen_ids]
    if EOS in ids:
        ids = ids[:ids.index(EOS)]
    a = [x - LLAMA_VOCAB_SIZE for x in ids]
    is_t = [TIME_OFFSET <= x < DUR_OFFSET for x in a]
    is_d = [DUR_OFFSET <= x < NOTE_OFFSET for x in a]
    is_n = [NOTE_OFFSET <= x <= REST for x in a]
    out, i = [], 0
    while i < len(a):
        if i + 2 < len(a) and is_t[i] and is_d[i + 1] and is_n[i + 2]:
            if a[i + 2] != REST:
                program, pitch = divmod(a[i + 2] - NOTE_OFFSET, MAX_PITCH)
                out.append((a[i] - TIME_OFFSET, a[i + 1] - DUR_OFFSET, program, pitch))
            i += 3
        else:
            i += 1
    return out


def write_events_mid(path: Path, events, bpm, tpq: int = 480, velocity: int = 80) -> None:
    """One track at the window's tempo, 4/4; one channel per program (drums on channel 10). A note that starts
    while the same pitch of its program still sounds goes to an extra channel with that program: on one channel
    such notes are ambiguous (anticipation and most readers pair note-offs with note-ons first in, first out, which
    swaps the durations when the later note ends first; S3 l1_full_shuf had one; synths differ too). No channel
    left, or drums: the note stays on the program's first channel."""
    mid = mido.MidiFile(type=1, ticks_per_beat=tpq)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(float(bpm)), time=0))
    free = [c for c in range(16) if c != 9]
    chans: dict[int, list[int]] = {}

    def add_channel(program: int) -> int:
        c = 9 if program == DRUM_PROGRAM else (free.pop(0) if free else 15)
        chans.setdefault(program, []).append(c)
        if program != DRUM_PROGRAM:
            tr.append(mido.Message("program_change", channel=c, program=program, time=0))
        return c

    for _, _, program, _ in events:
        if program not in chans:
            add_channel(program)
    sounding: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)  # (channel, pitch) -> [(on, off)]
    msgs = []
    for t, d, program, pitch in events:
        on = round(t * float(bpm) * tpq / 6000)  # 10 ms -> beats at this BPM -> ticks
        off = max(round((t + d) * float(bpm) * tpq / 6000), on + 1)
        ok = [c for c in chans[program] if all(o2 <= on or off <= o1 for o1, o2 in sounding[c, pitch])]
        c = ok[0] if ok else chans[program][0] if program == DRUM_PROGRAM or not free else add_channel(program)
        sounding[c, pitch].append((on, off))
        msgs.append((on, 1, mido.Message("note_on", channel=c, note=pitch, velocity=velocity)))
        msgs.append((off, 0, mido.Message("note_off", channel=c, note=pitch, velocity=0)))
    now = 0
    for tick, _, msg in sorted(msgs, key=lambda m: (m[0], m[1])):
        tr.append(msg.copy(time=tick - now))
        now = tick
    tr.append(mido.MetaMessage("end_of_track", time=0))
    path.parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(path))


# --------------------------------------------------------------------------- formatting


def pct(x: float) -> str:
    return "n/a" if x != x else f"{100 * x:.1f}"


def with_ci(s: dict, c: dict, k: str) -> str:
    lo, hi = c[k]
    return f"{pct(s[k])} [{pct(lo)}–{pct(hi)}]"


def delta(d: dict, k: str) -> str:
    v, lo, hi = d[k]
    if v != v:
        return "n/a"
    star = " *" if lo > 0 or hi < 0 else ""
    return f"{100 * v:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]{star}"


def loss(v) -> str:
    return "–" if v is None else f"{v:.4f}"


def instrument_label(attrs: dict) -> str:
    """L1: the GM family of the part; MT: the number of parts and their GM names (data/out attrs)."""
    if "instruments" in attrs:
        return f"{len(attrs['instruments'])}: " + ", ".join(attrs["instruments"])
    return str(attrs.get("instrument", "?"))


def short_text(text: str, n: int) -> str:
    """``text`` cut to its first ``n`` characters (at a space when there is one late enough), with the length."""
    if len(text) <= n:
        return text
    cut = text[:n]
    if " " in cut[n // 2:]:
        cut = cut[:cut.rindex(" ")]
    return f"{cut} … ({len(text):,} characters)"


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="S2: compare SFT runs on one val set -> <run>/<out-name>")
    ap.add_argument("--data", required=True, help="data/sft/<name>.jsonl the runs were trained and scored on")
    ap.add_argument("--runs", nargs="+", required=True, help="runs/<run> directories (paired: first minus second)")
    ap.add_argument("--baseline-gen", default=None, help="glob of the zero-shot generation files (scored --baseline)")
    ap.add_argument("--texts", default=None, help="data/out jsonl with text and midi_path (default from --data)")
    ap.add_argument("--split-key", default="win_quant")
    ap.add_argument("--split-at", type=float, default=0.9, help="part A = split-key >= this; the rest = part B")
    ap.add_argument("--out-name", default="compare.md", help="file written into every run directory")
    ap.add_argument("--export-mid", type=int, default=0, help="N val windows exported as .mid per run")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ids-from", default=None, help="compare only these val windows (.jsonl 'id's or one id per "
                    "line, as train/sft_lora.py --ids-from): every run and the baseline")
    ap.add_argument("--limit", type=int, default=0, help="only the first N val ids (sorted, after --ids-from)")
    ap.add_argument("--pair-by", choices=("name", "steps"), default="name",
                    help="pair the first two runs' checkpoints by name (ep<k> with ep<k>) or by optimizer steps "
                         "(mutual nearest, from checkpoints.tsv: runs of different lengths)")
    ap.add_argument("--split", default="val", help="compare on these windows of --data (default val; S5a: test -- "
                                                   "generation files tagged with --data itself)")
    a = ap.parse_args(argv)
    t0 = time.time()
    data_path = Path(a.data)
    runs = [Path(r) for r in a.runs]
    tag = sftdata.data_tag(data_path)
    split = a.split

    data = {r["id"]: r for r in sftdata.load_rows(data_path, split=split)}
    if not data:
        sys.exit(f"[22] no {split} rows in {data_path}")
    levels = {r["level"] for r in data.values()}
    if len(levels) != 1:
        sys.exit(f"[22] {data_path} mixes levels {sorted(levels)}")
    level = levels.pop()
    keep = sftdata.read_ids(a.ids_from) if a.ids_from else None
    ids = select_ids(data, keep, a.limit)
    if not ids:
        sys.exit(f"[22] no {split} window of {data_path} is in {a.ids_from}")
    gold = {}
    for rid in sorted(ids):
        r = data[rid]
        gold[rid] = ids_to_notes(r["input_ids"][r["n_prompt"]:], r["bpm"], r["n_bars"])
        if not gold[rid].valid:
            sys.exit(f"[22] gold target of {rid} does not decode cleanly: {gold[rid].errors}")

    def in_a(rid: str) -> bool:
        v = data[rid].get(a.split_key)
        return v is not None and v >= a.split_at

    part_ids = {"all": ids, "A": {i for i in ids if in_a(i)}, "B": {i for i in ids if not in_a(i)}}
    part_label = {"all": f"all ({len(ids)})", "A": f"{a.split_key} ≥ {a.split_at:g} ({len(part_ids['A'])})",
                  "B": f"rest ({len(part_ids['B'])})"}
    parts_buckets = []  # MT: windows by number of parts (sfteval buckets, as in metrics.md)
    if level == "MT":
        by_parts = defaultdict(set)
        for rid in ids:
            by_parts[bucket("n_parts", len(data[rid]["programs"]))].add(rid)
        for b in BUCKET_ORDER["n_parts"]:
            if b in by_parts:
                parts_buckets.append(f"parts {b}")
                part_ids[f"parts {b}"] = by_parts[b]
                part_label[f"parts {b}"] = f"{b} parts ({len(by_parts[b])})"

    # models: (label, run index or None for the baseline, ckpt, mode) -> rows
    models: dict[tuple, dict] = {}
    report = []
    files = []
    for p in sorted(Path(x) for x in glob.glob(a.baseline_gen)) if a.baseline_gen else []:
        m = GEN_RE.match(p.name)
        if m:
            files.append(("baseline", None, m["name"], m["mode"], p))
    run_data = {i: run_data_name(run, data_path, level) for i, run in enumerate(runs)}
    several = {i: len(run_data_files(run)) > 1 for i, run in enumerate(runs)}  # S5d: trained on several token files
    for i, run in enumerate(runs):
        # val: generated from the run's own token file (its val rows); another split: from --data itself
        rtag = sftdata.data_tag(run_data[i]) if split == "val" else tag
        if rtag != tag:
            check_same_targets(run, run_data[i], data, ids)
        found = [(GEN_RE.match(p.name), p) for p in sorted(run.glob(f"gen_*_{rtag}_*.jsonl"))]
        found = [(m, p) for m, p in found if m and m["tag"] == rtag]
        if not found:
            sys.exit(f"[22] no gen_*_{rtag}_*.jsonl in {run}")
        files += [(run.name, i, m["name"], m["mode"], p) for m, p in found]
    tsv_bad = {}
    for label, ri, ck, mode, p in files:
        gens = load_gen(p)
        rows = score_gens(gens, p, data, gold, ids, baseline=ri is None, split=split)
        lens, eos = defaultdict(list), []
        for g in gens:
            if g["id"] in ids:
                lens[g["id"]].append(len(g["gen_ids"]))  # generated part, cut after the first EOS (included)
                eos.append(bool(g.get("eos")))
        models[(label, ri, ck, mode)] = {"rows": rows, "path": p, "gen": gen_info(p), "len": dict(lens),
                                         "eos": sum(eos) / len(eos)}
        bad = tsv_mismatches(p.parent / f"eval_{p.stem}.tsv", rows)
        if bad is not None:
            tsv_bad[str(p)] = bad
    ckpts = {i: sorted({ck for (_, ri, ck, _) in models if ri == i}, key=ckpt_key) for i in range(len(runs))}
    base_modes = sorted({mode for (_, ri, _, mode) in models if ri is None}, key=MODES.index)
    # the first two runs' checkpoints paired: by name (ep<k> with ep<k>) or by optimizer steps (--pair-by steps)
    ck_pairs, steps = [], {}
    if len(runs) >= 2:
        if a.pair_by == "steps":
            for i in (0, 1):
                steps[i] = ckpt_steps(runs[i], ckpts[i])
                missing = [ck for ck, s in steps[i].items() if s is None]
                if missing:
                    sys.exit(f"[22] --pair-by steps: no step count for {runs[i].name} {', '.join(missing)} "
                             f"(not in {runs[i] / 'checkpoints.tsv'})")
            ck_pairs = step_pairs(steps[0], steps[1])
        else:
            ck_pairs = [(ck, ck) for ck in ckpts[0] if ck in ckpts[1]]

    def pair_name(c0, c1) -> str:
        if a.pair_by == "steps":
            return f"{runs[0].name} {c0} ({steps[0][c0]:,} steps) − {runs[1].name} {c1} ({steps[1][c1]:,} steps)"
        return f"{runs[0].name} − {runs[1].name}, {c0}"

    def rows_of(key, part="all"):
        rows = models[key]["rows"]
        return rows if part == "all" else [r for r in rows if r["id"] in part_ids[part]]

    stats = {}
    for key in models:
        for part in part_ids:
            rs = rows_of(key, part)
            stats[key, part] = (summarize(rs), bootstrap_ci(rs, n_boot=a.n_boot, seed=a.seed))

    vl = {i: val_losses(run, sftdata.data_tag(run_data[i]) if several[i] else None) for i, run in enumerate(runs)}
    tinfo = {i: train_info(run) for i, run in enumerate(runs)}
    # a val loss counts only on the windows compared: the run's own val set (run_args.json) must be exactly `ids`
    # (unknown -- token file not here -- counts as the same, as before --ids-from existed)
    run_val = {i: run_val_ids(tinfo[i]["args"], run_data[i]) for i in range(len(runs))}
    same_val = {i: run_val[i] is None or run_val[i] == ids for i in range(len(runs))}
    # the original model's val loss on the prompts of --data (= the baseline's): step 0 of a run trained on --data,
    # preferably one whose val set is the windows compared
    own_tag = {i: sftdata.data_tag(run_data[i]) == tag for i in range(len(runs))}
    has0 = [i for i in vl if own_tag[i] and vl[i].get(0.0)]
    step0 = [(vl[i][0.0], i) for i in sorted(has0, key=lambda i: not same_val[i])]
    other0 = [(runs[i].name, Path(run_data[i]).name, vl[i][0.0][0], same_val[i])
              for i in vl if not own_tag[i] and vl[i].get(0.0)]

    def ck_loss(i, ck):
        if ck.startswith("ep") and ck[2:].isdigit():
            v = vl[i].get(round(float(ck[2:]), 3))
            return v[0] if v else None
        return None

    def loss_cell(v, i) -> str:
        """A val loss; † when run i's val set is not the windows compared."""
        return loss(v) + ("" if v is None or same_val[i] else " †")

    base_loss = loss_cell(step0[0][0][0], step0[0][1]) if step0 else loss(None)
    sec = iter(range(1, 100)).__next__  # section numbers (the by-parts section exists for MT only)

    model_order = [("baseline", None, "base")] if base_modes else []
    for i, run in enumerate(runs):
        model_order += [(run.name, i, ck) for ck in ckpts[i]]

    # ---------------------------------------------------------------- report
    names = " vs ".join(f"`{r.name}`" for r in runs)
    data_rel = data_path.resolve().relative_to(ROOT) if data_path.resolve().is_relative_to(ROOT) else data_path
    run_desc = []
    for i, run in enumerate(runs):
        args = tinfo[i]["args"]
        filt = ", ".join(x for x in (f"win_quant ≥ {args['min_win_quant']:g}" if args.get("min_win_quant") is not None
                                     else "", f"ids from {args['ids_from']}" if args.get("ids_from") else "") if x)
        if several[i]:
            own = (f"trained on {' + '.join(f'`{Path(f).name}`' for f in run_data_files(run))}, compared through "
                   f"`{Path(run_data[i]).name}`" + (" (same val targets, checked)" if split == "val"
                                                    and sftdata.data_tag(run_data[i]) != tag else "")
                   + (f"; passes of ≤ {args['micro_tokens']:,} tokens / {args['micro_labels']:,} label tokens"
                      if args.get("micro_tokens") else "") + "; ")
        elif split == "val":
            own = (f"data `{Path(run_data[i]).name}` (same val targets, checked); "
                   if sftdata.data_tag(run_data[i]) != tag else "")
        else:
            own = f"trained on `{Path(run_data[i]).name}`; "
        order = args.get("batch_order", "sorted") if args else "?"  # runs before --batch-order (S1/S2): sorted
        at = f"; checkpoints at steps {', '.join(f'{ck} {s:,}' for ck, s in steps[i].items())}" if i in steps else ""
        run_desc.append(f"`{run.name}` ({own}train filter: {filt or 'none'}; batch order {order}; "
                        f"trained on {', '.join(tinfo[i]['gpus']) or '?'}{at})")
    restricted = ""
    if keep is not None:
        restricted = (f" — only the {len(select_ids(data, keep)):,} of {len(data):,} {split} windows whose ids are in "
                      f"`{a.ids_from}` (`--ids-from`; the baseline and every run on these)")
    L = [f"# Comparison — {names}" + (" + zero-shot baseline" if base_modes else ""), "",
         f"Generated by `scripts/22_compare_sft.py` ({time.strftime('%Y-%m-%d')}). {split.capitalize()} windows of "
         f"`{data_rel}`"
         f"{restricted}: {part_label['all']}, split into {part_label['A']} and {part_label['B']}"
         f"{' (windows without ' + a.split_key + ' count as the rest)' if a.split_key == 'win_quant' else ''}"
         + (f"; by number of parts: {', '.join(part_label[p] for p in parts_buckets)}" if parts_buckets else "")
         + f". Runs: {'; '.join(run_desc)}." + (f" `--limit {a.limit}`." if a.limit else ""), "",
         "Scores are those of each run's `metrics.md` (same `relabel/sfteval` calls; baseline in `--baseline` mode: "
         "EOS not required, notes after the window dropped). Numbers in %; brackets: 95% bootstrap CI over windows "
         f"({a.n_boot:,} resamples, seed {a.seed}); Δ: paired difference in points (the same resampled windows on "
         "both sides), * = CI excludes 0. Samples: 4 per window (T 1.0, top-p 0.98); F1/exact are per sample, "
         "pass@4 = some sample valid and exact. "
         + ("Main result = last epoch (choosing the epoch on this val would be optimistic)." if split == "val" else
            f"Split `{split}` (`--split`): scored once, at the end; nothing is chosen on these windows. Generations "
            f"from `{data_path.name}` itself; val losses are each run's own (val windows, hence †)."), ""]

    # 1. per epoch
    L += [f"## {sec()}. Val loss and scores per epoch ("
          + (f"all {split} windows" if keep is None and not a.limit else "all windows compared") + ")", "",
          "| model | val loss | greedy F1 | greedy F1+dur | greedy exact | sample F1 | sample exact | pass@4 | "
          "valid greedy / sample |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, ri, ck in model_order:
        g, s = (label, ri, ck, "greedy"), (label, ri, ck, "sample")
        sg, cg = stats[g, "all"] if g in models else ({}, {})
        ss, cs = stats[s, "all"] if s in models else ({}, {})
        vloss = base_loss if ri is None else loss_cell(ck_loss(ri, ck), ri)
        name = "baseline (original)" if ri is None else f"{label} {ck}"
        L.append(f"| {name} | {vloss} | "
                 + (f"{with_ci(sg, cg, 'f1')} | {with_ci(sg, cg, 'f1_dur')} | {with_ci(sg, cg, 'exact')} | "
                    if sg else "– | – | – | ")
                 + (f"{with_ci(ss, cs, 'f1')} | {with_ci(ss, cs, 'exact')} | {with_ci(ss, cs, 'pass_any')} | "
                    if ss else "– | – | – | ")
                 + f"{pct(sg['valid']) if sg else '–'} / {pct(ss['valid']) if ss else '–'} |")
    labels_tok = sorted({v[1] for i in vl for v in vl[i].values()})
    differ = [i for i in range(len(runs)) if not same_val[i]]
    L += ["", f"Val loss = token mean over the val label tokens ({', '.join(f'{x:,}' for x in labels_tok)}; "
          "MIDI tokens incl. REST + EOS): "
          + ("the same windows and targets for every run" if not differ else
             "† = over the run's own val set, not the windows compared: "
             + ", ".join(f"`{runs[i].name}` {len(run_val[i]):,} windows" for i in differ))
          + f". Baseline row = the original model (step 0) on the prompts of `{data_path.name}`"
          + (f" (from `{runs[step0[0][1]].name}`)" if step0 else " (no run trained on it has a step-0 val loss)")
          + ("; on the prompts of other token files: "
             + ", ".join(f"`{n}` ({f}) {v:.4f}{'' if same else ' †'}" for n, f, v, same in other0)
             if other0 else "") + ".", ""]

    # 2. paired differences
    L += [f"## {sec()}. Paired differences", ""]
    if steps:
        batch = [int(tinfo[i]["args"].get("batch") or 64) for i in (0, 1)]
        total = [tinfo[i]["steps"] for i in (0, 1)]
        L += [f"Checkpoints paired by optimizer steps (`--pair-by steps`): each checkpoint of `{runs[0].name}` with "
              f"the checkpoint of `{runs[1].name}` nearest in steps, kept when that one's nearest in "
              f"`{runs[0].name}` is it in turn: "
              + "; ".join(f"{c0} ({steps[0][c0]:,}) with {c1} ({steps[1][c1]:,})" for c0, c1 in ck_pairs)
              + f". Batch {batch[0]} / {batch[1]} rows per step. Each run's learning rate follows its own cosine "
              f"schedule over its own total steps ({' / '.join('?' if t is None else f'{t:,}' for t in total)}).",
              ""]
    L += ["| comparison | windows | mode | ΔF1 | ΔF1+dur | Δexact | Δpass@4 |", "|---|---|---|---:|---:|---:|---:|"]
    pairs = []
    for c0, c1 in ck_pairs:
        for part in ("all", "A", "B"):
            for mode in MODES:
                ka, kb = (runs[0].name, 0, c0, mode), (runs[1].name, 1, c1, mode)
                if ka in models and kb in models:
                    pairs.append((pair_name(c0, c1), part, mode, ka, kb))
    for i, run in enumerate(runs):
        if ckpts[i] and base_modes:
            ck = ckpts[i][-1]
            for mode in base_modes:
                ka, kb = (run.name, i, ck, mode), ("baseline", None, "base", mode)
                if ka in models:
                    pairs.append((f"{run.name} {ck} − baseline", "all", mode, ka, kb))
    diffs = {}
    for name, part, mode, ka, kb in pairs:
        d = bootstrap_diff(rows_of(ka, part), rows_of(kb, part), n_boot=a.n_boot, seed=a.seed)
        diffs[name, part, mode] = d
        L.append(f"| {name} | {part_label[part]} | {mode} | {delta(d, 'f1')} | {delta(d, 'f1_dur')} | "
                 f"{delta(d, 'exact')} | {delta(d, 'pass_any') if mode == 'sample' else '–'} |")

    # 3. by part
    L += ["", f"## {sec()}. By {a.split_key}: {part_label['A']} vs {part_label['B']}", "",
          "| model | mode | windows | valid | F1 | F1+dur | exact | pass@4 |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for label, ri, ck in model_order:
        for mode in MODES:
            key = (label, ri, ck, mode)
            if key not in models:
                continue
            for part in ("A", "B"):
                s, c = stats[key, part]
                L.append(f"| {'baseline' if ri is None else f'{label} {ck}'} | {mode} | {part_label[part]} | "
                         f"{pct(s['valid'])} | {with_ci(s, c, 'f1')} | {with_ci(s, c, 'f1_dur')} | "
                         f"{with_ci(s, c, 'exact')} | {with_ci(s, c, 'pass_any') if mode == 'sample' else '–'} |")

    # MT: by number of parts (the last checkpoint of each run; the first two runs paired)
    parts_diffs = {}
    if parts_buckets:
        L += ["", f"## {sec()}. By number of parts (MT; baseline and the last checkpoint of each run)", "",
              "Parts = the window's non-drum programs (its prompt lists them); buckets as in `metrics.md`.", "",
              "| model | mode | windows | valid | F1 | F1+dur | exact | pass@4 |", "|---|---|---|---:|---:|---:|---:|---:|"]
        for label, ri, ck in model_order:
            if ri is not None and ck != ckpts[ri][-1]:
                continue
            for mode in MODES:
                key = (label, ri, ck, mode)
                if key not in models:
                    continue
                for part in parts_buckets:
                    s, c = stats[key, part]
                    L.append(f"| {'baseline' if ri is None else f'{label} {ck}'} | {mode} | {part_label[part]} | "
                             f"{pct(s['valid'])} | {with_ci(s, c, 'f1')} | {with_ci(s, c, 'f1_dur')} | "
                             f"{with_ci(s, c, 'exact')} | "
                             f"{with_ci(s, c, 'pass_any') if mode == 'sample' else '–'} |")
        if ck_pairs:
            c0, c1 = ck_pairs[-1]
            which = (f"`{runs[0].name}` {c0} − `{runs[1].name}` {c1}, paired by steps" if steps
                     else f"`{runs[0].name}` − `{runs[1].name}`, {c0}")
            L += ["", f"Paired differences by number of parts ({which}):", "",
                  "| parts | mode | ΔF1 | ΔF1+dur | Δexact | Δpass@4 |", "|---|---|---:|---:|---:|---:|"]
            for part in parts_buckets:
                for mode in MODES:
                    ka, kb = (runs[0].name, 0, c0, mode), (runs[1].name, 1, c1, mode)
                    if ka in models and kb in models:
                        d = parts_diffs[part, mode] = bootstrap_diff(rows_of(ka, part), rows_of(kb, part),
                                                                     n_boot=a.n_boot, seed=a.seed)
                        L.append(f"| {part_label[part]} | {mode} | {delta(d, 'f1')} | {delta(d, 'f1_dur')} | "
                                 f"{delta(d, 'exact')} | {delta(d, 'pass_any') if mode == 'sample' else '–'} |")

    # 4. error types
    L += ["", f"## {sec()}. Error types (greedy; notes summed over the {split} windows)", "",
          "| model | gold | predicted | onset shifted | wrong pitch (octave) | wrong instrument | missing | extra | "
          "right note, wrong duration | structural problems (generations) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for label, ri, ck in model_order:
        key = (label, ri, ck, "greedy")
        if key not in models:
            continue
        rs = models[key]["rows"]
        e = error_summary(rs)
        nt = e["notes"]
        st = ", ".join(f"{k} {v}" for k, v in e["structural"].items()) or "none"
        L.append(f"| {'baseline' if ri is None else f'{label} {ck}'} | {sum(r['n_gold'] for r in rs):,} | "
                 f"{sum(r['n_pred'] for r in rs):,} | {nt['onset_shift']:,} | "
                 f"{nt['pitch_octave'] + nt['pitch_other']:,} ({nt['pitch_octave']:,}) | {nt['wrong_inst']:,} | "
                 f"{nt['missing']:,} | {nt['extra']:,} | {nt['dur_wrong']:,} | {st} |")

    # validity in detail: share of generations with each structural problem
    L += ["", f"## {sec()}. Validity: generations with each structural problem (% of generations)", "",
          "Valid = complete (time, duration, note) triplets, time never going back, EOS at the end and every onset "
          "inside the window. A generation can have several problems. The baseline is scored in `--baseline` mode "
          "(no EOS needed, notes after the window dropped), so it has neither of the first two. Notes outside = "
          "predicted notes whose snapped onset is outside the window (they also count as extra notes).", "",
          "| model | mode | generations | valid | " + " | ".join(lab for _, lab in STRUCTURAL)
          + " | notes outside |", "|---|---|---:|---:|" + "---:|" * (len(STRUCTURAL) + 1)]
    for label, ri, ck in model_order:
        for mode in MODES:
            key = (label, ri, ck, mode)
            if key not in models:
                continue
            rs = models[key]["rows"]
            st = error_summary(rs)["structural"]
            outside = sum(int(r["errors"].get("onset_outside", 0)) for r in rs)
            L.append(f"| {'baseline' if ri is None else f'{label} {ck}'} | {mode} | {len(rs):,} | "
                     f"{pct(stats[key, 'all'][0]['valid'])} | "
                     + " | ".join(pct(st.get(k, 0) / len(rs)) for k, _ in STRUCTURAL) + f" | {outside:,} |")

    # 5. generation length
    gold_len = {rid: len(data[rid]["input_ids"]) - data[rid]["n_prompt"] for rid in ids}
    gl = list(gold_len.values())
    L += ["", f"## {sec()}. Generation length (generated ids per window, EOS included)", "",
          f"Gold answer: mean {np.mean(gl):.1f}, median {np.median(gl):g} ids (MIDI tokens incl. REST + EOS). "
          "Δ = mean over windows of generated − gold ids (the 4 samples of a window averaged first), 95% bootstrap CI "
          "over windows, * = CI excludes 0.", "",
          "| model | greedy mean / median | greedy Δ | sample mean / median | sample Δ | EOS greedy / sample |",
          "|---|---:|---:|---:|---:|---:|"]
    glen = {}
    for label, ri, ck in model_order:
        cells, eos = [], []
        for mode in MODES:
            key = (label, ri, ck, mode)
            if key not in models:
                cells += ["–", "–"]
                eos.append("–")
                continue
            lens = models[key]["len"]
            flat = [n for rid in sorted(lens) for n in lens[rid]]
            d = mean_ci([sum(lens[r]) / len(lens[r]) - gold_len[r] for r in sorted(lens)], a.n_boot, a.seed)
            glen[key] = (float(np.mean(flat)), d)
            star = " *" if d[1] > 0 or d[2] < 0 else ""
            cells += [f"{np.mean(flat):.1f} / {np.median(flat):g}", f"{d[0]:+.1f} [{d[1]:+.1f}, {d[2]:+.1f}]{star}"]
            eos.append(pct(models[key]["eos"]))
        L.append(f"| {'baseline (original)' if ri is None else f'{label} {ck}'} | " + " | ".join(cells)
                 + f" | {' / '.join(eos)} |")

    # 6. cost and the train-loss rhythm
    L += ["", f"## {sec()}. Training and generation", "",
          "| run | train rows / steps | tokens / epoch | GPU (train) | train time | time / epoch | tokens/s | "
          "generation time (all files) | GPU (generation) |", "|---|---|---:|---|---:|---:|---:|---:|---|"]
    per_epoch, n_train = {}, {}
    for i, run in enumerate(runs):
        ti = tinfo[i]
        n_rows, n_tok = n_train[i] = train_rows(ti["args"])
        per_epoch[i] = ti["runtime"] / ti["epochs"] if ti["epochs"] else None
        tps = n_tok * ti["epochs"] / ti["runtime"] if n_tok and ti["runtime"] else None
        gens = [models[k]["gen"] for k in models if k[1] == i]
        secs = sum(g.get("seconds") or 0 for g in gens)
        ggpu = sorted({g.get("gpu") for g in gens if g.get("gpu")})
        L.append(f"| `{run.name}` | {'?' if n_rows is None else f'{n_rows:,}'} / "
                 f"{ti['steps'] if ti['steps'] is not None else '?'} | "
                 f"{'?' if n_tok is None else f'{n_tok / 1e6:.2f}M'} | {', '.join(ti['gpus']) or '?'} | "
                 f"{ti['runtime'] / 60:.1f} min | {'?' if per_epoch[i] is None else f'{per_epoch[i] / 60:.1f} min'} | "
                 f"{'?' if tps is None else f'{tps:,.0f}'} | {secs / 60:.1f} min | {', '.join(ggpu) or '?'} |")
    L += ["", "Train time = the Trainer's `train_runtime` summed over the attempts that finished (val loss and "
          "checkpoint saving included); time / epoch = that ÷ the epochs those attempts trained; tokens = input "
          "tokens (prompt + answer, no padding) of the train rows; tokens/s = tokens × epochs ÷ train time. Times "
          "compare only on the same GPU model. Generation time = `gen_meta` seconds (model loading excluded).", "",
          f"Train-loss rhythm (`train_log.jsonl`: one line per N steps, the mean loss and the label tokens of those "
          "steps). The sorted order of S1/S2 ran every cycle (transformers' megabatch: min(50, train rows ÷ 4 "
          "batches) steps) from the longest batches to the shortest: the label tokens per line swing (CV) and the "
          f"loss jumps with them, a sawtooth. Rhythm = autocorrelation at a lag of {RHYTHM_STEPS} steps of the loss "
          f"minus its centered {RHYTHM_STEPS}-step moving average: ~0 without a {RHYTHM_STEPS}-step cycle "
          "(± 2/√lines), clearly positive with one.", "",
          "| run | batch order (cycle) | log lines (every N steps) | label tokens per line: mean / CV | "
          f"detrended loss SD | rhythm (lag {RHYTHM_STEPS} steps) |", "|---|---|---:|---:|---:|---:|"]
    rhythm = {}
    for i, run in enumerate(runs):
        rh = rhythm[i] = loss_rhythm(run)
        args = tinfo[i]["args"]
        order = args.get("batch_order", "sorted") if args else "?"
        if order == "sorted" and n_train[i][0]:
            order += f" ({max(1, min(n_train[i][0] // (4 * int(args.get('batch') or 64)), 50))} steps)"
        L.append(f"| `{run.name}` | {order} | " + (
            f"{rh['lines']} ({rh['every']}) | {rh['tok_mean']:,.0f} / {rh['tok_cv']:.2f} | {rh['res_sd']:.3f} | "
            f"{rh['autocorr']:+.2f} |" if rh else "– | – | – | – |"))
    L.append("")

    # 6. export
    exported = []
    if a.export_mid and runs:
        texts_path = Path(a.texts) if a.texts else ROOT / "data" / "out" / (data_path.stem.removesuffix("_rest") + ".jsonl")
        texts = {}
        with texts_path.open(encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                if r["id"] in ids:
                    texts[r["id"]] = r
        rng = random.Random(a.seed)
        n_a = a.export_mid // 2
        pick = sorted(rng.sample(sorted(part_ids["A"]), min(n_a, len(part_ids["A"])))
                      + rng.sample(sorted(part_ids["B"]), min(a.export_mid - n_a, len(part_ids["B"]))))
        checks = [0, 0]
        for i, run in enumerate(runs):
            ck = ckpts[i][-1]
            key = (run.name, i, ck, "greedy")
            if key not in models:
                continue
            gens = {g["id"]: g for g in load_gen(models[key]["path"])}
            rows = {r["id"]: r for r in models[key]["rows"]}
            out_dir = run / "samples_mid"
            for rid in pick:
                r = data[rid]
                path = out_dir / f"{rid}_{ck}_greedy.mid"
                write_events_mid(path, raw_events(gens[rid]["gen_ids"]), r["bpm"])
                shutil.copyfile(ROOT / texts[rid]["midi_path"], out_dir / f"{rid}_gold.mid")
                want = ids_to_notes(gens[rid]["gen_ids"], r["bpm"], r["n_bars"], require_eos=False).notes
                back = ids_to_notes(midi_ids(path), r["bpm"], r["n_bars"], require_eos=False).notes
                checks[0] += 1
                checks[1] += back == want
                exported.append((rid, i, ck, rows[rid], path))
        L += [f"## {sec()}. Exported generations (greedy, last checkpoint)", "",
              f"{len(pick)} {split} windows (seed {a.seed}): {n_a} with {a.split_key} ≥ {a.split_at:g}, "
              f"{len(pick) - n_a} from the rest. "
              f"Files in `<run>/samples_mid/`: `<id>_<ckpt>_greedy.mid` (the generation at the window's BPM, tpq 480, "
              "unquantized 10 ms timing, REST dropped, notes after the window kept; a note overlapping the same pitch "
              "of its instrument on an extra channel) and `<id>_gold.mid` (copy of the gold window). Read back "
              f"through anticipation, {checks[1]}/{checks[0]} exported files decode to the same window notes as the "
              "generation.", "",
              "| id | win_quant | bars | notes | BPM | " + ("parts" if level == "MT" else "instrument") + " | "
              + " | ".join(f"{run.name} {ckpts[i][-1]} F1 / exact" for i, run in enumerate(runs)) + " |",
              "|---|---:|---:|---:|---:|---|" + "---:|" * len(runs)]
        for rid in pick:
            r, t = data[rid], texts[rid]
            cells = []
            for i in range(len(runs)):
                hit = [e for e in exported if e[0] == rid and e[1] == i]
                cells.append(f"{pct(hit[0][3]['f1'])} / {'yes' if hit[0][3]['exact'] else 'no'}" if hit else "–")
            wq = r["win_quant"]
            L.append(f"| `{rid}` | {'n/a' if wq is None else f'{wq:.3f}'} | {r['n_bars']} | {r['n_notes']} | "
                     f"{r['bpm']:g} | {instrument_label(t['attrs'])} | " + " | ".join(cells) + " |")
        if level == "MT":
            L += ["", f"Prompts (bars texts of `{texts_path.name}`, cut to {MT_PROMPT_CHARS} characters):", ""]
            L += [f"- `{rid}`: {short_text(texts[rid]['text'], MT_PROMPT_CHARS)}" for rid in pick] + [""]
        else:
            L += ["", "Prompts:", ""] + [f"- `{rid}`: {texts[rid]['text']}" for rid in pick] + [""]

    if tsv_bad:
        n_bad = sum(tsv_bad.values())
        L += [f"Check: re-scored rows vs the runs' `eval_*.tsv` (21_eval_sft.py): {n_bad} differing rows in "
              f"{len(tsv_bad)} files.", ""]
    text = "\n".join(L)
    for run in runs:
        (run / a.out_name).write_text(text, encoding="utf-8")

    # ---------------------------------------------------------------- terminal summary (<= 30 lines)
    print(f"[22] {part_label['all']} {split} windows: {part_label['A']}, {part_label['B']}; "
          + "; ".join(f"{run.name}: {', '.join(ckpts[i])}" for i, run in enumerate(runs))
          + (f"; baseline: {', '.join(base_modes)}" if base_modes else ""))
    for label, ri, ck in model_order:
        if ri is not None and ck != ckpts[ri][-1]:
            continue
        g, s = (label, ri, ck, "greedy"), (label, ri, ck, "sample")
        parts = []
        if g in models:
            sg, cg = stats[g, "all"]
            parts.append(f"greedy F1 {with_ci(sg, cg, 'f1')}, exact {pct(sg['exact'])}")
        if s in models:
            ss, cs = stats[s, "all"]
            parts.append(f"sample F1 {pct(ss['f1'])}, pass@4 {pct(ss['pass_any'])}")
        vloss = base_loss if ri is None else loss_cell(ck_loss(ri, ck), ri)
        print(f"[22] {'baseline' if ri is None else f'{label} {ck}'}: val loss {vloss}; " + "; ".join(parts))
    last = pair_name(*ck_pairs[-1]) if ck_pairs else None
    for (name, part, mode), d in diffs.items():
        if name == last and mode == "greedy":
            print(f"[22] {name} greedy, {part_label[part]}: ΔF1 {delta(d, 'f1')}, Δexact {delta(d, 'exact')}")
    if parts_diffs:
        print("[22] greedy ΔF1 by parts: " + "; ".join(f"{part_label[p]} {delta(d, 'f1')}"
                                                       for (p, mode), d in parts_diffs.items() if mode == "greedy"))
    for i, run in enumerate(runs):
        lens = ", ".join(f"{ck} {glen[run.name, i, ck, 'greedy'][0]:.1f}" for ck in ckpts[i]
                         if (run.name, i, ck, "greedy") in glen)
        rh = rhythm[i]
        print(f"[22] {run.name}: {'?' if per_epoch[i] is None else f'{per_epoch[i] / 60:.1f}'} min/epoch "
              f"({', '.join(tinfo[i]['gpus']) or '?'}); greedy length {lens} (gold {np.mean(gl):.1f}); "
              + (f"label tokens/line CV {rh['tok_cv']:.2f}, rhythm {rh['autocorr']:+.2f}" if rh else "no rhythm"))
    if tsv_bad:
        print(f"[22] check vs eval_*.tsv: {sum(tsv_bad.values())} differing rows in {len(tsv_bad)} files")
    if exported:
        print(f"[22] exported {len(exported)} .mid ({checks[1]}/{checks[0]} decode back to the generation's notes) "
              f"-> {', '.join(str(r / 'samples_mid') for r in runs)}")
    print(f"[22] wrote {', '.join(str(r / a.out_name) for r in runs)} in {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
