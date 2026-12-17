#!/usr/bin/env python
"""S1: LoRA SFT of MIDI-LLM on a data/sft token file (PLAN.md section 1 "SFT 规范"; task card S1). S5d: several
token files trained together (L1 + MT + replay), each optimizer step cut into forward passes by its own rows' lengths.

Runs on an OSCAR GPU node in the training environment (requirements-train.txt). ``--dry-run`` runs anywhere
(midi-data env, no torch): data, filters, labels, the first batch and the step counts only, nothing written.

Defaults = PLAN "训练默认": LoRA r 64 / alpha 128 / dropout 0.05 on q,k,v,o,gate,up,down (embeddings and lm_head
frozen), lr 2e-4 cosine with 3% warmup, 3 epochs, effective batch 64 sequences (micro-batch x gradient
accumulation; micro-batch 16 for L1 bars, 4 for MT and the mido texts), bf16, gradient checkpointing, SDPA,
seed 0, length-grouped batches; pad 128009 with labels -100 (relabel/sftdata.py).

Loss: only the label positions (MIDI tokens + EOS, ~20% of a sequence) go through lm_head, so the 183K-wide
logits of the prompt are never built (a 2,048-token sequence would need ~1.5 GB of fp32 logits). Same value as
the model's own loss: checked on two training examples at start-up (exit if they differ by > 0.5%);
``--full-logits`` trains with the model's own loss instead.
Val loss: ``eval_token_loss`` = mean over all val label tokens, val batches in file order; at step 0 (fresh start
only: the original model, LoRA B = 0) and at the end of every epoch.

Batches (``--batch-order shuffled``, the default since the S2 review): each step's 64 rows have similar lengths
(megabatches of 50 x 64 shuffled rows sorted by length, as in transformers' ``group_by_length``: ~2% padding), and
the steps come in random order (``sftdata.shuffled_length_batches``; the longest batch first, the short one last).
The order is a function of (seed, epoch), so a job resumed in the middle of an epoch skips exactly the batches the
killed job had trained on. ``--batch-order sorted`` = S1/S2 runs: transformers' order, every 50 steps from the
longest batches to the shortest; it pulled the model towards the current length (S2: loss 2.24 on the longest
batches of steps 51-60 vs 1.38 at steps 1-10) and ended every epoch on the shortest rows. Either way the train loss
jumps with batch length: train_log.jsonl has ``label_tokens`` per log line; compare val losses.

Several token files (S5d): ``--data a.jsonl,b.jsonl,c.jsonl`` (or as separate arguments). Every file holds one
level (L1, MT, REPLAY: the S5c replay rows end without EOS); their train rows are batched together as above, so
rows of different files meet in one step only when their lengths are similar. The val loss is reported per file:
``eval_<tag>_token_loss`` and ``eval_<tag>_label_tokens`` in train_log.jsonl (tag = ``sftdata.data_tag``: l1v0rest,
mtv0rest, replayr10), at step 0 and at the end of every epoch; run_args.json "data" is the list of files.
--min-win-quant and --ids-from work with one file only; --limit keeps the first N train rows of every file.

Passes (``--micro-tokens``; the default with several files): the fixed micro-batch is sized for the longest row of
the whole data (2,048 -> 4 rows), so short L1 rows also go 4 at a time, and 4 replay rows put ~7,900 label positions
through the 183K-wide lm_head at once (~17 GB for the logits and their gradient, more than a 24 GB card has left).
With --micro-tokens every optimizer step is still one batch of --batch rows (the same rows, in the same order), and
each step is cut into forward passes by its own rows' lengths (``sftdata.passes``): at most --micro-tokens tokens
(rows x padded length) and --micro-labels label tokens per pass. Each pass adds its summed loss divided by the label
tokens of the whole step, as transformers' gradient accumulation does, so a step's loss and gradient stay the mean
over all its label tokens however it is cut. Val loss in this mode: the same passes over each val file (its longest
rows first; a sum, so the order does not matter). One file without --micro-tokens: the fixed micro-batch, exactly as
before (S1-S4). train_log lines of this mode also have ``input_tokens`` and ``seconds`` (wall time since the
previous line, val time excluded); an "end" event has the attempt's time and peak GPU memory.

Outputs
  <out-dir> (default $CKPT_ROOT/<run name>, OSCAR scratch): Trainer checkpoints ``checkpoint-<step>/`` at the end
      of every epoch (LoRA adapter ~180 MB in fp32, optimizer state, trainer_state.json), and every
      ``--save-every`` steps.
  runs/<run>/: run_args.json, env.json, train_log.jsonl (start events + every Trainer log line), checkpoints.tsv
      (step, epoch, label, path of every save), train_summary.md.
Resuming: submit the same command again. Training continues from the newest complete checkpoint in <out-dir>
(one left half-written by a killed job is skipped); the arguments must match run_args.json except
--run/--out-dir/--logging-steps/--save-every/--stop-after/--no-eval.

Usage (from the repo root):
  python train/sft_lora.py --data data/sft/l1_v0.jsonl --run runs/l1_full
  python train/sft_lora.py --data data/sft/l1_v0.jsonl --run runs/l1_q90 --min-win-quant 0.9
  python train/sft_lora.py --data data/sft/mt_v0.jsonl --run runs/mt_shared --ids-from data/sft/mt_mido_v0.jsonl
  python train/sft_lora.py --data data/sft/l1_v0.jsonl --run runs/x --max-steps 20 --logging-steps 1   # smoke
  python train/sft_lora.py --data data/sft/l1_v0.jsonl --run runs/x --dry-run                         # Mac
  python train/sft_lora.py --data data/sft/l1_v0_rest.jsonl,data/sft/mt_v0_rest.jsonl,data/sft/replay_r10.jsonl \\
      --run runs/sft_v0_r10                                                                            # S5d
Filters: --min-win-quant applies to train only (val stays complete: PLAN S2 scores both runs on all 279);
--ids-from applies to train and val (PLAN S4 shared ids); --limit N keeps the first N train rows (dev).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relabel import sftdata  # noqa: E402
from relabel.sftfmt import IGNORE_INDEX, PAD  # noqa: E402

MODEL_ID = "slseanwu/MIDI-LLM_Llama-3.2-1B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
RESUME_FREE = {"run", "out_dir", "logging_steps", "save_every", "stop_after", "no_eval", "dry_run"}
CKPT_FILES = ("adapter_model.safetensors", "optimizer.pt", "trainer_state.json")  # trainer_state.json is written last
PARITY_RTOL = 5e-3
MICRO_TOKENS = 10_000  # passes (S5d): tokens per forward pass, the budget of the fixed micro-batch rule
MICRO_LABELS = 4_096  # label positions per pass: ~2.2 MB each through lm_head (logits, fp32 copy, gradient) -> ~9 GB
PASS_KEYS = ("micro_tokens", "micro_labels")  # recorded in run_args.json only when used (one file: as before)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="S1: LoRA SFT of MIDI-LLM (PLAN.md SFT 规范)")
    ap.add_argument("--data", required=True, nargs="+",
                    help="data/sft/<name>.jsonl; several files (S5d) as separate arguments or comma-separated")
    ap.add_argument("--run", required=True, help="runs/<run>: logs and summaries (small; rsync back to the Mac)")
    ap.add_argument("--out-dir", default=None, help="checkpoints; default $CKPT_ROOT/<run name> (OSCAR scratch)")
    ap.add_argument("--model", default=MODEL_ID, help="HF id (cached) or local directory")
    ap.add_argument("--min-win-quant", type=float, default=None, help="train rows with win_quant >= x (val stays complete)")
    ap.add_argument("--ids-from", default=None, help="keep only these ids, train and val (.jsonl 'id's or one id per line)")
    ap.add_argument("--limit", type=int, default=0, help="first N train rows after filtering (dev)")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (smoke test); overrides --epochs")
    ap.add_argument("--batch", type=int, default=64, help="effective batch in sequences = micro-batch x accumulation")
    ap.add_argument("--micro-batch", type=int, default=0, help="sequences per forward pass (0: largest power of 2 "
                    "<= 16 with micro x longest sequence <= 10,000 tokens -> L1 bars 16, MT / mido 4)")
    ap.add_argument("--micro-tokens", type=int, default=None,
                    help=f"cut every step into passes by its rows' lengths, at most this many tokens per pass "
                         f"(default {MICRO_TOKENS:,} with several --data files; one file: fixed micro-batch)")
    ap.add_argument("--micro-labels", type=int, default=None,
                    help=f"with --micro-tokens: at most this many label tokens per pass (default {MICRO_LABELS:,})")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--lora-r", type=int, default=64)
    ap.add_argument("--lora-alpha", type=int, default=128)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-order", choices=("shuffled", "sorted"), default="shuffled",
                    help="steps of similar-length rows in random order (default) or, as in S1/S2, transformers' "
                         "length grouping that runs every 50 steps from the longest batches to the shortest")
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=0, help="also save every N steps (epoch ends are always saved)")
    ap.add_argument("--stop-after", type=int, default=0, help="test: save and stop after N steps, like a killed job")
    ap.add_argument("--no-eval", action="store_true", help="no val loss at the end of each epoch")
    ap.add_argument("--full-logits", action="store_true", help="the model's own loss (logits at every position)")
    ap.add_argument("--dry-run", action="store_true", help="no torch: data, labels, first batch, step counts")
    a = ap.parse_args(argv)
    files = [f for d in a.data for f in d.split(",") if f]
    if not files or len(set(files)) != len(files):
        ap.error(f"--data needs distinct files: {files}")
    a.data = files[0] if len(files) == 1 else files  # one file: a string in run_args.json, as before
    if a.micro_tokens is None and len(files) > 1:
        a.micro_tokens = MICRO_TOKENS
    if a.micro_tokens is not None:
        if a.micro_batch:
            ap.error("--micro-batch is the fixed micro-batch; --micro-tokens (default with several files) cuts each "
                     "step into passes by length")
        if a.micro_labels is None:
            a.micro_labels = MICRO_LABELS
        if a.micro_tokens < 1 or a.micro_labels < 1:
            ap.error("--micro-tokens and --micro-labels must be >= 1")
    elif a.micro_labels is not None:
        ap.error("--micro-labels needs --micro-tokens")
    return a


def data_files(a: argparse.Namespace) -> list[str]:
    return list(a.data) if isinstance(a.data, (list, tuple)) else [a.data]


def run_args(a: argparse.Namespace) -> dict:
    """run_args.json: every argument; the pass budgets only when they are used, so a one-file run without them
    writes the same file as before S5d."""
    return {k: v for k, v in vars(a).items() if not (k in PASS_KEYS and v is None)}


def _q(xs: list[int], q: float) -> int:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def val_keys(tag: str | None) -> tuple[str, str]:
    """train_log keys of a val loss: one file -> eval_token_loss / eval_label_tokens (as before); several files ->
    eval_<tag>_token_loss / eval_<tag>_label_tokens."""
    return ("eval_token_loss", "eval_label_tokens") if tag is None else (f"eval_{tag}_token_loss",
                                                                        f"eval_{tag}_label_tokens")


def pass_stats(lens: list[int], labs: list[int], levels: list[str], batches: list[list[int]], max_tokens: int,
               max_labels: int) -> dict:
    """The passes of every step (``sftdata.passes`` over each batch's rows in batch order) and checks: every step cut
    into consecutive passes that cover it, each pass within both budgets unless it is a single row, its width =
    the padded length of its longest row. Counts and extremes for the dry run and the summary."""
    n_pass, n_bad, pad, toks, most, rows_by = 0, 0, 0, 0, 0, {}
    worst_tok, worst_lab, per_step = 0, 0, []
    for b in batches:
        ps = sftdata.passes([lens[i] for i in b], [labs[i] for i in b], max_tokens, max_labels)
        cover = [k for lo, hi, _ in ps for k in range(lo, hi)]
        if cover != list(range(len(b))):
            n_bad += 1
        for lo, hi, w in ps:
            rows = b[lo:hi]
            t, lab = (hi - lo) * w, sum(labs[i] for i in rows)
            if w != sftdata.padded_width(max(lens[i] for i in rows)) or (hi - lo > 1 and (t > max_tokens or lab > max_labels)):
                n_bad += 1
            pad += t - sum(lens[i] for i in rows)
            toks += sum(lens[i] for i in rows)
            worst_tok, worst_lab = max(worst_tok, t), max(worst_lab, lab)
            rows_by.setdefault(levels[rows[0]], []).append(hi - lo)
        n_pass += len(ps)
        most = max(most, len(ps))
        per_step.append(len(ps))
    return {"passes": n_pass, "steps": len(batches), "most": most, "bad": n_bad, "pad": pad / max(toks, 1),
            "max_tokens": worst_tok, "max_labels": worst_lab, "per_step": per_step,
            "rows_by": {k: sum(v) / len(v) for k, v in sorted(rows_by.items())}}


def plan(a: argparse.Namespace) -> dict:
    """Data and schedule (no torch): rows, examples, micro-batch or passes, accumulation, steps, summary lines."""
    files = data_files(a)
    multi = len(files) > 1
    dyn = a.micro_tokens is not None
    if multi and (a.min_win_quant is not None or a.ids_from):
        sys.exit("[sft] --min-win-quant and --ids-from work with one --data file only")
    ids = sftdata.read_ids(a.ids_from) if a.ids_from else None
    parts = []
    for f in files:
        tr = sftdata.load_rows(f, split="train", ids=ids, min_win_quant=a.min_win_quant, limit=a.limit)
        va = [] if a.no_eval else sftdata.load_rows(f, split="val", ids=ids)
        if not tr:
            sys.exit(f"[sft] no train rows in {f} after filtering")
        levels = {r["level"] for r in tr + va}
        if len(levels) != 1:
            sys.exit(f"[sft] {f} mixes levels {sorted(levels)}")
        if levels & sftdata.PROMPT_ONLY_LEVELS:
            sys.exit(f"[sft] {f}: {sorted(levels)} rows are prompts without targets (generation only)")
        parts.append({"path": f, "tag": sftdata.data_tag(f), "level": levels.pop(), "train": tr, "val": va})
    tags = [x["tag"] for x in parts]
    if len(set(tags)) != len(tags):
        sys.exit(f"[sft] two --data files have the same tag (file name): {tags}")
    train = [r for x in parts for r in x["train"]]
    val = [r for x in parts for r in x["val"]]
    lens = [len(r["input_ids"]) for r in train]
    labs = [len(r["input_ids"]) - r["n_prompt"] for r in train]
    max_len = max(lens + [len(r["input_ids"]) for r in val])
    if dyn:  # one DataLoader batch = one optimizer step, cut into passes by SFTTrainer.training_step
        micro, accum = a.batch, 1
    else:
        micro = a.micro_batch or sftdata.micro_batch_for(max_len)
        if a.batch % micro:
            sys.exit(f"[sft] --batch {a.batch} is not a multiple of the micro-batch {micro}")
        accum = a.batch // micro
    spe = sftdata.steps_per_epoch(len(train), micro, accum)
    total = a.max_steps if a.max_steps > 0 else math.ceil(a.epochs * spe)
    filt = ", ".join(x for x in (f"win_quant >= {a.min_win_quant} (train)" if a.min_win_quant is not None else "",
                                 f"ids from {a.ids_from}" if a.ids_from else "",
                                 f"limit {a.limit}" + (" per file" if multi else "") if a.limit else "") if x) or "none"
    batching = (f"batch {a.batch} rows per step in passes of <= {a.micro_tokens:,} tokens and <= {a.micro_labels:,} "
                f"label tokens" if dyn else f"batch {a.batch} = micro {micro} x accum {accum}")
    if multi:
        lines = [f"[sft] {x['path']} ({x['level']}): train {len(x['train']):,} rows, val {len(x['val']):,}"
                 for x in parts]
        lines.append(f"[sft] all {len(files)} files: train {len(train):,} rows, val {len(val):,}; filters: {filt}")
    else:
        lines = [f"[sft] {files[0]} ({parts[0]['level']}): train {len(train):,} rows, val {len(val):,}; filters: {filt}"]
    lines += [
        f"[sft] train tokens/epoch {sum(lens):,} (label {sum(labs):,}); length q50 {_q(lens, .5)} / max {max(lens)}; "
        f"label tokens q50 {_q(labs, .5)} / max {max(labs)}",
        f"[sft] {batching}; {spe} steps/epoch; total {total} steps "
        f"({'max-steps' if a.max_steps > 0 else f'{a.epochs:g} epochs'}); warmup {math.ceil(total * a.warmup_ratio)}; "
        f"batch order {a.batch_order}",
    ]
    examples = [{"input_ids": r["input_ids"], "n_prompt": r["n_prompt"]} for r in train]
    val_examples = [{"input_ids": r["input_ids"], "n_prompt": r["n_prompt"]} for r in val]
    val_sets = []  # passes: per file, longest rows first, cut like the training steps
    if dyn:
        for x in parts:
            if not x["val"]:
                continue
            ex = sorted(({"input_ids": r["input_ids"], "n_prompt": r["n_prompt"]} for r in x["val"]),
                        key=lambda e: -len(e["input_ids"]))
            ps = sftdata.passes([len(e["input_ids"]) for e in ex], [len(e["input_ids"]) - e["n_prompt"] for e in ex],
                                a.micro_tokens, a.micro_labels)
            keys = val_keys(x["tag"] if multi else None)
            val_sets.append({"tag": x["tag"], "path": x["path"], "level": x["level"], "keys": keys, "examples": ex,
                             "passes": ps, "rows": len(ex), "labels": sum(len(e["input_ids"]) - e["n_prompt"] for e in ex)})
    p = dict(train=train, val=val, examples=examples, val_examples=val_examples, micro=micro, accum=accum,
             spe=spe, total=total, lines=lines, n_tokens=sum(lens), n_labels=sum(labs),
             batch_order=a.batch_order, seed=a.seed, files=files, multi=multi, dyn=dyn, val_sets=val_sets,
             parts=[{k: x[k] for k in ("path", "tag", "level")} | {"train": len(x["train"]), "val": len(x["val"])}
                    for x in parts], batch=a.batch, micro_tokens=a.micro_tokens, micro_labels=a.micro_labels)
    if dyn and a.batch_order == "shuffled":
        st = pass_stats(lens, labs, [r["level"] for r in train],
                        sftdata.shuffled_length_batches(lens, a.batch, seed=a.seed), a.micro_tokens, a.micro_labels)
        p["pass_stats"] = st
        lines.append(f"[sft] passes (epoch 1): {st['passes']:,} for {st['steps']} steps (at most {st['most']} in a "
                     f"step); rows per pass by level " + ", ".join(f"{k} {v:.1f}" for k, v in st["rows_by"].items())
                     + f"; at most {st['max_tokens']:,} tokens / {st['max_labels']:,} label tokens; padding "
                     f"{st['pad']:.1%}")
    return p


def order_check(p: dict) -> tuple[bool, str]:
    """Dry run: the epoch-1 batches of ``--batch-order shuffled`` (steps, padding, first steps' label tokens)."""
    if p["batch_order"] != "shuffled":
        return True, "[sft] batch order sorted: transformers' LengthGroupedSampler (needs torch; not shown here)"
    lens = [len(e["input_ids"]) for e in p["examples"]]
    labs = [len(e["input_ids"]) - e["n_prompt"] for e in p["examples"]]
    bs = sftdata.shuffled_length_batches(lens, p["micro"] * p["accum"], seed=p["seed"])
    micro = [b[k:k + p["micro"]] for b in bs for k in range(0, len(b), p["micro"])]
    pad = sum(len(m) * max(lens[i] for i in m) - sum(lens[i] for i in m) for m in micro) / sum(lens)
    ok = len(bs) == p["spe"] and sorted(i for b in bs for i in b) == list(range(len(lens)))
    first = " / ".join(f"{sum(labs[i] for i in b):,}" for b in bs[:6])
    return ok, (f"[sft] batch order shuffled (epoch 1): {len(bs)} steps, padding {pad:.1%} of the train tokens; "
                f"label tokens of steps 1-6: {first} -> {'OK' if ok else 'MISMATCH'}")


def slice_check(examples: list[dict], max_tokens: int, max_labels: int) -> tuple[bool, list[tuple[int, int, int]]]:
    """One step as SFTTrainer.training_step cuts it: the collated batch (``pad_right`` of all its rows) sliced to
    rows ``lo:hi`` and the first ``width`` columns must equal ``pad_right`` of those rows alone, for every pass."""
    full = sftdata.pad_right(examples)
    ps = sftdata.passes([len(e["input_ids"]) for e in examples],
                        [len(e["input_ids"]) - e["n_prompt"] for e in examples], max_tokens, max_labels)
    ok = [k for lo, hi, _ in ps for k in range(lo, hi)] == list(range(len(examples)))
    for lo, hi, w in ps:
        alone = sftdata.pad_right(examples[lo:hi])
        ok &= all([row[:w] for row in full[k][lo:hi]] == alone[k] for k in alone)
    return ok, ps


def dry_run_passes(p: dict) -> int:
    """Dry run of the passes mode: every step of every epoch cut by ``sftdata.passes`` (``pass_stats``), the
    collated slices of a few steps against ``pad_right`` (``slice_check``), the val passes."""
    print("\n".join(p["lines"]))
    ok_all = True
    if p["batch_order"] != "shuffled":
        print("[sft] batch order sorted: transformers' LengthGroupedSampler (needs torch; passes not shown here)")
        return 0
    lens = [len(e["input_ids"]) for e in p["examples"]]
    labs = [len(e["input_ids"]) - e["n_prompt"] for e in p["examples"]]
    levels = [r["level"] for r in p["train"]]
    n_epochs = max(1, math.ceil(p["total"] / p["spe"]))
    first = None
    for e in range(n_epochs):
        bs = sftdata.shuffled_length_batches(lens, p["batch"], seed=p["seed"] + e)
        st = pass_stats(lens, labs, levels, bs, p["micro_tokens"], p["micro_labels"])
        part = len(bs) == p["spe"] and sorted(i for b in bs for i in b) == list(range(len(lens)))
        ok = part and st["bad"] == 0
        ok_all &= ok
        if e == 0:
            first = bs
        print(f"[sft] epoch {e + 1}: {len(bs)} steps ({'partition of the train rows' if part else 'NOT A PARTITION'}), "
              f"{st['passes']:,} passes, {sum(1 for n in st['per_step'] if n > 1)} steps with > 1 pass; budget or "
              f"width problems {st['bad']} -> {'OK' if ok else 'MISMATCH'}")
    # collated slices == pad_right of the pass alone: the first (longest) step, the last, the step with most passes,
    # and the first step led by each level
    picks = {0, len(first) - 1, max(range(len(first)), key=lambda k: (p["pass_stats"]["per_step"][k], -k))}
    for lev in sorted(set(levels)):
        picks.add(next((k for k, b in enumerate(first) if levels[b[0]] == lev), 0))
    for k in sorted(picks):
        b = first[k]
        ok, ps = slice_check([p["examples"][i] for i in b], p["micro_tokens"], p["micro_labels"])
        ok_all &= ok
        print(f"[sft] step {k + 1} ({levels[b[0]]}, {len(b)} rows, longest {max(lens[i] for i in b):,}): "
              f"{len(ps)} pass{'es' if len(ps) > 1 else ''} of {'/'.join(str(hi - lo) for lo, hi, _ in ps)} rows; label tokens "
              f"{sum(labs[i] for i in b):,}; slices of the collated step = pad_right of each pass -> "
              f"{'OK' if ok else 'MISMATCH'}")
    for v in p["val_sets"]:
        ok, ps = slice_check(v["examples"], p["micro_tokens"], p["micro_labels"])
        ok_all &= ok
        print(f"[sft] val {v['tag']} ({v['level']}): {v['rows']} rows, {v['labels']:,} label tokens in {len(ps)} "
              f"passes (longest rows first) -> {'OK' if ok else 'MISMATCH'}; train_log key {v['keys'][0]}")
    fixed = sftdata.micro_batch_for(max(lens + [len(r["input_ids"]) for r in p["val"]]))
    worst = max(sum(labs[i] for i in b[k:k + fixed]) for b in first for k in range(0, len(b), fixed))
    print(f"[sft] for comparison, the fixed micro-batch ({fixed} rows) would put up to {worst:,} label positions "
          f"through lm_head in one pass (passes: at most {p['pass_stats']['max_labels']:,})")
    print(f"[sft] dry run (passes) -> {'OK' if ok_all else 'MISMATCH'}")
    return 0 if ok_all else 1


def dry_run(p: dict) -> int:
    if p["dyn"]:
        return dry_run_passes(p)
    longest = sorted(p["examples"], key=lambda e: -len(e["input_ids"]))[:p["micro"]]
    b = sftdata.pad_right(longest)
    n, width = len(b["input_ids"]), len(b["input_ids"][0])
    want = sum(len(e["input_ids"]) - e["n_prompt"] for e in longest)
    got = sum(1 for row in b["labels"] for x in row if x != IGNORE_INDEX)
    pads = sum(1 for row in b["attention_mask"] for x in row if x == 0)
    ok = (got == want and width % 8 == 0
          and all(x == PAD for row, m in zip(b["input_ids"], b["attention_mask"]) for x, mm in zip(row, m) if mm == 0)
          and all(lab == IGNORE_INDEX for row, m in zip(b["labels"], b["attention_mask"]) for lab, mm in zip(row, m)
                  if mm == 0))
    print("\n".join(p["lines"]))
    print(f"[sft] dry run: longest micro-batch {n} x {width}; label tokens {got:,} (expected {want:,}); "
          f"padding {pads:,} -> {'OK' if ok else 'MISMATCH'}")
    order_ok, line = order_check(p)
    print(line)
    return 0 if ok and order_ok else 1


def compare_args(saved: dict, now: dict) -> list[str]:
    keys = (set(saved) | set(now)) - RESUME_FREE
    return [f"{k}: {saved.get(k)!r} -> {now.get(k)!r}" for k in sorted(keys) if saved.get(k) != now.get(k)]


def last_complete_checkpoint(out_dir: Path) -> tuple[str | None, list[str]]:
    """``(newest checkpoint-<n> with all of CKPT_FILES, newer incomplete ones skipped)``. A job killed while saving
    leaves a checkpoint without trainer_state.json (written last); transformers' get_last_checkpoint would pick it
    and the resumed job would fail or restart from step 0."""
    if not out_dir.is_dir():
        return None, []
    found = sorted(((int(d.name[11:]), d) for d in out_dir.iterdir()
                    if d.is_dir() and d.name.startswith("checkpoint-") and d.name[11:].isdigit()), reverse=True)
    skipped = []
    for _, d in found:
        if all((d / f).exists() for f in CKPT_FILES):
            return str(d), skipped
        skipped.append(d.name)
    return None, skipped


def summary_val_table(p: dict, val: dict) -> list[str]:
    """Passes mode: one column per val file (``val`` = {epoch: {train_log key: value}})."""
    fmt = lambda v: "–" if v is None else f"{v:.4f}"  # noqa: E731
    if not p["val_sets"]:
        return ["(no val loss: --no-eval)"]
    head = [f"`{Path(v['path']).name}` ({v['level']}, {v['rows']} rows, {v['labels']:,} label tokens)"
            for v in p["val_sets"]]
    return (["| epoch | " + " | ".join(head) + " |", "|---:|" + "---:|" * len(head)]
            + [f"| {e:.3f} | " + " | ".join(fmt(row.get(v["keys"][0])) for v in p["val_sets"]) + " |"
               for e, row in sorted(val.items())])


def train(a: argparse.Namespace, p: dict) -> int:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, get_peft_model
    from torch.utils.data import Sampler
    from transformers import AutoModelForCausalLM, Trainer, TrainerCallback, TrainingArguments, set_seed
    from transformers.trainer_pt_utils import LengthGroupedSampler

    import hf_common as H  # train/ is sys.path[0] when this file runs as a script

    H.require_gpu()
    info = H.env_info()
    run = Path(a.run)
    if a.out_dir:
        out_dir = Path(a.out_dir)
    elif os.environ.get("CKPT_ROOT"):
        out_dir = Path(os.environ["CKPT_ROOT"]) / run.name
    else:
        sys.exit("[sft] set CKPT_ROOT (train/jobs/env.sh) or pass --out-dir")
    run.mkdir(parents=True, exist_ok=True)
    last, skipped = last_complete_checkpoint(out_dir)
    if skipped:
        print(f"[sft] skipping incomplete checkpoints: {', '.join(skipped)}")
    now = run_args(a)
    args_file = run / "run_args.json"
    if last and args_file.exists():
        diff = compare_args(json.loads(args_file.read_text()), now)
        if diff:
            sys.exit(f"[sft] {out_dir} has checkpoints from a run with other arguments: {'; '.join(diff)} "
                     f"(use another --run/--out-dir)")
    elif not last:
        args_file.write_text(json.dumps(now, indent=1) + "\n")
    (run / "env.json").write_text(json.dumps(info, indent=1) + "\n")
    log_path = run / "train_log.jsonl"
    attempt = 1 + (sum(1 for line in log_path.open() if '"event": "start"' in line) if log_path.exists() else 0)
    with log_path.open("a") as fh:
        fh.write(json.dumps({"event": "start", "attempt": attempt, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                             "resume_from": last, "env": info}) + "\n")

    set_seed(a.seed)  # LoRA init happens before the Trainer seeds again
    model_path = H.resolve_model(a.model)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=a.lora_dropout,
                                             target_modules=LORA_TARGETS, bias="none", task_type="CAUSAL_LM"))
    n_trainable, n_all = model.get_nb_trainable_parameters()
    model.to("cuda")

    def to_cuda(batch: dict) -> dict:
        return {k: torch.tensor(v, dtype=torch.long, device="cuda") for k, v in batch.items()}

    def label_loss_sum(m, inputs):
        """(summed cross-entropy over the label positions, number of label positions); only those positions go
        through lm_head. Divided by the count it equals the model's own causal-LM loss."""
        base = m.get_base_model() if isinstance(m, PeftModel) else m  # LlamaForCausalLM with the LoRA layers
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = base.model(input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                                use_cache=False).last_hidden_state
            target = inputs["labels"][:, 1:]
            keep = target != IGNORE_INDEX
            logits = base.lm_head(hidden[:, :-1][keep])
        return F.cross_entropy(logits.float(), target[keep], reduction="sum"), keep.sum()

    # start-up check: label-only loss == the model's own loss on the two longest training examples
    probe = to_cuda(sftdata.pad_right(sorted(p["examples"], key=lambda e: -len(e["input_ids"]))[:2]))
    model.eval()
    with torch.no_grad():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ref = float(model(**probe).loss)
        s, n = label_loss_sum(model, probe)
        ours = float(s / n)
    model.train()
    parity_ok = abs(ref - ours) <= PARITY_RTOL * max(1.0, abs(ref))
    parity = f"start loss on 2 longest examples: model {ref:.4f}, label-only {ours:.4f} ({'OK' if parity_ok else 'DIFFER'})"
    print(f"[sft] {H.env_line(info)}\n[sft] {parity}")
    if not parity_ok and not a.full_logits:
        sys.exit("[sft] label-only loss differs from the model's loss: fix it or use --full-logits")
    del probe

    def val_loss(m) -> tuple[float, int]:
        """(token-mean loss, label tokens) over val: the same batches (file order, micro-batch size) and sums as
        the Trainer's eval_token_loss."""
        m.eval()
        s, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, len(p["val_examples"]), p["micro"]):
                ls, ln = label_loss_sum(m, to_cuda(sftdata.pad_right(p["val_examples"][i:i + p["micro"]])))
                s, n = s + float(ls), n + int(ln)
        m.train()
        return s / max(n, 1), n

    def val_by_file(m) -> tuple[dict, float]:
        """Passes mode: ({loss key: token-mean loss, label-token key: count} over every val file, seconds); each file
        in its own passes (``plan``: longest rows first, the training budgets)."""
        t0 = time.time()
        m.eval()
        out = {}
        with torch.no_grad():
            for v in p["val_sets"]:
                s, n = 0.0, 0
                for lo, hi, _ in v["passes"]:
                    ls, ln = label_loss_sum(m, to_cuda(sftdata.pad_right(v["examples"][lo:hi])))
                    s, n = s + float(ls), n + int(ln)
                out[v["keys"][0]], out[v["keys"][1]] = s / max(n, 1), n
        m.train()
        return out, time.time() - t0

    if p["val_examples"] and not last:  # first point of the val curve: the original model (LoRA B = 0)
        if p["dyn"]:
            v0, secs0 = val_by_file(model)
            with log_path.open("a") as fh:
                fh.write(json.dumps({"attempt": attempt, "step": 0, "epoch": 0.0, **v0,
                                     "val_seconds": round(secs0, 1)}) + "\n")
            print("[sft] val loss at step 0 (original model): " + "; ".join(
                f"{v['tag']} {v0[v['keys'][0]]:.4f} over {v0[v['keys'][1]]:,} label tokens" for v in p["val_sets"])
                + f" ({secs0:.0f} s)")
        else:
            v0, n0 = val_loss(model)
            with log_path.open("a") as fh:
                fh.write(json.dumps({"attempt": attempt, "step": 0, "epoch": 0.0, "eval_token_loss": v0,
                                     "eval_label_tokens": n0}) + "\n")
            print(f"[sft] val loss at step 0 (original model): {v0:.4f} over {n0:,} label tokens")

    class ListDataset(torch.utils.data.Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    def collate(batch):
        return {k: torch.tensor(v, dtype=torch.long) for k, v in sftdata.pad_right(batch).items()}

    class SeededLengthSampler(LengthGroupedSampler):
        """--batch-order sorted (S1/S2): transformers' length grouping with a generator seeded by (seed, epoch) --
        the stock one draws from the global RNG, which a mid-epoch resume restores only after the skipped batches
        were chosen."""

        def set_epoch(self, epoch):  # called by the Trainer (through accelerate) before every epoch
            self.generator = torch.Generator().manual_seed(a.seed + int(epoch))

    class ShuffledLengthSampler(Sampler):
        """--batch-order shuffled: the rows of sftdata.shuffled_length_batches(seed + epoch), batch after batch; the
        DataLoader cuts them into micro-batches, so every full batch is one optimizer step."""

        def __init__(self, batch_size, lengths):
            self.batch_size, self.lengths, self.epoch = batch_size, list(lengths), 0

        def set_epoch(self, epoch):  # called by the Trainer (through accelerate) before every epoch
            self.epoch = int(epoch)

        def __iter__(self):
            batches = sftdata.shuffled_length_batches(self.lengths, self.batch_size, seed=a.seed + self.epoch)
            return iter([i for b in batches for i in b])

        def __len__(self):
            return len(self.lengths)

    class SFTTrainer(Trainer):
        val_sum, val_n = 0.0, 0
        tok = 0  # label tokens trained on since the last log line (a GPU tensor once counting starts)
        n_in, t_log, paused = 0, None, 0.0  # passes mode: input tokens, time of the last log line, val seconds since

        def _get_train_sampler(self, train_dataset=None):
            ds = train_dataset if train_dataset is not None else self.train_dataset
            cls = ShuffledLengthSampler if a.batch_order == "shuffled" else SeededLengthSampler
            sampler = cls(self.args.train_batch_size * self.args.gradient_accumulation_steps,
                          lengths=[len(x["input_ids"]) for x in ds.items])
            sampler.set_epoch(0)
            return sampler

        def training_step(self, model, inputs, num_items_in_batch=None):
            if not p["dyn"]:
                return super().training_step(model, inputs, num_items_in_batch)
            # passes mode: this batch is one whole optimizer step (gradient_accumulation_steps 1). Each pass goes
            # through the stock training_step (forward, loss, backward) with the label tokens of the WHOLE step as
            # num_items_in_batch, so compute_loss divides its summed loss by them, as with gradient accumulation.
            lens = inputs["attention_mask"].sum(1).tolist()
            labs = (inputs["labels"][:, 1:] != IGNORE_INDEX).sum(1).tolist()
            n_step = sum(labs)
            self.n_in += sum(lens)
            total = None
            for lo, hi, w in sftdata.passes(lens, labs, a.micro_tokens, a.micro_labels):
                part = {k: v[lo:hi, :w].contiguous() for k, v in inputs.items()}
                loss = super().training_step(model, part, n_step)
                total = loss if total is None else total + loss
            return total

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if model.training:
                self.tok = self.tok + (inputs["labels"][:, 1:] != IGNORE_INDEX).sum()
            if a.full_logits:
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)
            total, n = label_loss_sum(self.accelerator.unwrap_model(model), inputs)
            if model.training and num_items_in_batch is not None:  # all label tokens of the accumulated batch
                denom = num_items_in_batch.to(total.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
            else:
                denom = n.clamp(min=1)
                if not model.training:
                    self.val_sum += float(total)
                    self.val_n += int(n)
            loss = total / denom
            return (loss, {"loss": loss}) if return_outputs else loss

        def evaluate(self, *args, **kwargs):
            if p["dyn"]:  # passes mode: our own val passes, one loss per file (the Trainer's eval loop is not used)
                vals, secs = val_by_file(self.accelerator.unwrap_model(self.model))
                self.paused += secs
                self.log({**vals, "val_seconds": round(secs, 1)})
                return dict(vals)
            self.val_sum, self.val_n = 0.0, 0
            metrics = super().evaluate(*args, **kwargs)
            if self.val_n:
                metrics["eval_token_loss"] = self.val_sum / self.val_n
                self.log({"eval_token_loss": metrics["eval_token_loss"], "eval_label_tokens": self.val_n})
            return metrics

        def log(self, logs, *args, **kwargs):
            if "loss" in logs:  # a training log line (eval lines have eval_*, the final one train_loss)
                logs["label_tokens"] = int(self.tok)
                self.tok = 0
                if p["dyn"]:
                    t = time.time()
                    logs["input_tokens"] = int(self.n_in)
                    logs["seconds"] = round(t - self.t_log - self.paused, 2) if self.t_log else None
                    self.n_in, self.t_log, self.paused = 0, t, 0.0
            super().log(logs, *args, **kwargs)

    saved: set[int] = set()

    class RunFiles(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            state.logging_steps = args.logging_steps  # a resumed state keeps the old value otherwise

        def on_log(self, args, state, control, logs=None, **kw):
            rec = {"attempt": attempt, "step": state.global_step, "epoch": round(state.epoch or 0.0, 4), **(logs or {})}
            with log_path.open("a") as fh:
                fh.write(json.dumps(rec) + "\n")

        def on_step_end(self, args, state, control, **kw):
            if a.save_every and state.global_step % a.save_every == 0:
                control.should_save = True
            if a.stop_after and state.global_step >= a.stop_after:
                control.should_save = True
                control.should_training_stop = True
            return control

        def on_save(self, args, state, control, **kw):
            if state.global_step in saved:
                return
            saved.add(state.global_step)
            label = sftdata.ckpt_label({"epoch": state.epoch, "global_step": state.global_step})
            with (run / "checkpoints.tsv").open("a") as fh:
                fh.write(f"{state.global_step}\t{state.epoch:.4f}\t{label}\t{out_dir / f'checkpoint-{state.global_step}'}\n")

    targs = TrainingArguments(
        output_dir=str(out_dir), per_device_train_batch_size=p["micro"],
        per_device_eval_batch_size=1 if p["dyn"] else p["micro"],  # passes mode: own val loop, not the Trainer's
        gradient_accumulation_steps=p["accum"], learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_ratio=a.warmup_ratio, num_train_epochs=a.epochs, max_steps=a.max_steps, weight_decay=0.0,
        max_grad_norm=1.0, optim="adamw_torch", bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        group_by_length=False,  # grouping by SeededLengthSampler; val batches stay in file order
        logging_steps=a.logging_steps, logging_first_step=True, save_strategy="epoch", save_only_model=False,
        eval_strategy="epoch" if p["val_examples"] else "no", prediction_loss_only=True, report_to="none",
        remove_unused_columns=False, label_names=["labels"], seed=a.seed, dataloader_num_workers=0,
        disable_tqdm=True)
    trainer = SFTTrainer(model=model, args=targs, train_dataset=ListDataset(p["examples"]),
                         eval_dataset=ListDataset(p["val_examples"]) if p["val_examples"] else None,
                         data_collator=collate, callbacks=[RunFiles()])
    print("\n".join(p["lines"]))
    print(f"[sft] LoRA trainable {n_trainable:,} of {n_all:,}; out {out_dir}; "
          f"{'resume from ' + last if last else 'fresh start'} (attempt {attempt})")

    torch.cuda.reset_peak_memory_stats()
    st0 = json.loads((Path(last) / "trainer_state.json").read_text()) if last else {}
    ep0, step0, t0 = st0.get("epoch", 0.0), st0.get("global_step", 0), time.time()
    trainer.t_log = t0
    result = trainer.train(resume_from_checkpoint=last)
    secs = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    st = trainer.state
    steps_now = st.global_step - step0
    # transformers divides this attempt's summed loss by ALL steps (resumed ones included)
    attempt_loss = result.training_loss * st.global_step / steps_now if steps_now > 0 else float("nan")
    losses = [(h["step"], h["loss"]) for h in st.log_history if "loss" in h]
    loss_keys = [v["keys"][0] for v in p["val_sets"]] if p["dyn"] else ["eval_token_loss"]
    with log_path.open() as fh:  # the step-0 val loss is written by this script, not kept in the Trainer state
        start_val = [r for r in map(json.loads, fh) if r.get("step") == 0 and any(k in r for k in loss_keys)][:1]
    val = {}
    for h in start_val + st.log_history:
        for k in loss_keys + ["eval_loss"]:
            if k in h:
                val.setdefault(round(h["epoch"], 3), {})[k] = h[k]
    tok_s = p["n_tokens"] * ((st.epoch or 0.0) - ep0) / secs if secs else float("nan")
    if p["dyn"]:
        with log_path.open("a") as fh:
            fh.write(json.dumps({"event": "end", "attempt": attempt, "step": st.global_step,
                                 "epoch": round(st.epoch or 0.0, 4), "steps": steps_now, "seconds": round(secs, 1),
                                 "train_runtime": result.metrics.get("train_runtime"), "peak_gib": round(peak, 2),
                                 "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
    ckpts = [line.split("\t") for line in (run / "checkpoints.tsv").read_text().splitlines()] \
        if (run / "checkpoints.tsv").exists() else []
    fmt = lambda v: "–" if v is None else f"{v:.4f}"  # noqa: E731
    if p["multi"]:
        head = [f"# Training — `{run.name}`", "", "- data: " + ", ".join(f"`{f}`" for f in p["files"])]
        head += ["- " + line[6:] for line in p["lines"]]
    else:
        head = [f"# Training — `{run.name}`", "",
                f"- data `{a.data}`; " + p["lines"][0].split(": ", 1)[1], "- " + p["lines"][1][6:],
                "- " + p["lines"][2][6:]] + ["- " + line[6:] for line in p["lines"][3:]]
    if p["dyn"]:
        val_table = summary_val_table(p, val)
    else:
        val_table = ["| epoch | val loss (token mean) | Trainer eval_loss (batch mean) |", "|---:|---:|---:|"] + [
            f"| {e:.3f} | {fmt(v.get('eval_token_loss'))} | {fmt(v.get('eval_loss'))} |" for e, v in sorted(val.items())]
    summary = head + [
        f"- LoRA r {a.lora_r} / alpha {a.lora_alpha} / dropout {a.lora_dropout} on {', '.join(LORA_TARGETS)}; "
        f"trainable {n_trainable:,} of {n_all:,}; lr {a.lr:g} cosine, warmup {a.warmup_ratio:g}; seed {a.seed}; "
        f"loss {'model (full logits)' if a.full_logits else 'label positions only'}",
        f"- {parity}",
        f"- env: {H.env_line(info)}",
        f"- this attempt ({attempt}): {'resumed from ' + last if last else 'fresh'}; steps {step0} -> {st.global_step} "
        f"(epoch {st.epoch:.3f}); {secs / 60:.1f} min; ~{tok_s:,.0f} input tokens/s; peak GPU memory {peak:.1f} GiB; "
        f"mean train loss of this attempt {attempt_loss:.4f}",
        "", "| step | train loss |", "|---:|---:|"] + [f"| {s_} | {v:.4f} |" for s_, v in losses] + [
        ""] + val_table + [
        "", "Epoch 0 = the original model (before the first update). " + (
            "Train losses jump with batch length (steps of similar-length rows in random order"
            if a.batch_order == "shuffled" else
            "Train losses drift with batch length (longest batches first in every 50 steps")
        + "; `label_tokens` in train_log.jsonl): compare val losses.",
        "", "| step | epoch | label | checkpoint |", "|---:|---:|---|---|"] + [
        f"| {c[0]} | {c[1]} | {c[2]} | `{c[3]}` |" for c in ckpts] + [""]
    (run / "train_summary.md").write_text("\n".join(summary), encoding="utf-8")
    first = " ".join(f"{v:.3f}" for _, v in losses[:3])
    tail = " ".join(f"{v:.3f}" for _, v in losses[-3:])
    if p["dyn"]:
        vals = "; ".join(f"ep{e:.2f} " + ", ".join(f"{v['tag']} {fmt(row.get(v['keys'][0]))}" for v in p["val_sets"])
                         for e, row in sorted(val.items()))
    else:
        vals = ", ".join(f"ep{e:.2f} {fmt(v.get('eval_token_loss', v.get('eval_loss')))}" for e, v in sorted(val.items()))
    print(f"[sft] done: step {st.global_step}, epoch {st.epoch:.3f}, {secs / 60:.1f} min, ~{tok_s:,.0f} tokens/s, "
          f"peak {peak:.1f} GiB")
    print(f"[sft] loss first {first} ... last {tail}; val {vals or '–'}")
    print(f"[sft] wrote {run / 'train_summary.md'}, train_log.jsonl, checkpoints.tsv")
    return 0


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    p = plan(a)
    if a.dry_run:
        return dry_run(p)
    return train(a, p)


if __name__ == "__main__":
    sys.exit(main())
