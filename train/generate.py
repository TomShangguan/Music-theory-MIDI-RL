#!/usr/bin/env python
"""S1: batch generation with MIDI-LLM (the original, or + a LoRA adapter) for scripts/21_eval_sft.py.

Prompts are ``input_ids[:n_prompt]`` of a data/sft token file -- exactly the original MIDI-LLM prompt
(BOS + system prompt + text + " " + 183282; S0, re-checked against MIDI-LLM's tokenizer by check_midillm.py).

Decoding (PLAN.md "SFT 规范" -> 评测, same for the baseline and every run):
  greedy  one sequence per window;
  sample  4 per window (--samples), temperature 1.0, top-p 0.98, no top-k (the original batch script generate_vllm.py);
  only the original ALLOWED_TOKEN_IDS (AMT ids 0..55025, + 128256) and EOS may be generated (--no-eos: no EOS);
  max new tokens: L1 300; MT and CAP up to 2048 in total (batches are sorted by prompt length; a batch gets
  2048 - its longest prompt, rounded down to whole triplets so a generation cut by the cap ends with a complete one).
  --max-new-tokens N caps every batch at N (still within --max-len in total, default 2048); the teammate's constraint
  benchmark generates exactly 2046 new tokens after its prompt, as MIDI-LLM's own vLLM script does
  (--max-new-tokens 2046 --max-len 4096).

Caption prompts (S5b, level CAP, e.g. data/sft/cap_eval200.jsonl from scripts/23_degrade_check.py captions, split
"eval"): rows are the prompt alone (no target). Before generating, every prompt is rebuilt from its caption with
MIDI-LLM's own tokenizer and must match id by id (the file is built on the Mac with Meta's Llama 3.2 tokenizer).

Output: runs/<run>/gen_<name>_<tag>_<mode>.jsonl, one line per sequence, sorted by (id, sample):
  {"id": window id, "sample": k, "gen_ids": [generated ids only, cut after the first EOS], "eos": true/false}
  name = base (no adapter) / ep<k> (end of epoch k) / step<n> (other checkpoints), or --name ("{ckpt}" in it is
  replaced by that label, e.g. --name l1fullshuf-{ckpt} -> l1fullshuf-ep3); tag = data_tag(--data): l1, mt, l1mido,
  mtmido, l1v0rest, capeval200, ... Settings, versions, timing and the new-token cap of every batch:
  runs/<run>/gen_meta/<file stem>.json. An existing output is skipped unless --overwrite.

Usage (OSCAR GPU node, repo root):
  python train/generate.py --data data/sft/l1_v0.jsonl --run runs/baseline --mode greedy
  python train/generate.py --data data/sft/l1_v0.jsonl --run runs/l1_full --mode sample \\
      --adapter $CKPT_ROOT/l1_full/checkpoint-224
  python train/generate.py --data data/sft/l1_v0.jsonl --run runs/x --mode greedy --limit 5 --dry-run   # Mac
--dry-run: no model; the gold targets are written as the generations (pipeline test: 21_eval_sft.py -> 100%);
prompt-only rows get sftdata.filler_ids(cap) with the batch caps of a real run (known answers for 23_degrade_check.py).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relabel import sftdata  # noqa: E402
from relabel.sftfmt import MAX_LEN, MIDI_BOS, SYSTEM  # noqa: E402

MODEL_ID = "slseanwu/MIDI-LLM_Llama-3.2-1B"
CKPT_PLACEHOLDER = "{ckpt}"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="S1: MIDI-LLM batch generation -> runs/<run>/gen_*.jsonl")
    ap.add_argument("--data", required=True, help="data/sft/<name>.jsonl (prompts and window ids)")
    ap.add_argument("--run", required=True, help="runs/<run>")
    ap.add_argument("--mode", required=True, choices=("greedy", "sample"))
    ap.add_argument("--adapter", default=None, help="LoRA checkpoint directory; default: the original model")
    ap.add_argument("--name", default=None, help="file name part (default: base / ep<k> / step<n>); "
                    f"'{CKPT_PLACEHOLDER}' in it -> that checkpoint label")
    ap.add_argument("--epoch-only", action="store_true", help="do nothing unless --adapter is an end-of-epoch checkpoint")
    ap.add_argument("--epochs", type=int, nargs="+", default=None,
                    help="do nothing unless --adapter is the end of one of these epochs (S5d: ep3 first, then 1 2)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--ids-from", default=None, help="only these ids (.jsonl 'id's or one id per line)")
    ap.add_argument("--limit", type=int, default=0, help="first N rows (file order) after filtering")
    ap.add_argument("--model", default=MODEL_ID, help="HF id (cached) or local directory")
    ap.add_argument("--samples", type=int, default=4, help="sequences per window in sample mode")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.98)
    ap.add_argument("--top-k", type=int, default=0, help="0 = off (as generate_vllm.py)")
    ap.add_argument("--max-new-tokens", type=int, default=0, help="0 = PLAN default (L1 300, MT up to 2048 in total)")
    ap.add_argument("--max-len", type=int, default=MAX_LEN,
                    help=f"cap on prompt + new tokens (default {MAX_LEN}, MIDI-LLM's training context)")
    ap.add_argument("--batch-seqs", type=int, default=64, help="sequences per batch (windows x samples)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-eos", action="store_true", help="EOS not allowed (exactly the original allowed set)")
    ap.add_argument("--no-merge", action="store_true", help="keep the LoRA adapter unmerged")
    ap.add_argument("--dry-run", action="store_true", help="no model: write the gold targets as generations")
    ap.add_argument("--overwrite", action="store_true")
    return ap.parse_args(argv)


def checkpoint_name(adapter: str) -> str:
    """ep<k> / step<n> from the checkpoint's trainer_state.json, else the directory name without '_' and '-'."""
    state = Path(adapter) / "trainer_state.json"
    if state.exists():
        return sftdata.ckpt_label(json.loads(state.read_text()))
    return Path(adapter).name.replace("_", "").replace("-", "") or "adapter"


def verify_caption_prompts(rows: list[dict], snapshot: str) -> None:
    """Prompt-only (caption) rows: rebuild every prompt with MIDI-LLM's own tokenizer, called like the original
    scripts (``tokenizer(system_prompt + text + " ")``, default special tokens -> BOS first) + [MIDI_BOS], and exit
    on any difference from the file (built on the Mac with Meta's Llama 3.2 tokenizer; S1 found them identical on
    all 46,769 SFT prompts)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(snapshot)
    got = tok([SYSTEM + r["text"] + " " for r in rows], padding=False)["input_ids"]
    bad = [r["id"] for r, g in zip(rows, got) if list(g) + [MIDI_BOS] != r["input_ids"][:r["n_prompt"]]]
    if bad:
        sys.exit(f"[gen] {len(bad)}/{len(rows)} caption prompts differ from MIDI-LLM's tokenizer (first: {bad[:3]}): "
                 "rebuild the caption file")
    print(f"[gen] {len(rows)} caption prompts = MIDI-LLM's tokenizer(SYSTEM + caption + ' ') + [{MIDI_BOS}]: identical")


def main(argv: list[str] | None = None) -> int:
    a = parse_args(argv)
    t0 = time.time()
    if a.dry_run and a.adapter:
        sys.exit("[gen] --dry-run ignores the model: drop --adapter")
    ids = sftdata.read_ids(a.ids_from) if a.ids_from else None
    rows = sftdata.load_rows(a.data, split=a.split, ids=ids, limit=a.limit)
    if not rows:
        sys.exit(f"[gen] no {a.split} rows in {a.data} after filtering")
    levels = {r["level"] for r in rows}
    if len(levels) != 1:
        sys.exit(f"[gen] {a.data} mixes levels {sorted(levels)}")
    level = levels.pop()
    prompt_only = level in sftdata.PROMPT_ONLY_LEVELS
    ckpt = checkpoint_name(a.adapter) if a.adapter else None
    name = a.name or ckpt or "base"
    if CKPT_PLACEHOLDER in name:
        if not ckpt:
            sys.exit(f"[gen] --name {name}: '{CKPT_PLACEHOLDER}' needs --adapter")
        name = name.replace(CKPT_PLACEHOLDER, ckpt)
    if a.epoch_only and ckpt and not ckpt.startswith("ep"):
        print(f"[gen] skip {a.adapter}: {ckpt} is not an end-of-epoch checkpoint")
        return 0
    if a.epochs and ckpt not in {f"ep{k}" for k in a.epochs}:
        if not a.adapter:
            sys.exit("[gen] --epochs needs --adapter")
        print(f"[gen] skip {a.adapter}: {ckpt} is not the end of epoch {' / '.join(map(str, a.epochs))}")
        return 0
    run = Path(a.run)
    out = run / sftdata.gen_filename(name, sftdata.data_tag(a.data), a.mode)
    if out.exists() and not a.overwrite:
        print(f"[gen] {out} exists: skipped (--overwrite to redo)")
        return 0
    k = a.samples if a.mode == "sample" else 1
    prompts = [r["input_ids"][:r["n_prompt"]] for r in rows]

    def max_new(prompt_len: int) -> int:  # never past --max-len (default: MIDI-LLM's 2048-token training context)
        return min(a.max_new_tokens, a.max_len - prompt_len) if a.max_new_tokens else \
            sftdata.max_new_tokens_for(level, prompt_len, a.max_len)

    plan = sftdata.batch_plan([len(p) for p in prompts], max(1, a.batch_seqs // k), max_new)
    caps = [c for _, c in plan]
    plens = sorted(len(p) for p in prompts)
    print(f"[gen] {len(rows):,} {level} prompts (length {plens[0]}-{plens[-1]}) x {k} in {len(plan)} batches; "
          f"new-token cap per batch {min(caps):,}-{max(caps):,}"
          + (f" ({a.max_len} - longest prompt of the batch, whole triplets): {', '.join(f'{c:,}' for c in caps)}"
             if level != "L1" and not a.max_new_tokens and len(caps) <= 8 else ""))

    info, snapshot = None, None
    if a.dry_run:
        results = []
        if prompt_only:  # no target: a known filler, exactly as long as the batch cap of a real run
            for idx, cap in plan:
                results += [(i, s, sftdata.filler_ids(cap), False) for i in idx for s in range(k)]
        else:
            for i, r in enumerate(rows):
                gold = r["input_ids"][r["n_prompt"]:][:max_new(len(prompts[i]))]
                for s in range(k):
                    gen, ended = sftdata.split_generation(gold)
                    results.append((i, s, gen, ended))
        stats = {"sequences": len(results), "new_tokens": sum(len(g) for _, _, g, _ in results),
                 "ended_with_eos": sum(1 for o in results if o[3]), "seconds": 0.0}
    else:
        import hf_common as H  # train/ is sys.path[0] when this file runs as a script

        H.require_gpu()
        info = H.env_info()
        print(f"[gen] {H.env_line(info)}")
        snapshot = H.resolve_model(a.model)
        if prompt_only:
            verify_caption_prompts(rows, snapshot)
        model = H.load_model(a.model, a.adapter, merge=not a.no_merge)
        print(f"[gen] {out.name}: {len(rows):,} {level} windows x {k} ({a.mode}"
              + (f", T {a.temperature:g}, top-p {a.top_p:g}, top-k {a.top_k or 'off'}" if a.mode == "sample" else "")
              + f"); EOS {'not ' if a.no_eos else ''}allowed; model {a.adapter or a.model}")
        results, stats = H.generate(model, prompts, max_new_tokens=max_new, sample=a.mode == "sample", k=k,
                                    temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                                    allow_eos=not a.no_eos, batch_seqs=a.batch_seqs, seed=a.seed,
                                    log=lambda s: print("[gen]" + s))

    records = sorted(({"id": rows[i]["id"], "sample": s, "gen_ids": gen, "eos": ended}
                      for i, s, gen, ended in results), key=lambda r: (r["id"], r["sample"]))
    sftdata.write_jsonl(out, records)
    meta = {"file": out.name, "data": a.data, "split": a.split, "ids_from": a.ids_from, "limit": a.limit,
            "windows": len(rows), "level": level, "model": a.model, "model_snapshot": snapshot,
            "adapter": a.adapter, "merged": bool(a.adapter) and not a.no_merge, "name": name, "mode": a.mode,
            "samples": k, "temperature": a.temperature if a.mode == "sample" else None,
            "top_p": a.top_p if a.mode == "sample" else None, "top_k": a.top_k if a.mode == "sample" else None,
            "max_new_tokens": a.max_new_tokens or "PLAN default", "max_len": a.max_len,
            "batch_caps": [[len(i), c] for i, c in plan],
            "allow_eos": not a.no_eos, "batch_seqs": a.batch_seqs, "seed": a.seed, "dry_run": a.dry_run,
            "stats": stats, "env": info, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    meta_path = run / "gen_meta" / f"{out.stem}.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    lens = [len(g) for _, _, g, _ in results]
    print(f"[gen] wrote {out} ({len(records):,} lines): EOS {stats['ended_with_eos']:,}/{len(records):,}; "
          f"new tokens mean {sum(lens) / len(lens):.0f} / max {max(lens)}; {time.time() - t0:.0f} s"
          + (f"; {stats['tokens_per_s']:,.0f} tokens/s; peak {stats['peak_mem_gib']} GiB" if not a.dry_run else
             f" (dry run: {'filler notes' if prompt_only else 'gold targets'})"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
