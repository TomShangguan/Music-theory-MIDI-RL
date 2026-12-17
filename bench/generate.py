"""Batch MIDI-LLM generation on CPU for the constraint benchmark.

Reads items.jsonl (one {"id", "prompt", ...} per line) and writes
outputs/<id>_s<k>.mid for each sample. Skips samples that already exist,
so the run can be resumed.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "MIDI-LLM"))
from midi_llm.utils import AMT_GPT2_BOS_ID, LLAMA_VOCAB_SIZE  # noqa: E402
from anticipation.convert import events_to_midi  # noqa: E402

MODEL = "slseanwu/MIDI-LLM_Llama-3.2-1B"
SYSTEM = "You are a world-class composer. Please compose some music according to the following description: "


def load(dtype):
    tok = AutoTokenizer.from_pretrained(MODEL, pad_token="<|eot_id|>")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).eval()
    return tok, model


def generate(tok, model, prompts, n, max_new, temperature, top_p):
    """Sample n continuations for each prompt in one left-padded batch."""
    tok.padding_side = "left"
    enc = tok([SYSTEM + p + " " for p in prompts], return_tensors="pt", padding=True)
    bos = torch.full((len(prompts), 1), AMT_GPT2_BOS_ID + LLAMA_VOCAB_SIZE)
    ids = torch.cat([enc["input_ids"], bos], dim=1)
    mask = torch.cat([enc["attention_mask"], torch.ones_like(bos)], dim=1)
    device = next(model.parameters()).device
    ids, mask = ids.to(device), mask.to(device)
    with torch.no_grad():
        out = model.generate(
            input_ids=ids,
            attention_mask=mask,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p if temperature > 0 else None,
            max_new_tokens=max_new,
            num_return_sequences=n,
            pad_token_id=tok.pad_token_id,
        )
    seqs = []
    for row in (out[:, ids.shape[1]:] - LLAMA_VOCAB_SIZE).tolist():
        # Keep only MIDI-range tokens and whole (time, dur, note) triples.
        row = [t for t in row if 0 <= t < AMT_GPT2_BOS_ID]
        seqs.append(row[: len(row) - len(row) % 3])
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="bench/items.jsonl")
    ap.add_argument("--out", default="bench/outputs")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--max_new", type=int, default=2046)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.98)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_items", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = [json.loads(l) for l in open(args.items, encoding="utf-8") if l.strip()]
    if args.limit:
        items = items[: args.limit]

    tok, model = load(torch.bfloat16 if args.bf16 else torch.float32)
    todo = [it for it in items
            if not all((out_dir / f"{it['id']}_s{k}.tokens.json").exists() for k in range(args.n))]
    print(f"{len(todo)} of {len(items)} items to generate", flush=True)
    for b in range(0, len(todo), args.batch_items):
        batch = todo[b: b + args.batch_items]
        t0 = time.time()
        seqs = generate(tok, model, [it["prompt"] for it in batch], args.n, args.max_new, args.temperature, args.top_p)
        # generate() returns the n samples of each prompt contiguously.
        for j, seq in enumerate(seqs):
            stem = f"{batch[j // args.n]['id']}_s{j % args.n}"
            try:
                events_to_midi(seq).save(str(out_dir / f"{stem}.mid"))
            except Exception as e:  # undecodable output counts as a gate failure later
                (out_dir / f"{stem}.mid.err").write_text(repr(e))
            (out_dir / f"{stem}.tokens.json").write_text(json.dumps(seq))
        print(f"[{b + len(batch)}/{len(todo)}] {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
