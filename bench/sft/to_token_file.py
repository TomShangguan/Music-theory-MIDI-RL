"""Turn bench/sft/build_sft.py rows into token-file rows for the team's trainer (train/sft_lora.py in the team repo).

  python bench/sft/to_token_file.py ROWS.jsonl --out TOKENS.jsonl [--model slseanwu/MIDI-LLM_Llama-3.2-1B] [--max-len 2048]

A token-file row holds
  input_ids   the prompt MIDI-LLM gets at inference, built by bench/oscar/gen_vllm.build_prompts exactly as for
              benchmark generation (tok(SYSTEM + prompt + " ") with <|begin_of_text|>, then the AMT start token),
              followed by the clip's tokens + 128,256. No end token: the rows are cut, not ended.
  n_prompt    the prompt's length; the trainer puts the loss on everything after it.
  level       "REPLAY", which the team's loader (relabel/sftdata.py) reads as "no end token".
plus id, lakh_id, split, format "bench_v0", n_notes, programs (128 = drums), text (the prompt), location, and
"bench": the row's constraint values, length, edit and how many tokens were kept.

The team's trainer takes at most --max-len ids per row (2,048 there). A longer row loses its last note events
until it fits. A shorter clip still meets every ban the full clip met, and each cut row is scored again to
confirm that and the gate. A cut row that no longer passes (its last pitched notes were cut, so fewer than the
gate's minimum remain) is dropped and listed. The checks of the team's check_row for such rows are repeated here: the row starts
with <|begin_of_text|>, the prompt ends with the AMT start token, whole (time, duration, note) triplets follow in
time order, there is no end token, and the row is at most --max-len long.
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "oscar"))
import build_sft as B  # noqa: E402
import reward as R  # noqa: E402  (bench/v0, put on the path by build_sft)
from gen_vllm import MODEL, build_prompts  # noqa: E402
from midi_llm_utils import AMT_GPT2_BOS_ID, LLAMA_VOCAB_SIZE  # noqa: E402

BOS, EOS, MIDI_BOS = 128_000, 128_001, LLAMA_VOCAB_SIZE + AMT_GPT2_BOS_ID
CUT_FAIL = "fails after the cut"


def problem(ids, n, max_len):
    """Why a row is not a well-formed row without an end token (the team's check_row), or None."""
    if not (0 < n < len(ids) <= max_len) or ids[0] != BOS or ids[n - 1] != MIDI_BOS:
        return f"prompt {n}, length {len(ids)}, first id {ids[0]}, id before the target {ids[n - 1]}"
    target = [x - LLAMA_VOCAB_SIZE for x in ids[n:]]
    if len(target) % 3 or EOS in ids:
        return "not whole triplets, or an end token"
    prev = 0
    for k in range(0, len(target), 3):
        t, d, x = target[k:k + 3]
        if not (0 <= t < R.DUR_OFFSET <= d < R.NOTE_OFFSET <= x <= R.REST) or t < prev:
            return f"triplet {k // 3}: {target[k:k + 3]}"
        prev = t
    return None


def convert(row, prompt, max_len):
    """(token-file row, tokens cut off) or (None, why the row is dropped)."""
    room = (max_len - len(prompt)) // 3 * 3
    tokens = row["tokens"][:room]
    cut = len(row["tokens"]) - len(tokens)
    if cut:
        s = B.verdict(tokens, row)
        if not s["gate"] or not s["all"] or not B.listed_play(tokens, row):   # sft_v5: every listed instrument still plays
            return None, CUT_FAIL
    ids = [int(x) for x in prompt] + [LLAMA_VOCAB_SIZE + t for t in tokens]
    bad = problem(ids, len(prompt), max_len)
    if bad:
        return None, bad
    events = [e for e in B.triples(tokens) if e[2] != R.REST]
    return {"id": row["id"], "lakh_id": row["caption_id"], "split": row["split"], "level": "REPLAY", "format": "bench_v0",
            "n_bars": None, "bpm": None, "win_quant": None, "n_notes": len(events),
            "programs": sorted({(e[2] - R.NOTE_OFFSET) // 128 for e in events}),
            "text": row["prompt"], "location": row["location"],
            "bench": {"length": row["length"], "kept_tokens": len(tokens), "edit": row["edit"],
                      **({"cut": row["cut"]} if "cut" in row else {}), "combo": row["combo"], "k": row["k"],
                      "families": row["families"], "params": row["params"], "templates": row["templates"], "caption": row["caption"]},
            "input_ids": ids, "n_prompt": len(prompt)}, cut


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=2000)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, pad_token="<|eot_id|>")
    n = Counter()
    cuts, prompts_len, dropped = [], [], []
    with open(Path(a.rows).expanduser(), encoding="utf-8") as src, open(Path(a.out).expanduser(), "w", encoding="utf-8") as dst:
        batch = []

        def flush():
            for row, prompt in zip(batch, build_prompts(tok, batch)):
                out, cut = convert(row, prompt, a.max_len)
                if out is None:
                    dropped.append(f"{row['id']}: {cut}")
                    continue
                dst.write(json.dumps(out) + "\n")
                n[out["split"]] += 1
                n["cut"] += cut > 0
                prompts_len.append(out["n_prompt"])
                if cut:
                    cuts.append(cut)
            batch.clear()

        for line in src:
            batch.append(json.loads(line))
            if len(batch) >= a.batch:
                flush()
        flush()
    print(f"wrote {n['train']} train and {n['val']} val rows to {a.out}; dropped {len(dropped)}")
    print(f"prompt length (ids): median {np.median(prompts_len):.0f}, max {max(prompts_len)}")
    print(f"rows cut to fit {a.max_len} ids: {n['cut']}" + (f", by a median of {np.median(cuts):.0f} tokens (max {max(cuts)})" if cuts else ""))
    for d in dropped[:10]:
        print("  dropped", d)
    # A cut row that no longer passes (too few pitched notes left for the gate) is dropped on purpose and listed
    # above. Any other reason means a malformed row, and that is a failure.
    bad = [d for d in dropped if not d.endswith(CUT_FAIL)]
    if bad:
        sys.exit(f"CONVERSION FAILED: {len(bad)} malformed rows")


if __name__ == "__main__":
    main()
