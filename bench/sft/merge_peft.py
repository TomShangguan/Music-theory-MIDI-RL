"""Merge a LoRA checkpoint of the team's trainer into MIDI-LLM, so the benchmark runs it with gen_vllm.py --model DIR.

  python bench/sft/merge_peft.py CHECKPOINT_DIR OUT_DIR [--model slseanwu/MIDI-LLM_Llama-3.2-1B]
                                 [--check TOKENS.jsonl] [--rows 8] [--max-len 1024]

The base model is loaded in fp32, the adapter is merged by peft itself (merge_and_unload), and the result is saved
in bf16 like the base model, with the tokenizer next to it. Needs peft (PYTHONPATH=~/envs/sft_overlay on Oscar).

--check takes a token file and compares the mean loss on a few of its val rows for three models: the base model,
the adapter on top of the base, and the merged model read back from OUT_DIR. The script stops with an error if the
merged model does not match the adapter within 1%, or if the adapter changes nothing.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

MODEL = "slseanwu/MIDI-LLM_Llama-3.2-1B"


def check_rows(path, n, max_len):
    rows = []
    for line in open(Path(path).expanduser(), encoding="utf-8"):
        r = json.loads(line)
        if r["split"] == "val" and len(r["input_ids"]) <= max_len:
            rows.append(r)
            if len(rows) >= n:
                break
    return rows


def mean_loss(model, rows, device):
    """Mean cross-entropy over the positions after the prompt, one row at a time."""
    total, count = 0.0, 0
    model.eval()
    with torch.no_grad():
        for r in rows:
            ids = torch.tensor([r["input_ids"]], dtype=torch.long, device=device)
            k = r["n_prompt"]
            logits = model(input_ids=ids).logits[0, k - 1:-1].float()
            total += float(F.cross_entropy(logits, ids[0, k:], reduction="sum"))
            count += ids.shape[1] - k
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--check")
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    a = ap.parse_args()
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    rows = check_rows(a.check, a.rows, a.max_len) if a.check else []
    if a.check and not rows:
        sys.exit(f"no val rows of at most {a.max_len} ids in {a.check}")
    cfg = json.loads((Path(a.adapter) / "adapter_config.json").read_text())
    print(f"adapter {a.adapter}: r {cfg['r']}, alpha {cfg['lora_alpha']}, on {sorted(cfg['target_modules'])}")

    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32).to(device)
    base = mean_loss(model, rows, device) if rows else None
    model = PeftModel.from_pretrained(model, a.adapter)
    n_lora = sum(1 for name, _ in model.named_modules() if name.endswith(".lora_A"))
    with_adapter = mean_loss(model, rows, device) if rows else None
    model = model.merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(a.out)
    AutoTokenizer.from_pretrained(a.model).save_pretrained(a.out)
    print(f"merged {n_lora} adapted layers into {a.out}")
    if not n_lora:
        sys.exit("the checkpoint has no LoRA layers")
    if rows:
        del model
        merged = AutoModelForCausalLM.from_pretrained(a.out, torch_dtype=torch.float32).to(device)
        after = mean_loss(merged, rows, device)
        n_tok = sum(len(r["input_ids"]) - r["n_prompt"] for r in rows)
        print(f"mean loss on {len(rows)} val rows ({n_tok:,} tokens): base {base:.4f}, with the adapter "
              f"{with_adapter:.4f}, merged model {after:.4f}")
        if abs(after - with_adapter) > 0.01 * max(with_adapter, 1e-6):
            sys.exit("MERGE CHECK FAILED: the merged model does not match the adapter")
        if abs(with_adapter - base) < 1e-4:
            sys.exit("MERGE CHECK FAILED: the adapter changes nothing")
        print("merge check OK")


if __name__ == "__main__":
    main()
