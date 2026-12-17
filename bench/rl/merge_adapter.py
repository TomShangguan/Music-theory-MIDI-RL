"""Merge a LoRA adapter saved by grpo.py into MIDI-LLM, so the benchmark runs it with gen_vllm.py --model DIR.

  python bench/rl/merge_adapter.py ADAPTER_DIR OUT_DIR [--model slseanwu/MIDI-LLM_Llama-3.2-1B]
                                   [--check ROLLOUTS.jsonl] [--rows 8]

W <- W + (alpha / r) * B @ A for every adapted linear layer, computed in fp32 and stored in bf16.
--model is the model the adapter was trained on (the RL run's --model, e.g. the merged SFT model).
--check takes rollouts saved by the same run and compares the mean log-prob per token of a few of them for
three models: --model, the adapter on top of it (the trainer's own LoRA layers), and the merged model read
back from OUT_DIR. The script stops with an error if the merged model does not match the adapter within 1%,
or if the adapter changes nothing.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grpo as G  # noqa: E402


def merge_into(model, adapter_dir):
    from safetensors.torch import load_file
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    scale = cfg["lora_alpha"] / cfg["r"]
    mods = dict(model.named_modules())
    n = 0
    for key, a in sd.items():
        if not key.endswith(".lora_A.weight"):
            continue
        name = key[len("base_model.model."):-len(".lora_A.weight")]
        b = sd[key.replace("lora_A", "lora_B")]
        w = mods[name].weight
        w.data = (w.data.float() + scale * (b.float() @ a.float())).to(w.dtype)
        n += 1
    return n


def load_adapter(model, adapter_dir):
    """The trainer's own route: LoRA layers on top of the model (grpo.add_lora), weights from the saved file."""
    from safetensors.torch import load_file
    cfg = json.loads((Path(adapter_dir) / "adapter_config.json").read_text())
    sd = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    mods = G.add_lora(model, cfg["r"], cfg["lora_alpha"])
    for name, m in mods.items():
        m.lora_A.data.copy_(sd[f"base_model.model.{name}.lora_A.weight"])
        m.lora_B.data.copy_(sd[f"base_model.model.{name}.lora_B.weight"])
    return len(mods)


def mean_logp(model, seqs, device):
    """Mean log-prob per completion token (softmax over MIDI tokens, as in training), one sequence at a time."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(len(seqs)):
            ids, mask, start, comp = G.collate(seqs, [i], device)
            lp, _ = G.midi_logprobs(model, ids, mask, start, comp.size(1))
            total += float(lp[comp].sum())
            count += int(comp.sum())
    return total / count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("adapter")
    ap.add_argument("out")
    ap.add_argument("--model", default=G.MODEL, help="the model the adapter was trained on (the run's --model)")
    ap.add_argument("--check", help="rollouts saved by the adapter's run (.jsonl): stop unless the merged model, read "
                                    "back from OUT, gives them the same mean log-prob as the adapter on top of --model")
    ap.add_argument("--rows", type=int, default=8)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    load = lambda path: AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16)  # noqa: E731
    seqs = []
    if a.check:
        rows = [json.loads(line) for line in open(a.check, encoding="utf-8")]
        rows = rows[::max(1, len(rows) // a.rows)][:a.rows]             # spread over the prompts
        seqs = [(p, [t + G.LLAMA_VOCAB_SIZE for t in r["tokens"]]) for p, r in zip(G.prompt_ids(tok, rows), rows)]
        ref = load(a.model).to(device)
        base = mean_logp(ref, seqs, device)
        n_lora = load_adapter(ref, a.adapter)
        with_adapter = mean_logp(ref, seqs, device)
        del ref
    model = load(a.model)
    n = merge_into(model, a.adapter)
    model.save_pretrained(a.out)
    tok.save_pretrained(a.out)
    for f in ("generation_config.json",):
        src = Path(model.name_or_path) / f
        if src.exists():
            (Path(a.out) / f).write_text(src.read_text())
    print(f"merged {n} layers from {a.adapter} into {a.out}")
    if not n:
        sys.exit("the adapter has no LoRA layers")
    if seqs:
        merged = mean_logp(load(a.out).to(device), seqs, device)
        print(f"mean log-prob per token on {len(seqs)} rollouts of {a.check}: starting model {base:.4f}, "
              f"adapter on top ({n_lora} layers) {with_adapter:.4f}, merged model {merged:.4f}")
        if abs(with_adapter - base) < 1e-4:
            sys.exit("CHECK FAILED: the adapter changes nothing")
        if abs(merged - with_adapter) > 0.01 * abs(with_adapter):
            sys.exit("CHECK FAILED: the merged model does not match the adapter")
        print("CHECK OK")


if __name__ == "__main__":
    main()
