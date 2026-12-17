"""Compare MIDI-LLM logits on the 9070 XT against CPU, then time generation."""

import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from generate import SYSTEM, load, generate  # noqa: E402
from midi_llm.utils import AMT_GPT2_BOS_ID, LLAMA_VOCAB_SIZE  # noqa: E402

dev = torch.device(f"cuda:{next(i for i in range(torch.cuda.device_count()) if '9070' in torch.cuda.get_device_name(i))}")
tok, model = load(torch.float32)

# Teacher-force a real generated sequence: prompt + BOS + 600 MIDI tokens.
midi = json.loads(next(Path(__file__).parent.glob("outputs/caption_000_s0.tokens.json")).read_text())[:600]
ids = tok(SYSTEM + "A solo piano melody in C major. ", return_tensors="pt")["input_ids"]
ids = torch.cat([ids, torch.tensor([[AMT_GPT2_BOS_ID + LLAMA_VOCAB_SIZE] + [t + LLAMA_VOCAB_SIZE for t in midi]])], 1)

with torch.no_grad():
    ref = model(ids).logits[0].float()
    for dtype in (torch.float32, torch.bfloat16):
        m = model.to(dev, dtype)
        out = m(ids.to(dev)).logits[0].float().cpu()
        agree = (out.argmax(-1) == ref.argmax(-1)).float().mean().item()
        lp_ref, lp_out = ref.log_softmax(-1), out.log_softmax(-1)
        kl = (lp_ref.exp() * (lp_ref - lp_out)).sum(-1).mean().item()
        print(f"{str(dtype):15s} argmax agreement {agree:.4f}  mean KL(cpu||gpu) {kl:.2e}  max |dlogit| {(out - ref).abs().max():.3f}")
    model = model.to(dev, torch.bfloat16)

# Throughput (miner may be running, so this is a lower bound).
for n in (32, 64):
    torch.cuda.synchronize(dev)
    t0 = time.time()
    seqs = generate(tok, model, ["A solo piano melody in C major."], n, 512, 1.0, 0.98)
    torch.cuda.synchronize(dev)
    dt = time.time() - t0
    print(f"batch {n}: {n * 512 / dt:.0f} tok/s ({dt:.1f}s), mean len {sum(map(len, seqs)) / n:.0f}")
