"""HF-transformers reference samples on the same GPU, via bench/generate.py's generate() unchanged.

  python hf_ref.py REF_DIR OUT.jsonl [n_per_caption=64] [max_new=2046] [batch=32]

REF_DIR holds copies of bench/generate.py (as REF_DIR/bench/generate.py) and
MIDI-LLM/midi_llm (as REF_DIR/MIDI-LLM/midi_llm). Output uses gen_vllm.py's
jsonl format, cropped at the first onset after 15 s, so sanity.py reads both.
"""

import json
import sys
import time
from pathlib import Path

ref, out = Path(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 64
max_new = int(sys.argv[4]) if len(sys.argv) > 4 else 2046
batch = int(sys.argv[5]) if len(sys.argv) > 5 else 32
sys.path.insert(0, str(ref / "bench"))

import torch  # noqa: E402
from generate import MODEL, generate  # noqa: E402
from transformers import AutoTokenizer, AutoModelForCausalLM  # noqa: E402

prompts = {p.name[: -len(".prompt.txt")]: p.read_text().strip()
           for p in sorted((Path(__file__).parent / "structure_outputs").glob("*.prompt.txt"))}
tok = AutoTokenizer.from_pretrained(MODEL, pad_token="<|eot_id|>")
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
with open(out, "w") as f:
    for name, text in prompts.items():
        k = 0
        while k < n:
            b = min(batch, n - k)
            t0 = time.time()
            for seq in generate(tok, model, [text], b, max_new, 1.0, 0.98):
                # crop like the vLLM stop rule: drop the first note with onset > 15.00 s and everything after
                cut = next((i for i in range(0, len(seq), 3) if seq[i] < 10000 and seq[i] > 1500), len(seq))
                toks = seq[:cut]
                f.write(json.dumps({"id": f"{name}_{k}", "sample": 0, "tokens": toks, "n_tokens": len(toks),
                                    "n_generated": len(seq),
                                    "finish_reason": "stop" if cut < len(seq) else "length"}) + "\n")
                k += 1
            print(f"{name}: {k}/{n} ({time.time() - t0:.0f}s)", flush=True)
