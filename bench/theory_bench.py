"""MusicTheoryBench (m-a-p, 367 four-option questions) by likelihood scoring.

  python bench/theory_bench.py <midi|base> <device>
  python bench/theory_bench.py report

Three modes, all restricted to the Llama text vocabulary (MIDI ids masked):
  letter0  zero-shot, compare next-token logits of " A".." D" after "Answer:"
  letter5  same, with the 5 dev questions (answers shown) as few-shot examples
  option   zero-shot, mean log-prob of each option's text after "Answer:"
Writes bench/theory_bench_<model>.json with per-question predictions.
"""

import glob
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
DATA = ROOT / "mtb_data" / "data"
MODELS = {"midi": "slseanwu/MIDI-LLM_Llama-3.2-1B", "base": "unsloth/Llama-3.2-1B"}
TEXT_VOCAB = 128256  # Llama-3 vocab; MIDI-LLM appends AMT tokens after this
LETTERS = "ABCD"


def rows(split):
    import pyarrow.parquet as pq
    return pq.read_table(glob.glob(str(DATA / f"{split}-*.parquet"))[0]).to_pylist()


def question(r, with_answer=False):
    s = r["stem"].strip()
    if r.get("abc_score"):
        s += "\n" + r["abc_score"].strip()
    s += "\n" + "\n".join(f"{k}. {r['options'][k]}" for k in LETTERS) + "\nAnswer:"
    return s + (f" {r['answer']}\n\n" if with_answer else "")


def run(name, device):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    model = AutoModelForCausalLM.from_pretrained(MODELS[name], dtype=dtype).to(device).eval()
    letter_ids = [tok.encode(" " + c, add_special_tokens=False)[0] for c in LETTERS]
    test, dev = rows("test"), rows("dev")
    head = test[0]["instruction"].strip() + ".\n\n"
    shots = head + "".join(question(r, True) for r in dev)

    @torch.no_grad()
    def logprobs(text):
        ids = tok(text, return_tensors="pt").input_ids.to(device)
        logits = model(ids).logits[0, :, :TEXT_VOCAB].float()
        return ids[0], torch.log_softmax(logits, -1)

    out, t0 = [], time.time()
    for i, r in enumerate(test):
        q = question(r)
        rec = {"id": r["id"], "subject": r["subject"], "answer": r["answer"]}
        for mode, prefix in (("letter0", head), ("letter5", shots)):
            _, lp = logprobs(prefix + q)
            rec[mode] = LETTERS[int(lp[-1, letter_ids].argmax())]
        n_ctx = len(tok(head + q).input_ids)
        scores = []
        for k in LETTERS:
            ids, lp = logprobs(head + q + " " + r["options"][k])
            tgt = ids[n_ctx:]
            scores.append(float(lp[n_ctx - 1:-1].gather(1, tgt[:, None]).mean()) if len(tgt) else -1e9)
        rec["option"] = LETTERS[max(range(4), key=scores.__getitem__)]
        out.append(rec)
        if i % 25 == 0:
            print(f"{name} {i}/{len(test)} {time.time() - t0:.0f}s", flush=True)
    (ROOT / f"theory_bench_{name}.json").write_text(json.dumps(out, indent=0))
    print(f"{name} done in {time.time() - t0:.0f}s")


def report():
    from collections import Counter
    for f in sorted(ROOT.glob("theory_bench_*.json")):
        recs = json.loads(f.read_text())
        print(f"\n{f.stem}  (n={len(recs)})")
        for mode in ("letter0", "letter5", "option"):
            parts = []
            for sub in ("all", "knowledge", "reasoning"):
                rs = [r for r in recs if sub == "all" or r["subject"] == sub]
                parts.append(f"{sub} {100 * sum(r[mode] == r['answer'] for r in rs) / len(rs):5.1f}%")
            dist = Counter(r[mode] for r in recs)
            print(f"  {mode:8s} " + "  ".join(parts) + f"   picks {dict(sorted(dist.items()))}")


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else run(sys.argv[1], sys.argv[2])
