#!/usr/bin/env python
"""A LoRA checkpoint of train/sft_lora.py merged into MIDI-LLM as a full model, for the teammate's RL and benchmark code
(bench/rl/grpo.py --model DIR, bench/oscar/gen_vllm.py --model DIR), which load a plain model folder.

  python train/merge_lora.py ADAPTER_DIR OUT_DIR \\
      --check data/sft/l1_v0_rest.jsonl,data/sft/mt_v0_rest.jsonl,data/sft/replay_r10.jsonl [--rows 8] [--tol 0.01]

Done as the teammate's bench/sft/merge_peft.py does it: the base model in fp32, the adapter merged by peft itself
(merge_and_unload), the result saved in bf16 like the base model (safetensors), with the base model's tokenizer next
to it. Needs the training environment (peft); run it on a GPU node (train/jobs/merge_sft.sbatch).

--check: the mean loss over the label positions (every id after the prompt, as in training: input_ids[n_prompt:])
on the first --rows val rows of each token file, all in fp32, for
  base     MIDI-LLM alone,
  adapter  MIDI-LLM + the adapter, not merged (what training and the earlier evaluations used),
  merged   the merged model read back from OUT_DIR,
plus, for information, the merged model run in bf16 (as vLLM runs it). Stops with an error unless merged is within
--tol (relative) of adapter on every file and over all rows, and the adapter changes the loss. When everything has
passed it writes OUT_DIR/MERGED_OK (the numbers, as JSON), which the RL and benchmark jobs check for.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
import hf_common as H  # noqa: E402

MAX_IDS = 2048  # the training files' rows are at most 2,048 ids (MT and replay fill up to it)


def check_rows(path: Path, n: int) -> list[dict]:
    """The first n val rows of a token file, in file order."""
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["split"] == "val" and len(r["input_ids"]) <= MAX_IDS:
                rows.append({"input_ids": r["input_ids"], "n_prompt": r["n_prompt"]})
                if len(rows) >= n:
                    break
    return rows


@torch.no_grad()
def loss_sums(model, rows: list[dict]) -> tuple[float, int]:
    """(summed cross-entropy over the label positions, number of label positions), one row at a time."""
    model.eval()
    total, count = 0.0, 0
    for r in rows:
        ids = torch.tensor([r["input_ids"]], dtype=torch.long, device="cuda")
        k = r["n_prompt"]
        logits = model(input_ids=ids).logits[0, k - 1:-1].float()
        total += float(F.cross_entropy(logits, ids[0, k:], reduction="sum"))
        count += ids.shape[1] - k
    return total, count


def losses(model, sets: dict[str, list[dict]]) -> dict[str, float]:
    """Mean loss per file and over all rows ("all")."""
    out, tot, cnt = {}, 0.0, 0
    for name, rows in sets.items():
        s, n = loss_sums(model, rows)
        out[name] = s / n
        tot, cnt = tot + s, cnt + n
    out["all"] = tot / cnt
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("adapter", help="LoRA checkpoint directory (adapter_config.json + adapter_model.safetensors)")
    ap.add_argument("out", help="output folder for the merged model (must not exist, or be empty)")
    ap.add_argument("--model", default=H.MODEL_ID)
    ap.add_argument("--check", required=True, help="comma-separated token files (data/sft/*.jsonl) with val rows")
    ap.add_argument("--rows", type=int, default=8, help="val rows per file")
    ap.add_argument("--tol", type=float, default=0.01, help="largest relative gap, merged vs adapter")
    a = ap.parse_args(argv)
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    H.require_gpu()
    t0 = time.time()
    adapter, out = Path(a.adapter), Path(a.out)
    if out.exists() and any(out.iterdir()):
        sys.exit(f"[merge] {out} exists and is not empty: remove it or pick another folder")
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    print(f"[merge] {H.env_line(H.env_info())}")
    print(f"[merge] adapter {adapter}: r {cfg['r']}, alpha {cfg['lora_alpha']}, on {sorted(cfg['target_modules'])}, "
          f"modules_to_save {cfg.get('modules_to_save')}")
    sets = {}
    for f in a.check.split(","):
        rows = check_rows(ROOT / f if not Path(f).is_absolute() else Path(f), a.rows)
        if not rows:
            sys.exit(f"[merge] no val rows in {f}")
        sets[Path(f).stem] = rows
    print("[merge] check rows: " + ", ".join(f"{k} {len(v)} rows / {sum(len(r['input_ids']) - r['n_prompt'] for r in v):,} "
                                         f"label ids" for k, v in sets.items()))

    path = H.resolve_model(a.model)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa").to("cuda")
    base = losses(model, sets)
    model = PeftModel.from_pretrained(model, str(adapter))
    n_lora = sum(1 for name, _ in model.named_modules() if name.endswith(".lora_A"))
    with_adapter = losses(model, sets)
    model = model.merge_and_unload()
    model.to(torch.bfloat16).save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(path).save_pretrained(out)
    print(f"[merge] merged {n_lora} adapted layers into {out} (bf16)")
    del model
    torch.cuda.empty_cache()
    if not n_lora:
        sys.exit("[merge] the checkpoint has no LoRA layers")

    merged = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32, attn_implementation="sdpa").to("cuda")
    after = losses(merged, sets)
    del merged
    torch.cuda.empty_cache()
    merged16 = AutoModelForCausalLM.from_pretrained(out, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    after16 = losses(merged16, sets)
    del merged16

    print(f"[merge] mean loss over the label positions (fp32; last column: the merged model run in bf16)")
    print(f"{'file':>14s} {'base':>9s} {'adapter':>9s} {'merged':>9s} {'gap':>8s} {'merged bf16':>12s}")
    bad = []
    for k in list(sets) + ["all"]:
        gap = (after[k] - with_adapter[k]) / with_adapter[k]
        print(f"{k:>14s} {base[k]:9.4f} {with_adapter[k]:9.4f} {after[k]:9.4f} {100 * gap:+7.3f}% {after16[k]:12.4f}")
        if abs(gap) > a.tol:
            bad.append(f"{k}: merged {after[k]:.4f} vs adapter {with_adapter[k]:.4f}")
    if abs(with_adapter["all"] - base["all"]) < 1e-3:
        bad.append("the adapter changes nothing")
    if bad:
        sys.exit("[merge] MERGE CHECK FAILED: " + "; ".join(bad))
    info = {"adapter": str(adapter.resolve()), "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
            "base_model": a.model, "base_path": path, "layers": n_lora, "rows_per_file": a.rows, "tol": a.tol,
            "loss": {"base": base, "adapter": with_adapter, "merged": after, "merged_bf16": after16},
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1)}
    (out / "MERGED_OK").write_text(json.dumps(info, indent=1) + "\n")
    print(f"[merge] merge check OK (every gap within {100 * a.tol:g}%); wrote {out / 'MERGED_OK'}; "
          f"{time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
