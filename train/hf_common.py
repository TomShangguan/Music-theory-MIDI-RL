"""Torch / transformers helpers shared by the OSCAR scripts (train/sft_lora.py, train/generate.py,
train/check_midillm.py). Needs the training environment (requirements-train.txt) and, for anything that runs a
model, a GPU with native bf16 (OSCAR gpu partition: Ampere 3090/A5000/A5500/A40/A6000 or Ada L40S, i.e.
--constraint="ampere|lovelace"; its one Turing Quadro node has none).

Generation follows the original MIDI-LLM batch script (``generate_vllm.py``): token ids in, sampling with
temperature 1.0 / top-p 0.98 and no top-k, only ``ALLOWED_TOKEN_IDS`` may be generated. We add EOS to the
allowed set (PLAN 评测) unless ``allow_eos=False`` (the REST probe replicates the original exactly).
The original transformers script (``generate_transformers.py``) differs: no allowed set and transformers'
implicit top_k=50 -- we do not follow it.
"""

from __future__ import annotations

import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

import torch
from transformers import AutoModelForCausalLM, GenerationConfig, LogitsProcessor, LogitsProcessorList

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from relabel import sftdata  # noqa: E402
from relabel.sftfmt import BOS, EOS, PAD  # noqa: E402

MODEL_ID = "slseanwu/MIDI-LLM_Llama-3.2-1B"
ORIG_TEMPERATURE = 1.0
ORIG_TOP_P = 0.98
ORIG_N_OUTPUTS = 4
ORIG_MAX_TOKENS = 2046


def require_gpu() -> None:
    """Exit unless a CUDA GPU with native bf16 is visible (compute capability >= 8.0; the Turing cards of the gpu
    partition only emulate it, and torch.cuda.is_bf16_supported() counts emulation as support)."""
    if not torch.cuda.is_available():
        sys.exit("no CUDA GPU visible: run inside a GPU job (sbatch train/jobs/*.sbatch or interact -q gpu -g 1 -f ampere)")
    if torch.cuda.get_device_capability(0) < (8, 0):
        sys.exit(f"{torch.cuda.get_device_name(0)} has no native bf16: submit with --constraint=\"ampere|lovelace\"")


def env_info() -> dict:
    """GPU, driver, CUDA and library versions, host and Slurm job -- for env.json and the hand-over."""
    import tokenizers
    import transformers

    info = {"host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
            "python": platform.python_version(), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__}
    for mod in ("peft", "accelerate"):
        try:
            info[mod] = __import__(mod).__version__
        except ImportError:
            info[mod] = None
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_mem_gib=round(p.total_memory / 2**30, 1), capability=f"{p.major}.{p.minor}",
                    bf16_native=(p.major, p.minor) >= (8, 0))
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=30)
            info["driver"] = q.stdout.strip().splitlines()[0] if q.returncode == 0 and q.stdout.strip() else None
        except (OSError, subprocess.SubprocessError):
            info["driver"] = None
    return info


def env_line(info: dict) -> str:
    return (f"{info.get('gpu', 'no GPU')} | driver {info.get('driver')} | CUDA {info['cuda_runtime']} | "
            f"torch {info['torch']} | transformers {info['transformers']} | peft {info.get('peft')} | "
            f"host {info['host']} | job {info['slurm_job']}")


def resolve_model(model: str) -> str:
    """Local directory of ``model``: a directory as is, else the cached HF snapshot (never downloads -- download
    on the login node first: ``hf download slseanwu/MIDI-LLM_Llama-3.2-1B``)."""
    if Path(model).is_dir():
        return str(Path(model).resolve())
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(model, local_files_only=True)
    except Exception as e:  # LocalEntryNotFoundError and friends
        sys.exit(f"{model} is not in the HF cache ({os.environ.get('HF_HOME', '~/.cache/huggingface')}): "
                 f"download it on the login node first ({type(e).__name__})")


def neutral_generation_config() -> GenerationConfig:
    """Only the special ids: the model's own generation_config.json (do_sample, top_p, max_new_tokens, pad=EOS)
    must not leak into our explicit settings."""
    return GenerationConfig(bos_token_id=BOS, eos_token_id=EOS, pad_token_id=PAD)


def load_model(model: str = MODEL_ID, adapter: str | None = None, merge: bool = True):
    """MIDI-LLM in bf16 with SDPA on the GPU, in eval mode (+ a LoRA adapter, merged by default)."""
    path = resolve_model(model)
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa",
                                             device_map="cuda")
    if adapter:
        from peft import PeftModel

        m = PeftModel.from_pretrained(m, adapter)
        if merge:
            m = m.merge_and_unload()
    m.eval()
    causal_lm = m.get_base_model() if adapter and not merge else m  # generate() reads the causal LM's config
    causal_lm.generation_config = neutral_generation_config()
    return m


class AllowedTokens(LogitsProcessor):
    """Logits outside ``allowed`` -> -inf (what vLLM's ``allowed_token_ids`` does in the original batch script).
    Runs before temperature / top-p (transformers applies custom processors before the sampling warpers)."""

    def __init__(self, allowed: Sequence[int]):
        self.allowed = torch.tensor(sorted({int(x) for x in allowed}), dtype=torch.long)
        self.blocked: torch.Tensor | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        b = self.blocked
        if b is None or b.device != scores.device or b.numel() != scores.shape[-1]:
            b = torch.ones(scores.shape[-1], dtype=torch.bool, device=scores.device)
            b[self.allowed.to(scores.device)] = False
            self.blocked = b
        return scores.masked_fill(b, float("-inf"))


@torch.inference_mode()
def generate(model, prompts: Sequence[Sequence[int]], *, max_new_tokens: int | Callable[[int], int],
             sample: bool = False, k: int = 1, temperature: float = ORIG_TEMPERATURE, top_p: float = ORIG_TOP_P,
             top_k: int = 0, allow_eos: bool = True, batch_seqs: int = 64, seed: int = 0,
             log: Callable[[str], None] = print) -> tuple[list[tuple[int, int, list[int], bool]], dict]:
    """Batched generation from prompt id lists (left padding with PAD, longest prompts first).

    ``max_new_tokens``: an int, or a function of the padded prompt length of a batch (MT: fill to 2048).
    ``sample``: temperature / top-p / top-k sampling, ``k`` sequences per prompt; greedy otherwise (k = 1).
    Each batch is seeded with ``seed + batch index``. Returns ``([(prompt index, sample index, gen_ids, ended)],
    stats)`` with ``gen_ids`` cut after the first EOS (``sftdata.split_generation``).
    """
    if not sample and k != 1:
        raise ValueError("greedy decoding gives one sequence per prompt")
    proc = LogitsProcessorList([AllowedTokens(sftdata.allowed_ids(eos=allow_eos))])
    per_batch = max(1, batch_seqs // k)
    batches = sftdata.length_batches([len(p) for p in prompts], per_batch)
    out: list[tuple[int, int, list[int], bool]] = []
    t0, n_new = time.time(), 0
    every = max(1, len(batches) // 10)
    for b, idx in enumerate(batches):
        ids, mask = sftdata.pad_left([prompts[i] for i in idx])
        ids_t = torch.tensor(ids, dtype=torch.long, device="cuda")
        mask_t = torch.tensor(mask, dtype=torch.long, device="cuda")
        mnt = max_new_tokens(ids_t.shape[1]) if callable(max_new_tokens) else int(max_new_tokens)
        kw = dict(temperature=temperature, top_p=top_p, top_k=top_k) if sample else {}
        gc = GenerationConfig(max_new_tokens=mnt, do_sample=sample, num_return_sequences=k, bos_token_id=BOS,
                              eos_token_id=EOS, pad_token_id=PAD, **kw)
        torch.manual_seed(seed + b)
        res = model.generate(input_ids=ids_t, attention_mask=mask_t, generation_config=gc, logits_processor=proc)
        for j, row in enumerate(res[:, ids_t.shape[1]:].tolist()):
            gen, ended = sftdata.split_generation(row)
            n_new += len(gen)
            out.append((idx[j // k], j % k, gen, ended))
        if (b + 1) % every == 0 or b + 1 == len(batches):
            log(f"  batch {b + 1}/{len(batches)}: {len(out):,} sequences, {n_new:,} new tokens, "
                f"{time.time() - t0:.0f} s")
    secs = time.time() - t0
    stats = {"sequences": len(out), "new_tokens": n_new, "seconds": round(secs, 1),
             "tokens_per_s": round(n_new / secs, 1) if secs else None,
             "ended_with_eos": sum(1 for o in out if o[3]),
             "peak_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
    return out, stats
