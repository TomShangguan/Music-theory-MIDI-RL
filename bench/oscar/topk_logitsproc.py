"""Batch-wide top-k mask as a vLLM V1 logits processor (loaded by gen_vllm.py as "topk_logitsproc:TopKMask").

Same rule as HF's TopKLogitsWarper: keep every logit >= the k-th largest, set the
rest to -inf. vLLM applies argmax-invariant processors after temperature and right
before top-p sampling, so the order matches HF generate (temperature, top_k, top_p).
Doing top-k here lets vLLM's sampler run its fast top-p-only path; with top_k in
SamplingParams, FlashInfer's combined top-k/top-p path was ~3x slower on the
183k-entry vocabulary. k comes from MIDILLM_TOPK and applies to every request.
"""

import os

import torch
from vllm.v1.sample.logits_processor import LogitsProcessor


class TopKMask(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        self.k = int(os.environ.get("MIDILLM_TOPK", "50"))

    def is_argmax_invariant(self) -> bool:
        return True

    def update_state(self, batch_update) -> None:
        pass

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if self.k <= 0 or logits.shape[0] == 0 or self.k >= logits.shape[-1]:
            return logits
        kth = torch.topk(logits, self.k, dim=-1).values[:, -1:]
        return logits.masked_fill_(logits < kth, float("-inf"))
