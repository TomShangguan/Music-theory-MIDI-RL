"""MIDI-tokens-only mask as a vLLM V1 logits processor (loaded by grpo.py as "midi_logitsproc:MidiOnly").

It replaces SamplingParams.allowed_token_ids, which fails with LoRA in vLLM 0.11: LoRA pads the logits
with 256 extra vocabulary columns (lora_extra_vocab_size, which must be 256 or 512), while the
allowed-token mask has the base vocabulary width (183,286 vs 183,542).
Same effect as allowed_token_ids = range(128256, 128256 + 55026): every other column is set to -inf.
Not argmax-invariant, so vLLM applies it with the other non-invariant processors, before temperature,
like allowed_token_ids; top-k (topk_logitsproc) and top-p then follow as in the benchmark.
"""

import torch
from vllm.v1.sample.logits_processor import LogitsProcessor

LO, HI = 128256, 128256 + 55026      # midi_llm_utils: LLAMA_VOCAB_SIZE, + AMT_GPT2_BOS_ID


class MidiOnly(LogitsProcessor):
    def __init__(self, vllm_config, device, is_pin_memory):
        pass

    def is_argmax_invariant(self) -> bool:
        return False

    def update_state(self, batch_update) -> None:
        pass

    def apply(self, logits: torch.Tensor) -> torch.Tensor:
        if logits.shape[0]:
            logits[:, :LO] = float("-inf")
            logits[:, HI:] = float("-inf")
        return logits
