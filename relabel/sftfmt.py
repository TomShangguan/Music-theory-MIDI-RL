"""SFT token format for MIDI-LLM: one text -> MIDI training example (PLAN.md section 1 "SFT 规范", task S0).

MIDI-LLM (``slseanwu/MIDI-LLM_Llama-3.2-1B``) is Llama 3.2 1B with anticipation's MIDI vocabulary appended
after the 128,256 Llama ids. One example is the original inference prompt, the target MIDI tokens and an
end token::

    input_ids = [BOS] + tok(SYSTEM + text + " ") + [MIDI_BOS]           # prompt: n_prompt ids
              + [LLAMA_VOCAB_SIZE + e for e in midi_to_events(.mid)]     # target MIDI tokens
              + [EOS]                                                    # ours: stop after the window

* ``tok`` is the Llama 3.2 tokenizer without special tokens; ``[BOS] + tok(s)`` is what the tokenizer's
  default call returns (its post-processor puts ``<|begin_of_text|>`` in front). Together this is MIDI-LLM's
  ``generate_transformers.py`` prompt: system prompt + description + one space (the original's comment:
  "consistent with training"), then ``AMT_GPT2_BOS_ID`` (= ``MIDI_BOS``, anticipation's ``AUTOREGRESS``).
  The whole string is tokenized at once: the system prompt's trailing space merges into the text's first
  word (``"Ġdescription", ":", "ĠA"``), so tokenizing the pieces separately would give different ids.
* MIDI tokens: anticipation's arrival-time events, three per note -- (time, duration, note); time and duration
  in 10 ms, note = instrument * 128 + pitch with instrument = GM program (128 = drums) -- each shifted by
  ``LLAMA_VOCAB_SIZE``. The order is anticipation's own (time ascending; ties by program, then pitch).
* ``EOS`` (128001, ``<|end_of_text|>``, the model config's eos) is not in the original, which never stops;
  our targets are 1-4 bars, and RL will rely on it too.
* labels (``labels_for``): ``IGNORE_INDEX`` on the prompt (MIDI_BOS included); MIDI tokens and EOS count.
* ``pad_rest=True`` inserts anticipation's REST events like AMT's own training data
  (``anticipation.ops.pad``: a ``(time, 0, REST)`` triplet for every second without an onset, up to the last
  onset). Off by default; S1 decides from the original model's generations (PLAN).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

from anticipation import ops
from anticipation.convert import midi_to_events
from anticipation.vocab import AUTOREGRESS

__all__ = [
    "SYSTEM",
    "LLAMA_VOCAB_SIZE",
    "BOS",
    "EOS",
    "PAD",
    "MIDI_BOS",
    "MAX_LEN",
    "IGNORE_INDEX",
    "load_tokenizer",
    "prompt_text",
    "prompt_ids",
    "midi_ids",
    "build_example",
    "labels_for",
]

SYSTEM = "You are a world-class composer. Please compose some music according to the following description: "
LLAMA_VOCAB_SIZE = 128_256  # Llama 3.2 ids; MIDI-LLM id = LLAMA_VOCAB_SIZE + anticipation id
BOS = 128_000  # <|begin_of_text|>
EOS = 128_001  # <|end_of_text|> -- appended after the target (ours)
PAD = 128_009  # <|eot_id|>: padding in training, as in the original (labels IGNORE_INDEX)
MIDI_BOS = LLAMA_VOCAB_SIZE + AUTOREGRESS  # 183,282: the original's AMT_GPT2_BOS_ID, last prompt token
MAX_LEN = 2048  # MIDI-LLM context; every v0 example fits, nothing is truncated or packed
IGNORE_INDEX = -100

assert MIDI_BOS == 183_282, MIDI_BOS


def load_tokenizer(path: str | os.PathLike | None = None):
    """The Llama 3.2 ``tokenizers.Tokenizer`` (default: ``relabel.tokens.find_tokenizer()``, the HF cache)."""
    from tokenizers import Tokenizer

    from relabel.tokens import find_tokenizer

    path = path or find_tokenizer()
    if not path or not Path(path).exists():
        raise FileNotFoundError("Llama 3.2 tokenizer.json not found: download the meta-llama/Llama-3.2-1B "
                                "tokenizer files into the HF cache or pass a path")
    return Tokenizer.from_file(str(path))


def _encode(tokenizer, s: str) -> list[int]:
    """Ids of ``s`` without special tokens; a ``tokenizers.Tokenizer`` or a transformers tokenizer."""
    enc = tokenizer.encode(s, add_special_tokens=False)
    return list(enc.ids if hasattr(enc, "ids") else enc)


def prompt_text(text: str) -> str:
    """The prompt string: system prompt + description + one space."""
    return SYSTEM + text + " "


def prompt_ids(text: str, tokenizer) -> list[int]:
    """``[BOS] + tok(SYSTEM + text + " ") + [MIDI_BOS]`` -- what MIDI-LLM is given at inference."""
    return [BOS] + _encode(tokenizer, prompt_text(text)) + [MIDI_BOS]


def midi_ids(midi_path: str | os.PathLike, pad_rest: bool = False) -> list[int]:
    """Target MIDI tokens of a ``.mid`` file as MIDI-LLM ids (no EOS); see the module docstring."""
    events = midi_to_events(str(midi_path))  # anticipation wants a str (anything else is taken as a MidiFile)
    if pad_rest:
        events = ops.pad(events)
    return [LLAMA_VOCAB_SIZE + e for e in events]


def build_example(text: str, midi_path: str | os.PathLike, tokenizer,
                  pad_rest: bool = False) -> tuple[list[int], int]:
    """``(input_ids, n_prompt)``: prompt + target MIDI tokens + EOS; the first ``n_prompt`` ids are the prompt.

    Nothing is truncated: callers check ``len(input_ids) <= MAX_LEN``.
    """
    prompt = prompt_ids(text, tokenizer)
    return prompt + midi_ids(midi_path, pad_rest) + [EOS], len(prompt)


def labels_for(input_ids: Sequence[int], n_prompt: int) -> list[int]:
    """Training labels: ``IGNORE_INDEX`` on the prompt, the ids themselves on MIDI tokens and EOS."""
    if not 0 < n_prompt <= len(input_ids):
        raise ValueError(f"n_prompt={n_prompt} out of range for {len(input_ids)} ids")
    return [IGNORE_INDEX] * n_prompt + [int(x) for x in input_ids[n_prompt:]]
