"""Text-token budget helpers (Llama 3.2 tokenizer, as used by MIDI-LLM).

The tokenizer is the original ``tokenizer.json`` of meta-llama/Llama-3.2-1B (gated: needs Meta's
licence on Hugging Face). Scripts look for it in the HF cache or take ``--tokenizer PATH``.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["find_tokenizer"]


def find_tokenizer() -> str | None:
    """Path of the newest cached meta-llama/Llama-3.2-1B tokenizer.json, or None."""
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    hits = sorted(hub.glob("models--meta-llama--Llama-3.2-1B/snapshots/*/tokenizer.json"))
    return str(hits[-1]) if hits else None
