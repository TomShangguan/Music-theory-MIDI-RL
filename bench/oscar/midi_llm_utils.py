"""Constants copied from MIDI-LLM/midi_llm/utils.py (that module needs torch and
exits without anticipation, so only the numbers are copied here)."""

AMT_GPT2_BOS_ID = 55026
LLAMA_VOCAB_SIZE = 128256
LLAMA_MODEL_NAME = "meta-llama/Llama-3.2-1B"

# MIDI tokens are in the extended vocabulary range
ALLOWED_TOKEN_IDS = list(range(LLAMA_VOCAB_SIZE, LLAMA_VOCAB_SIZE + AMT_GPT2_BOS_ID))
