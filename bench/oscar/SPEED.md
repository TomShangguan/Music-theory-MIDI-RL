# MIDI-LLM sampling speed on Oscar (vLLM)

Measured 2026-11-15 on one **NVIDIA L40S** (46 GB, driver 575.57.08) per run, `gpu-debug` partition, 4 CPU cores. Software: vLLM 0.11.0, torch 2.8.0+cu128, FlashInfer 0.3.1 (sampler only). Raw stats are in `speed/stats.jsonl`, one line per run.

## Headline

**The setting used for the benchmark:**
- FlashInfer sampler, async scheduling, `--fast_stop`;
- `max_num_seqs` 256, one engine per GPU;
- top_k 50 + top_p 0.98, temperature 1.0 (= HF `generate`'s sampling);
- 15 s stop rule, `max_tokens` 2046.

| | 1,002 samples (asked-for test) | 5,010 samples (steady state) |
|---|---|---|
| tokens/s | 9,701 | **8,581** |
| samples/s | 8.79 | **7.76** |
| mean generated tokens / sample | 1,103 | 1,106 |
| startup (python start → engine ready) | 35 s | 32 s |
| samples that hit `max_tokens` before 15 s | 16% | 15% |

Startup is 30–36 s with warm caches. It was 80 s the first time, which includes a 20 s `torch.compile` and the FlashInfer JIT build; both are cached in `~/.cache`.

**Projections** use the conservative steady-state rate of 7.76 samples/s at about 1,106 tokens per sample. Benchmark prompts with denser or sparser music change this in proportion to tokens per sample.

| samples | 1 L40S | 2 L40S (`gpu` partition max per user) | `gpu-debug`, 4 GPUs at once, ≤ 1 h jobs |
|---|---|---|---|
| 15,000 | 33 min | 17 min | 4 shards × 3,750: about 9 min |
| 120,000 | 4.3 h | 2.2 h | 8 shards × 15,000 (33 min each) in 2 waves: about 70 min |

For comparison:
- Local AMD GPU, hand-written KV-cache loop at batch 16: 0.57 samples/s. vLLM on an L40S is 13.6× faster.
- HF `generate` on the same L40S at batch 32 (`hf_ref.py`, no early stop, always 2,046 tokens): 2,425 tok/s, 1.19 samples/s.

## All runs (1,002 samples unless noted)

Prompts are the 6 `bench/structure_outputs` captions × 167, with n = 1 per item. Every run uses the 15 s stop list (8,499 ids).
- **fast_stop:** the set-based stop check.
- **async:** vLLM `async_scheduling`.
- **2 procs:** two engines on one GPU, `gpu_mem` 0.44 each, items split in half. They start together behind a barrier, and rates are taken over the shared wall-clock time.

| run | sampler | top_k | fast_stop | async | max_num_seqs | tok/s | samples/s |
|---|---|---|---|---|---|---|---|
| s256 | torch | – | no | no | 256 | 3,621 | 3.12 |
| s256f | torch | – | yes | no | 256 | 5,126 | 4.65 |
| s512f | torch | – | yes | no | 512 | 4,885 | 4.37 |
| s1024f | torch | – | yes | no | 1024 | 5,076 | 4.47 |
| p2x256f | torch | – | yes | no | 2 procs × 256 | 5,342 | 4.72 |
| fi256f | FlashInfer | – | yes | no | 256 | 8,335 | 7.36 |
| fi512f | FlashInfer | – | yes | no | 512 | 7,917 | 7.00 |
| fi256fa | FlashInfer | – | yes | yes | 256 | 10,715 | 9.29 |
| fi256fa, repeat (logged as `s256fa`) | FlashInfer | – | yes | yes | 256 | 10,772 | 9.66 |
| nok_a256, third repeat | FlashInfer | – | yes | yes | 256 | 10,525 | 9.40 |
| fi512fa | FlashInfer | – | yes | yes | 512 | 10,255 | 9.29 |
| k50a256 | FlashInfer | 50, in SamplingParams | yes | yes | 256 | 3,443 | 3.06 |
| **lp_a256** | FlashInfer | 50, logits processor | yes | yes | 256 | **9,701** | **8.79** |
| lp_a512 | FlashInfer | 50, logits processor | yes | yes | 512 | 9,206 | 8.12 |
| p2xlp_a256 | FlashInfer | 50, logits processor | yes | yes | 2 procs × 256 | 9,100 | 8.15 |
| **lp_a256_5k** (5,010 samples) | FlashInfer | 50, logits processor | yes | yes | 256 | **8,581** | **7.76** |

What mattered:
1. **The stop-list check (+42%).** vLLM 0.11 scans `stop_token_ids` as a Python list for every sequence at every step; with 8,499 ids this costs about 30% of throughput. `--fast_stop` swaps in a frozenset.
2. **FlashInfer's top-p sampler (+63%).** The torch fallback sorts the full 183k-entry vocab every step. FlashInfer is not installed with vLLM 0.11 by default. It lives in `~/envs/fi_overlay`, and its JIT build needs `ninja` on `PATH` and `module load cuda/12.9.0-cinr`.
3. **Async scheduling (+29%).** It overlaps the CPU scheduler with the GPU step.
4. **Doing top-k as a logits processor** (`topk_logitsproc.py`, `torch.topk` mask). It keeps HF's top_k = 50 for a 9% cost. Passing `top_k=50` in `SamplingParams` sends FlashInfer down its combined top-k/top-p path instead, which was 2.8× slower.
5. **Neither bigger batches nor two engines per GPU helped.** `max_num_seqs` 512 or 1024 was 3–7% slower than 256 in every configuration. Two engines per GPU gained 4% without async and lost 6% with it.

## Sanity check against HF sampling

The full table is in `speed/sanity_lp_a256.txt`. It covers the 6 captions and the first 15 s, with notes cropped the same way for every source. Three sources are compared:
- **local:** `bench/structure_outputs`, HF on the local AMD GPU, 16 samples per caption, capped at 1,023 tokens.
- **hf_ref:** `bench/generate.py`'s `generate()` run unchanged on an L40S, 64 per caption, 2,046 tokens, cropped at the first onset after 15 s.
- **vllm:** `lp_a256`, 167 per caption.

| caption | notes/s in 0–10 s (local / hf_ref / vllm) | instruments in 0–10 s (local / hf_ref / vllm) | hit `max_tokens` before 15 s (hf_ref / vllm) |
|---|---|---|---|
| classical_organ | 10.6 / 8.0 / 9.2 | 1.94 / 1.34 / 1.53 | 0% / 1% |
| electronic | 27.0 / 22.4 / 24.2 | 3.88 / 3.42 / 3.41 | 8% / 10% |
| jazz_picnic | 29.5 / 30.7 / 27.2 | 5.69 / 5.44 / 5.46 | 28% / 26% |
| piano_ballad | 13.3 / 9.7 / 10.9 | 2.00 / 1.80 / 1.77 | 0% / 2% |
| pop_roadtrip | 30.5 / 31.3 / 30.5 | 5.00 / 4.61 / 4.68 | 50% / 48% |
| rock_pop | 22.0 / 26.6 / 26.4 | 3.94 / 3.84 / 3.96 | 17% / 11% |

- **Density:** vLLM vs hf_ref differences have mixed signs and are within about 2 standard errors. The 16-sample local set is noisier: rock_pop and electronic differ from both of the larger sets.
- **Instruments:** vLLM matches hf_ref within ±0.2 once top_k = 50 is used. Without top_k, vLLM had more instruments on all 6 captions, by 0.3 to 1.4. The cause is that HF `generate` adds `top_k=50` by default and the model's generation config doesn't override it.
- **Decoding:** 6 decoded samples (`anticipation.convert.events_to_midi`) have exactly as many `note_on` messages as note triples. Their MIDI lengths are 15.1–15.3 s, or 14.3–14.9 s for the two that hit `max_tokens`.
- **Format errors:** REST events `(t, 10000, 27512)` appear at the same rate in both. A misaligned sample, where one token in the wrong slot shifts every later triple, occurred in 1 of 1,002 vLLM samples (3 of 1,002 in k50a256) and 0 of 384 HF samples. The scorer should parse triples by token class rather than assume alignment.

## Open point for the benchmark

**15–16% of samples reach `max_tokens` = 2046 (682 notes) before 15 s.** These are dense, drum-heavy captions: up to half of pop_roadtrip samples. HF sampling shows the same rate, so this is the model, not vLLM. Such samples cover less than 15 s, which makes "every note satisfies X" constraints slightly easier to pass.

Options:
- raise `max_tokens` (`max_model_len` is 4096, so up to about 3,900 fits; the model was presumably trained near 2k MIDI tokens);
- score them on the time they cover;
- or flag `finish_reason == "length"` in results.
