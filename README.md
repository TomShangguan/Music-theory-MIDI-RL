# Verifiable Music-Theory Rewards for Text-to-MIDI Models

Final project for Brown CSCI 2470 (Fall 2026) by Xuyan Huang, Zhuyue Zhang and Ziheng Shangguan.

Text-to-MIDI models learn from captions that describe a piece in general terms: a genre, a mood, the instruments,
often the key and the tempo. When a user asks for something exact, for example a piano part that stays between C4
and C6, [MIDI-LLM](https://github.com/slSeanWU/MIDI-LLM) mostly ignores the request. A program can check requests
like this on the generated notes, so we use the checks twice: to measure the problem, and as rewards for
reinforcement learning. This repository holds the code and the results of the final report:

- **Benchmark.** 15,000 prompts that add exact requests about key, pitch range, polyphony and intervals to MidiCaps
  captions. Every request is checked on the notes, by stop time and against a chance level.
- **SFT data from real MIDI, without editing a note.** *Constraint SFT* labels real clips with the constraints they
  already satisfy. *Note-list SFT* writes 1–4-bar windows of real clips out as exact note lists.
- **GRPO with per-note credit.** The checks are the reward, and the blame for a broken constraint goes to the notes
  that broke it. The same recipe runs from the base model and from both SFT models.
- **CLaMP 3 evaluation.** Does the music still match its caption once it follows the constraints?

The share of prompts with every request met at 20 s rises from 8.6% for MIDI-LLM to 33.7% after note-list SFT and
GRPO. Key is learned from every starting model. Pitch range is clearly learned only from the note-list model: the
other models do not read the range sentence at all, so RL has nothing to strengthen.

## Results

Benchmark pass rates (%) on all 15,000 prompts, one sample each, chance in parentheses. A model writes 2,046 tokens
per prompt; the output is cut at a stop time, and every constraint is checked on the notes that remain. Chance is
the rate at which the same outputs meet the values of another prompt, so only the part above chance shows that a
model follows the request. GRPO rows are step 390 of the same recipe.

| Model | All met, 10 s | All met, 20 s | All met, 30 s | Key, 20 s | Range, 20 s | Limit 1, 20 s | Instr., 20 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| MIDI-LLM (base) | 11.4 | 8.6 (7.7) | 7.6 | 8.2 (2.6) | 9.6 (9.2) | 2.9 | 38.3 |
| Constraint SFT | 22.6 | 18.0 (11.0) | 15.5 | 37.2 (6.2) | 13.4 (13.4) | **54.6** | 40.1 |
| Note-list SFT | 17.2 | 14.0 (11.6) | 11.8 | 14.3 (4.5) | 14.6 (12.9) | 15.6 | 29.0 |
| Base + GRPO | 24.6 | 20.6 (8.9) | 19.3 | 97.6 (13.2) | 12.7 (9.2) | 1.4 | 42.6 |
| Constraint SFT + GRPO | 30.3 | 24.4 (10.5) | 22.3 | **98.5** (11.8) | 15.5 (14.1) | 46.4 | **45.7** |
| Note-list SFT + GRPO | **38.3** | **33.7** (13.8) | **31.2** | 96.7 (14.8) | **37.5** (16.8) | 13.4 | 31.4 |

Limit 1: each instrument plays one note at a time. Instr.: every instrument named in the caption plays at least 8
notes (chance about 11). Banned intervals and the limit of 4 vs 8 notes stay at chance for every model. The
note-list rows are compared with a separate run of the base model, which scores 8.4 (7.4) at 20 s.

What the experiments show:

- **Key** reaches 97–99% from every start, with or without SFT. Nearly every MidiCaps caption names a key.
- **Range** is clearly learned only from note-list SFT: 14.6% → 37.5% (chance 16.8%). The gain is in ranges with
  both a floor and a ceiling, where parts now move with the requested limits (correlation +0.69). One-sided limits
  are met mostly by chance, and parts get narrower (median span 21 → 14 semitones).
- **Why range is hard.** A probe on 400 real clips swaps the range sentence for one that the clip breaks and
  measures how much pitch probability moves into the new range. Up to about 70 points could move; 0.06 move in the
  base model, 0.02 after constraint SFT and 0.17 after GRPO from it. A swapped key moves 30–37 points after GRPO.
  Training on pairs of prompts with disjoint ranges raises range from 14.1% (chance 13.9%) to 19.7% (chance 13.0%),
  at a cost to the constraints that earn no reward.
- **What the recipe needs** (ablations on an earlier version of the benchmark). Without per-note credit, RL
  unlearns key (25.6% → 6.6%). Without the chance term, the model learns to avoid every interval, not just the
  banned one. With a reward on the whole 2,046 tokens instead of stops at 10, 20 and 30 s, it gives up the limit of
  one note.
- **Cost.** The CLaMP 3 match to the caption of note-list SFT + GRPO falls from 6.4 to 5.3 when the constraint
  sentences are added to the prompt; the base model and the two SFT models change by 0.3 or less.


## Setup

- **Model:** [`slseanwu/MIDI-LLM_Llama-3.2-1B`](https://huggingface.co/slseanwu/MIDI-LLM_Llama-3.2-1B) from Hugging
  Face. `bench/` also expects the [MIDI-LLM](https://github.com/slSeanWU/MIDI-LLM) repository next to this one, as
  `../MIDI-LLM`.
- **Data:** [MidiCaps](https://huggingface.co/datasets/amaai-lab/MidiCaps), `train.json` and the MIDI files in
  `midicaps.tar.gz` ([`scripts/README.md`](scripts/README.md#data) says where to put them). The stripped captions and
  the benchmark prompts are already in the repository.
- **Environments,** all Python 3.11:
  - CPU, for the note-list data, scoring, reports and tests: `pip install -r requirements-data.txt`;
  - GPU, for SFT and note-list generation: `pip install -r requirements-train.txt` (torch 2.8.0, transformers
    4.57.1, peft 0.17.1);
  - GPU, for benchmark sampling and GRPO: vLLM 0.11.0 with torch 2.8.0, set up by `bench/oscar/setup_env.sh`
    ([`bench/oscar/README.md`](bench/oscar/README.md));
  - CLaMP 3 and FluidSynth for `eval/`, set up by `eval/setup_clamp3.sh`.
- **Hardware:** every job used one GPU (L40S, A40 or A5000) on Brown's Oscar cluster under Slurm. A benchmark run
  takes about an hour, an RL run four to seven hours. The job scripts hold Oscar's partitions and paths; change them
  for another cluster.

## Running it

The folder READMEs have the commands. In the order of the report:

1. **Benchmark.** The prompts are in `bench/v3/main.jsonl`. Sample a model with `bench/v3/bench_v3_job.sh`, or with
   `bench/rl/bench_adapter_job.sh` for an RL adapter, and score it with `python bench/v3/score.py --tag NAME
   --outputs ...` (`bench/v3/SPEC.md`, "Scoring").
2. **Constraint SFT.** Build the rows with `bench/sft/build_sft_v5_job.sh`, train one pass with
   `bench/sft/train_job.sh` (2,409 steps) and merge the adapter with `bench/sft/merge_peft.py`.
3. **Note-list SFT.** `scripts/01`–`25` build the data ([`scripts/README.md`](scripts/README.md)),
   `train/jobs/train.sbatch` trains it (3 epochs, 1,383 steps) and `train/jobs/merge_sft.sbatch` merges it
   ([`train/README.md`](train/README.md)).
4. **GRPO.** `bench/rl/rl_job.sh` with the settings in `bench/rl/runs/rl_v3_keyrange/args.json` and `--model` set to
   the merged starting model. For the note-list model, `train/jobs/rl_v3_sftv0.sh` runs every stage.
5. **CLaMP 3.** `bash eval/submit_all.sh RUN MODEL_NAME MODEL_PATH` for a merged model
   ([`eval/README.md`](eval/README.md)).


## Authors

- **Xuyan Huang** proposed the project and built the benchmark, the constraint SFT data and the GRPO training
  (`bench/`).
- **Ziheng Shangguan** built the note-list data set, wrote the SFT training code used for both SFT models, trained
  the note-list models and ran GRPO from them (`relabel/`, `scripts/`, `train/`, `tests/`).
- **Zhuyue Zhang** generated model samples and evaluated them with CLaMP 3, and wrote the scoring pipeline and the
  MIDI-to-audio renderer for that evaluation (`eval/`).

Large language models and coding agents, mainly Claude Code, assisted with code, cluster jobs, analysis and writing.
The research idea, the problem and the method design are the authors'; the report's AI use statement has the
details.

## Sources and licences

- [MidiCaps](https://huggingface.co/datasets/amaai-lab/MidiCaps) ([arXiv:2406.02255](https://arxiv.org/abs/2406.02255);
  its dataset card gives the licence as CC BY-SA 4.0), built on the
  [Lakh MIDI Dataset](https://colinraffel.com/projects/lmd/). CC BY-SA also applies to the stripped captions and
  the prompt sets built from them.
- [MIDI-LLM](https://github.com/slSeanWU/MIDI-LLM) (its model card gives the licence as the Llama 3.2 Community
  License) and its MIDI tokenizer [anticipation](https://github.com/jthickstun/anticipation).
- [CLaMP 3](https://github.com/sanderwood/clamp3) for the caption match, and [vLLM](https://github.com/vllm-project/vllm)
  for sampling.
