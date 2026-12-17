# Note-list SFT: data, scoring and reports

This part of the repository builds the note-list SFT data, scores the note-list models, and runs the constraint
benchmark and GRPO on them. The code is in `relabel/` and `scripts/`, training in [`../train/`](../train/README.md)
and the tests in `../tests/`. The [top-level README](../README.md) describes the whole project.

## What it does

[MIDI-LLM](https://github.com/slSeanWU/MIDI-LLM) is Llama 3.2 1B with a MIDI vocabulary added. It writes music from
captions about style, mood and instruments, and that kind of output cannot be checked note by note. This part:

1. cuts 1–4-bar windows from the MidiCaps MIDI files and writes each window as exact note-by-note text, so the
   text and the MIDI agree note for note (a program writes the text, not a model);
2. fine-tunes MIDI-LLM with LoRA on these "note list → MIDI" pairs. About 10% of the training rows are
   MidiCaps' own caption → MIDI pairs, so the model keeps its original skill;
3. scores how closely the generated MIDI matches the note list;
4. scores the fine-tuned model on the constraint benchmark (key, pitch range, polyphony, intervals, instruments)
   and runs GRPO from it, with the code in `../bench/` unchanged.

```
single-track:  Play these notes on piano, 4/4 at 120 BPM, 2 bars. Bar 1: C4@1 (1), E4@2 (1), G4@3 (2). Bar 2: rest.
multi-track:   ... Bar 1: acoustic grand piano: C4@1 (1), E4@2 (1); electric bass (finger): C2@1 (2). Bar 2: rest.
```

`C4@1 (1)` means pitch C4 at beat 1, lasting 1 beat; positions are on a 1/16-note grid. The format is defined in
[`relabel/textfmt.py`](../relabel/textfmt.py) (single-track) and [`relabel/mtfmt.py`](../relabel/mtfmt.py)
(multi-track).

In file and run names, `l1` is single-track and `mt` is multi-track. `mido` is an alternative text format that
lists raw MIDI messages; the final model does not use it. `replay` means MidiCaps' own caption → MIDI pairs.

## Results

These numbers come from a held-out test set. It has 296 single-track and 267 multi-track windows, cut from a
separate sample of 100 files that was used for neither training nor model selection. Decoding is greedy, and the
brackets are bootstrap 95% intervals.

| | Single-track | Multi-track |
|---|---:|---:|
| Final model, note F1 | **90.0%** [87.4–92.7] | **93.0%** [90.8–94.9] |
| Final model, exact window | **74.0%** [68.9–79.1] | **56.6%** [50.9–62.5] |
| Trained on one window type only, note F1 / exact window | 88.4% / 70.3% | 91.2% / 44.6% |
| Original MIDI-LLM, note F1 | 0.6% | 0.3% |

- **Note F1** counts a note as correct when its onset, pitch and instrument all match.
- **Exact window** means every note is right, durations included, and nothing extra was written.
- Trained on all 111,079 eligible files for one epoch instead of 5,000 files for three, the model gets 99.0%
  (single-track) and 95.1% (multi-track) of the windows exactly right.

**Caption → MIDI.** This is MIDI-LLM's original task, tested on 200 captions from its evaluation set. The final
model's output is well-formed 88.5% of the time, against 98.0% for the original model. Time steps back of under
1 s are not counted as errors. Without the caption → MIDI training pairs, this rate fell to 10% or less.

**Constraint benchmark (v3).** 15,000 prompts, one sample each, scored on the first 20 s. Chance (in brackets)
checks the same output against another prompt's constraints. GRPO uses the recipe of `../bench/rl/` (reward on key
and range), 400 steps from the fine-tuned model on one L40S (7.1 h).

| At 20 s, % (chance) | Original MIDI-LLM | Fine-tuned | Fine-tuned + GRPO, step 390 |
|---|---:|---:|---:|
| All constraints met | 8.4 (7.4) | 14.0 (11.6) | **33.7** (13.8) |
| Key met | 7.5 (2.2) | 14.3 (4.5) | **96.7** (14.8) |
| Range met | 9.5 (9.3) | 14.6 (12.9) | **37.5** (16.8) |

- GRPO against the fine-tuned model, all constraints met: +19.8 points [19.0, 20.6] (paired bootstrap over
  prompts).
- The range gain comes from ranges with both a floor and a ceiling. Floors or ceilings alone are still met mostly
  by chance.
- The fine-tuned model trained on all 111,079 eligible files scores the same: 14.1% before GRPO and 33.6% after
  (step 390).
- The original model here comes from our own generation run. The results table in the top-level README uses
  another run of it, which scores 8.6% (7.7).

## Setup

There are two conda environments, both Python 3.11:

- **`midi-data`** handles data processing, scoring and tests on a CPU:
  `pip install -r requirements-data.txt`, then `python scripts/check_env.py`.
- **`midi-train`** handles training and generation on a GPU with bf16:
  `pip install -r requirements-train.txt`. It pins torch 2.8.0, transformers 4.57.1 and peft 0.17.1. The full
  freeze is in `train/requirements-train.lock.txt`.

## Data

Download these by hand:

- **MidiCaps** from [amaai-lab/MidiCaps](https://huggingface.co/datasets/amaai-lab/MidiCaps): `train.json` and
  `midicaps.tar.gz`.
- **MIDI-LLM's 896 evaluation IDs** from
  [`assets/evaluation_set_lakh_ids.txt`](https://github.com/slSeanWU/MIDI-LLM/blob/main/assets/evaluation_set_lakh_ids.txt).
  All of them are in MidiCaps' test split, which training never uses.
- **The Llama 3.2 `tokenizer.json`** (`meta-llama/Llama-3.2-1B`, gated), saved to the Hugging Face cache. It is
  used to count text tokens.

Put them here, relative to the repository root:

```
data/raw/midicaps/train.json                 MidiCaps captions and metadata, 168,385 lines
data/raw/midicaps/lmd_full/<0-f>/<md5>.mid   the MIDI files from midicaps.tar.gz
data/raw/midillm_eval_lakh_ids.txt           the 896 evaluation IDs
```

## Scripts

Run the scripts from the repository root in `midi-data`, in this order. The data scripts take `--limit N` for a
trial run:

```
check_env.py            environment smoke test
01_build_index.py       per-file index of all MidiCaps MIDI files
02_filter.py            file filter (train split, 4/4 present, no unclosed notes, 10 s-15 min, a non-drum track)
04_make_windows.py      single-track windows (1-4 bars, 4/4, constant tempo) from 5,000 sampled files
05_render_l1.py         single-track text, train/val split, checks -> data/out/l1_v0.jsonl
06_render_mido.py       the same windows in the mido format
12_make_windows_mt.py   multi-track windows from the same files
12_render_mt.py         multi-track text in both formats -> data/out/mt_v0.jsonl, mt_mido_v0.jsonl
20_build_sft.py         token files for MIDI-LLM -> data/sft/
21_eval_sft.py          score generations -> runs/<run>/metrics*.md
22_compare_sft.py       compare runs with paired bootstrap intervals
23_degrade_check.py     caption -> MIDI check
24_test_set_report.py   checks and report for the held-out test set
25_build_replay.py      caption -> MIDI training pairs from MidiCaps
26_sft_summary.py       summary PDF of the results
```

The later scripts score the constraint benchmark and GRPO runs, and make the reports. Several of them read outputs
from the cluster (`train/sync.sh pull`) or the benchmark code. Reports and slides marked (zh) are in Chinese:

```
27_bench_v0.py            benchmark v0 and v2 on our models: prompts for our generator, and scoring
28_bench_v0_report.py     report PDF: the original model and the SFT model on benchmark v0 (zh)
32_seed_test_items.py     prompts that give the first bar as text or as notes (seed test)
33_seed_test_score.py     seed test scoring
34_seed_test_repeat.py    seed test: does the model loop the given bar?
35_bench_repeat.py        the same loop check on benchmark outputs
36_seedtest_report.py     seed test report PDF (zh)
37_dataset_report.py      how the training data was made, PDF (zh)
38_dataset_slide.py       one slide: the training data (zh)
39_full_data_report.py    full-data SFT build: checks and counts
39_sft_slide.py           one slide: SFT results (--lang zh|en)
40_full_data_dups.py      full-data SFT: val and test windows repeated among the training rows
41_rl_slide.py            one slide: RL results (--lang zh|en)
42_oscar_usage.py         cluster GPU-hours by purpose and GPU model (sacct)
43_rl_train_by10.py       RL training log averaged over every 10 steps -> CSV
44_export_package.py      every generated MIDI file and every measurement in one folder and zip
45_compute_table.py       every cluster run with its hours
46_bench_v3_paired.py     benchmark v3: paired bootstrap intervals between two models
```

`27_bench_v0.py` and `28_bench_v0_report.py` belong to the first version of the benchmark. They stay because
`39_sft_slide.py` and `41_rl_slide.py` load them. The other scripts and jobs of benchmark v0 and v2, which the report
does not use, are not included. The scripts that run the benchmark use `../bench/` directly.

The scripts write `data/` (downloads and generated data), `runs/` (results), `docs/` (reports and slides) and
`logs/`. None of these are in the repository, and neither are model weights.

## Training and evaluation

Training and generation are described in [`train/README.md`](../train/README.md). The final model is LoRA on
MIDI-LLM: r 64, alpha 128, all linear layers, 3 epochs. The adapter weights are not in this repository.
`train/README.md` also covers benchmark v3, GRPO from the fine-tuned model and the full-data version.

Run the tests with `python -m pytest tests/` from the repository root. Tests that need the generated data are
skipped when it is missing.

## Limitations

- **No drums**, by choice for v0. It is not a technical limit: MIDI-LLM can write drums.
- **Narrow coverage**: 4/4 only, 1–4 bars, constant tempo, 1/16 grid (no triplets).
- **Caption → MIDI** is not fully back to the original: 88.5% well-formed against 98.0%. For captions, do not
  allow the end token.
- **Long or dense windows** are harder: 49% exact for 4-bar single-track windows, 5.6% for multi-track windows with
  8 or more parts.
- **Limited evaluation**: the test sets are small, and only LoRA was tried (no full fine-tuning comparison).
- **GRPO from the fine-tuned model** follows only ranges with both a floor and a ceiling, and its parts get
  narrower (median span 21 → 14 semitones at 20 s).
