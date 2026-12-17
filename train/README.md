# train/: fine-tuning and generation on a GPU cluster

These scripts fine-tune MIDI-LLM with LoRA and generate from it. They run in the `midi-train` environment on a
Slurm cluster with a bf16 GPU (Ampere or newer; 24 GB is enough). Scoring and reports run on the CPU side, with
`scripts/21_eval_sft.py`, `22_compare_sft.py` and `23_degrade_check.py`. The `--dry-run` modes also run there,
without torch.

| File | What it does |
|---|---|
| `sft_lora.py` | LoRA training on one or more token files (`data/sft/*.jsonl`, comma-separated). Saves a checkpoint each epoch; resubmitting a run resumes it. |
| `generate.py` | Batch generation with the original model or a checkpoint, greedy or 4 samples → `runs/<run>/gen_*.jsonl`. |
| `check_midillm.py` | Checks against the original MIDI-LLM: tokenizer agreement and REST tokens. |
| `hf_common.py` | Shared torch code: model loading, allowed-token mask, batched generation. |
| `smoke_check.py`, `smoke_s5d_check.py` | Verdicts of the smoke-test jobs. |
| `sync.sh` | rsync between the CPU machine and the cluster: `bash train/sync.sh push\|pull\|push-rl <cluster-user>`. `push` sends the code and data the jobs need; `pull` brings `runs/` and `logs/` back; `push-rl` also sends the benchmark and RL code in `bench/`. The host is set in the script. |
| `merge_lora.py` | A LoRA checkpoint merged into MIDI-LLM as a full bf16 model, for the benchmark and RL code, which load a full model. It checks the merged model's loss against the adapter's. |
| `bench_v3_score.sh`, `bench_v3_persample.py`, `bench_v3_table.py` | Benchmark v3 on the CPU side: the scorer in `bench/` run unchanged on our outputs at 10, 20 and 30 s; one row per sample; several models' main numbers in one table. |
| `rl_report.py`, `rl_v3_report.py` | What the RL stages print for checking, and the RL report (a PDF in Chinese with its charts). |
| `jobs/env.sh` | Settings that every job sources: conda environment, `HF_HOME` (model cache) and `CKPT_ROOT` (checkpoints). Edit it for your cluster. |
| `jobs/*.sbatch` | Slurm jobs: `smoke`, `train`, `gen_eval` (generate and score each epoch's checkpoint), `gen_ckpt` (named checkpoints), `baseline` (original model), `test_eval` (held-out test set), `degrade` (caption → MIDI check), `merge_sft` and `merge_full` (merges), `bench_v3_original`, `rl_v3_tables`, `build_all` and `score_full` (full-data SFT), `seed_test_*` (prompts that give the first bar). Each file's header shows how to submit it. The other job files were one-off checks. |
| `jobs/rl_v3_sftv0.sh`, `jobs/full_v3.sh` | Benchmark v3 and RL from the SFT model and from the full-data SFT model, one subcommand per stage (see below). |

## Setup

From the repository root on the cluster:

```bash
conda create -y -n midi-train python=3.11 && conda activate midi-train
pip install -r requirements-train.txt
source train/jobs/env.sh
hf auth login && hf download slseanwu/MIDI-LLM_Llama-3.2-1B
mkdir -p logs
```

- Edit `train/jobs/env.sh` for your cluster before sourcing it.
- The jobs run with `HF_HUB_OFFLINE=1`, so download the model before submitting.
- Slurm writes job logs to `logs/`, and that folder has to exist before the first job.
- The token files in `data/sft/` are built on the CPU side. Copy them over, for example with `train/sync.sh push`.
- Each job's `#SBATCH` lines set the partition and the GPU types (`--constraint="ampere|lovelace"`). Adjust them
  for your cluster.
- Checkpoints go to `$CKPT_ROOT/<run>/checkpoint-<step>/`. Each is about 0.55 GB: a 180 MB fp32 adapter plus the
  optimizer state.

## Runs

```bash
sbatch train/jobs/smoke.sbatch           # 20-step test: training, stop and resume, generation
sbatch train/jobs/baseline.sbatch        # zero-shot baseline of the original model
# one run (resubmit the same line to resume), then generate and score every epoch's checkpoint
sbatch -J l1_full train/jobs/train.sbatch l1_full data/sft/l1_v0_rest.jsonl
sbatch -J ev_l1_full train/jobs/gen_eval.sbatch l1_full data/sft/l1_v0_rest.jsonl
# the final model: single-track + multi-track + 10% caption -> MIDI pairs in one run, scored after epoch 3
sbatch -J sft_v0_r10 train/jobs/train.sbatch sft_v0_r10 data/sft/l1_v0_rest.jsonl,data/sft/mt_v0_rest.jsonl,data/sft/replay_r10.jsonl
sbatch -J ev3_r10 train/jobs/gen_eval.sbatch sft_v0_r10 data/sft/l1_v0_rest.jsonl,data/sft/mt_v0_rest.jsonl --epochs 3
# caption -> MIDI check, and the held-out test set (generation only)
sbatch -J dg train/jobs/degrade.sbatch base sft_v0_r10/checkpoint-1383
sbatch -J te train/jobs/test_eval.sbatch sft_v0_r10/checkpoint-1383=data/sft/l1_test_rest.jsonl,data/sft/mt_test_rest.jsonl
```

Back on the CPU side, after `train/sync.sh pull`:

- score the test-set generations with `scripts/21_eval_sft.py --split test`;
- write the caption → MIDI report with `scripts/23_degrade_check.py report`.

## Benchmark v3 and RL

Benchmark v3 and RL (GRPO) run the teammate's code in `bench/` unchanged (`bench/v0`, `v1`, `v3`, `rl` and `oscar`).
`train/sync.sh push-rl` sends it to the cluster; the scripts here copy it into its run layout there, submit its jobs
and collect the results. The header of `jobs/rl_v3_sftv0.sh` lists the layout, the walltimes and how to resume. Our
runs used an earlier version of this code, from before the range study; the final `bench/` here has the same
scoring code and prompts, and adds the range study's options to `bench/rl/grpo.py` and `credit.py`.

```bash
sbatch train/jobs/merge_sft.sbatch               # the SFT model merged into MIDI-LLM (train/merge_lora.py)
bash train/jobs/rl_v3_sftv0.sh flashinfer        # login node, once, after bench/oscar/setup_env.sh: FlashInfer
bash train/jobs/rl_v3_sftv0.sh layout            # login node: checks, and the bench/ code into its run layout
bash train/jobs/rl_v3_sftv0.sh bench-start       # benchmark v3 for the SFT model: all 15,000 prompts (~70 min)
bash train/jobs/rl_v3_sftv0.sh bench-original    # the same for the original MIDI-LLM
bash train/jobs/rl_v3_sftv0.sh rl                # GRPO from the SFT model, an adapter every 10 steps
bash train/jobs/rl_v3_sftv0.sh bench-rl 200      # benchmark v3 for one RL step (200 and 390 were run)
bash train/jobs/rl_v3_sftv0.sh tables            # training tables (CPU job)
bash train/jobs/rl_v3_sftv0.sh collect           # logs, rollouts, tables and benchmark outputs -> runs/
```

`jobs/full_v3.sh` runs the same stages, plus `merge`, for the full-data SFT model. Back on the CPU side, after
`train/sync.sh pull`: `bash train/bench_v3_score.sh runs/bench_v3/<model> ...` scores the outputs,
`train/bench_v3_table.py` puts models side by side, `scripts/46_bench_v3_paired.py` gives paired bootstrap intervals
between two models, and `train/rl_v3_report.py` writes the RL report.

## Full-data SFT

The same data pipeline on every eligible file instead of a sample of 5,000 (111,079 files, 671,043 rows):

1. `sbatch train/jobs/build_all.sbatch all` builds the token files on a CPU node (`v0chk` first checks that the
   pipeline reproduces the 5,000-file data byte for byte). `scripts/39_full_data_report.py --tag all` checks and counts
   them, and `scripts/40_full_data_dups.py` looks for val or test windows repeated among the training rows.
2. Train with `jobs/train.sbatch` on `data/sft/{l1_all_rest,mt_all_rest,replay_all_r10}.jsonl` (1 epoch, 10,486 steps).
3. Generate with `jobs/gen_ckpt.sbatch` (val and test) and score with `jobs/score_full.sbatch`.
4. Benchmark v3 and RL with `jobs/full_v3.sh`.

## Conventions

- **Prompts.** The prompt is the original MIDI-LLM prompt, `input_ids[:n_prompt]` of the token file.
- **Allowed tokens.** Generation can only produce the original `ALLOWED_TOKEN_IDS` (anticipation events 0–55025,
  plus 128256) and the end token.
- **Sampling.** Temperature 1.0 and top-p 0.98 with no top-k, as in the original batch script.
- **Length.** Single-track windows get at most 300 new tokens. Multi-track windows and captions fill up to 2,048
  tokens in total, in whole (time, duration, note) triplets. The constraint benchmark follows its own rule instead:
  exactly 2,046 new tokens after the prompt, with top-k 50 (`--max-new-tokens 2046 --max-len 4096 --top-k 50`).
- **Generation files.** Each line is `{"id", "sample", "gen_ids", "eos"}`, and the settings are in
  `runs/<run>/gen_meta/`. Score single-track and multi-track files in separate `21_eval_sft.py` calls, because their
  ids can coincide. Use `--baseline` for the original model.
- **Loss.** It is computed on the label positions only (the MIDI tokens and the end token), so the 183K-wide
  logits of the prompt are never built. At start-up it is checked against the model's own loss. Val loss is measured
  at step 0 (the original model) and after every epoch.
- **Batches.** Each step has 64 rows of similar length, and the steps come in random order seeded by (seed, epoch),
  so a resumed run continues exactly. Train loss jumps with batch length, so judge learning by the val loss.
- **Several token files.** Each step is cut into passes of at most 10,000 tokens and 4,096 label tokens
  (`--micro-tokens`, `--micro-labels`). Every pass's loss is divided by the whole step's label tokens, which gives
  the same result as gradient accumulation. `train_log.jsonl` reports a val loss for each file.
