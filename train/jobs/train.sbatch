#!/bin/bash
#SBATCH -J sft
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|lovelace"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.log
# One LoRA SFT run (PLAN.md S2-S5). From the repo root:
#   sbatch -J l1_full train/jobs/train.sbatch l1_full data/sft/l1_v0.jsonl
#   sbatch -J l1_q90  train/jobs/train.sbatch l1_q90  data/sft/l1_v0.jsonl --min-win-quant 0.9
#   sbatch -J mt_shared train/jobs/train.sbatch mt_shared data/sft/mt_v0.jsonl --ids-from data/sft/mt_mido_v0.jsonl
# Several token files (S5d), comma-separated (sft_lora.py then cuts every step into passes by length):
#   sbatch -J sft_v0_r10 train/jobs/train.sbatch sft_v0_r10 \
#       data/sft/l1_v0_rest.jsonl,data/sft/mt_v0_rest.jsonl,data/sft/replay_r10.jsonl
# Extra arguments go to train/sft_lora.py. Resubmit the same line to resume from the last checkpoint
# ($CKPT_ROOT/<run>); keep -t within the partition's MaxTime (scontrol show partition gpu).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source train/jobs/env.sh
export HF_HUB_OFFLINE=1
RUN=$1
DATA=$2
shift 2
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python train/sft_lora.py --data "$DATA" --run "runs/$RUN" --out-dir "$CKPT_ROOT/$RUN" "$@"
