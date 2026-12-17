#!/bin/bash
#SBATCH -J gen_eval
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|lovelace"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.log
# Generate (greedy + 4 samples) with every end-of-epoch checkpoint of a run, then score them (PLAN.md 评测).
#   sbatch -J ev_l1_full train/jobs/gen_eval.sbatch l1_full data/sft/l1_v0.jsonl
#   sbatch -J ev_mt_shared train/jobs/gen_eval.sbatch mt_shared data/sft/mt_v0.jsonl --ids-from data/sft/mt_mido_v0.jsonl
# A run trained on several token files (S5d: L1 + MT + replay): the files to generate from, comma-separated, each
# generated and scored on its own (L1 val, then MT val; the replay file has val loss only: leave it out). Only the
# checkpoints at the end of some epochs: --epochs (an extra argument, or EPOCHS="1 2" in the environment), e.g. the
# main result first (train/jobs/submit_s5d.sh submits these):
#   sbatch -J ev3_r10 train/jobs/gen_eval.sbatch sft_v0_r10 data/sft/l1_v0_rest.jsonl,data/sft/mt_v0_rest.jsonl --epochs 3
#   sbatch -J ev12_r10 train/jobs/gen_eval.sbatch sft_v0_r10 data/sft/l1_v0_rest.jsonl,data/sft/mt_v0_rest.jsonl --epochs 1 2
# Extra arguments go to train/generate.py. Files that already exist are skipped, so a resubmission continues.
# Output: runs/<run>/gen_ep<k>_<tag>_{greedy,sample}.jsonl; runs/<run>/metrics.md (one token file) or
# runs/<run>/metrics_<tag>.md per token file (scripts/21_eval_sft.py: every file of that tag generated so far).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source train/jobs/env.sh
export HF_HUB_OFFLINE=1
RUN=$1
DATA=$2
shift 2
IFS=, read -ra FILES <<< "$DATA"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
for D in "${FILES[@]}"; do
  for CK in $(ls -d "$CKPT_ROOT/$RUN"/checkpoint-* | sort -V); do
    for MODE in greedy sample; do
      python train/generate.py --data "$D" --run "runs/$RUN" --mode $MODE --adapter "$CK" --epoch-only \
          ${EPOCHS:+--epochs $EPOCHS} "$@"
    done
  done
done
for D in "${FILES[@]}"; do
  python scripts/21_eval_sft.py --run "runs/$RUN" --data "$D"
done
