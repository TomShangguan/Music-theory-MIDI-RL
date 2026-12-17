#!/bin/bash
#SBATCH -J gen_ckpt
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|lovelace"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.log
# Generate (greedy + 4 samples per window, as gen_eval.sbatch / test_eval.sbatch) with NAMED checkpoints on the val or
# test windows. For runs whose checkpoints are not all ends of epochs (full-data build, 2026-12-06: sft_all_r10 saves
# every 500 steps and ends at ep1; sft_all_s1383_r10 ends at step1383): gen_eval.sbatch walks every checkpoint and
# test_eval.sbatch is test only. Arguments: val|test, then <run>/checkpoint-<step>=<token files, comma-separated>
# (checkpoint under $CKPT_ROOT). Val windows come from the run's own token files (their val rows = v0's), so the file
# tags match run_args.json, as scripts/22_compare_sft.py expects:
#   sbatch -J ev_all train/jobs/gen_ckpt.sbatch val \
#       sft_all_r10/checkpoint-<N>=data/sft/l1_all_rest.jsonl,data/sft/mt_all_rest.jsonl
#   sbatch -J te_all train/jobs/gen_ckpt.sbatch test \
#       sft_all_r10/checkpoint-<N>=data/sft/l1_test_rest.jsonl,data/sft/mt_test_rest.jsonl
# Output: runs/<run>/gen_<ep1|step<n>>_<tag>_{greedy,sample}.jsonl (+ gen_meta/); existing files are skipped, so a
# resubmission continues. Score with scripts/21_eval_sft.py (--split test for test), compare with 22_compare_sft.py.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source train/jobs/env.sh
export HF_HUB_OFFLINE=1
SPLIT=${1:?usage: sbatch train/jobs/gen_ckpt.sbatch val|test <run>/checkpoint-<step>=<files> ...}
shift
case $SPLIT in val|test) ;; *) echo "first argument: val or test, not $SPLIT"; exit 1 ;; esac
[ $# -ge 1 ] || { echo "usage: sbatch train/jobs/gen_ckpt.sbatch val|test <run>/checkpoint-<step>=<files> ..."; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
for SPEC in "$@"; do
  CKREL=${SPEC%%=*}
  DATA=${SPEC#*=}
  [ "$CKREL" != "$SPEC" ] || { echo "bad argument $SPEC (expected <run>/checkpoint-<step>=<files>)"; exit 1; }
  RUN=${CKREL%%/*}
  CK=$CKPT_ROOT/$CKREL
  [ -d "$CK" ] || { echo "bad argument $SPEC (no checkpoint directory $CK)"; exit 1; }
  IFS=, read -ra FILES <<< "$DATA"
  for D in "${FILES[@]}"; do
    for MODE in greedy sample; do
      echo "== $CKREL: $D ($SPLIT, $MODE)"
      python train/generate.py --data "$D" --split "$SPLIT" --run "runs/$RUN" --mode $MODE --adapter "$CK"
    done
  done
done
echo "== gen_ckpt done"
