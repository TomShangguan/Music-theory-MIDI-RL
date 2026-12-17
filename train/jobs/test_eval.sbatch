#!/bin/bash
#SBATCH -J test_eval
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|lovelace"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x_%j.log
# S5 final (PLAN.md S5a / S5d): the S5a test set, used once, at the very end -- nothing is chosen on it. Generation
# only (greedy + 4 samples per window, as gen_eval.sbatch); scoring on the Mac after a pull:
# scripts/21_eval_sft.py --split test and scripts/22_compare_sft.py --split test.
# Arguments: <run>/checkpoint-<step>=<token files, comma-separated> (checkpoint under $CKPT_ROOT), or
# base=<token files> for the original model (no adapter; written to runs/baseline/), e.g.
#   sbatch -J te_sft train/jobs/test_eval.sbatch \
#       sft_v0_r10/checkpoint-1383=data/sft/l1_test_rest.jsonl,data/sft/mt_test_rest.jsonl
#   sbatch -J te_ref train/jobs/test_eval.sbatch l1_full_shuf/checkpoint-672=data/sft/l1_test_rest.jsonl \
#       mt_full/checkpoint-576=data/sft/mt_test_rest.jsonl
#   sbatch -J te_base train/jobs/test_eval.sbatch base=data/sft/l1_test_rest.jsonl,data/sft/mt_test_rest.jsonl
# Output: runs/<run>/gen_ep<k>_{l1testrest,mttestrest}_{greedy,sample}.jsonl (+ gen_meta/); for base:
# runs/baseline/gen_base_{l1testrest,mttestrest}_{greedy,sample}.jsonl, scored with 21_eval_sft.py --baseline.
# Existing files are skipped, so a resubmission continues.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source train/jobs/env.sh
export HF_HUB_OFFLINE=1
[ $# -ge 1 ] || { echo "usage: sbatch train/jobs/test_eval.sbatch <run>/checkpoint-<step>|base=<file>[,<file>] ..."; exit 1; }
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
for SPEC in "$@"; do
  CKREL=${SPEC%%=*}
  DATA=${SPEC#*=}
  [ "$CKREL" != "$SPEC" ] || { echo "bad argument $SPEC (expected <run>/checkpoint-<step>=<files> or base=<files>)"; exit 1; }
  if [ "$CKREL" = base ]; then  # the original model
    RUN=baseline
    ADAPTER=()
  else
    RUN=${CKREL%%/*}
    CK=$CKPT_ROOT/$CKREL
    [ -d "$CK" ] || { echo "bad argument $SPEC (no checkpoint directory $CK)"; exit 1; }
    ADAPTER=(--adapter "$CK")
  fi
  IFS=, read -ra FILES <<< "$DATA"
  for D in "${FILES[@]}"; do
    for MODE in greedy sample; do
      echo "== $CKREL: $D ($MODE)"
      python train/generate.py --data "$D" --split test --run "runs/$RUN" --mode $MODE "${ADAPTER[@]}"
    done
  done
done
echo "== test_eval done"
