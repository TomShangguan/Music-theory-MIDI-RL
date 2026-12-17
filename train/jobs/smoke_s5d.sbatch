#!/bin/bash
#SBATCH -J s5d_smoke
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|lovelace"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:59:00
#SBATCH -o logs/%x_%j.log
# S5d smoke test (PLAN.md S5d), two parts; submit both (gpu-debug: at most 1 h per job, up to 4 GPUs at once):
#   sbatch -J s5d_mix train/jobs/smoke_s5d.sbatch mix
#   sbatch -J s5d_parity train/jobs/smoke_s5d.sbatch parity
# mix (~30 min): run A = sft_v0_r20 itself (L1 + MT + replay_r20, passes, the real schedule of 1,557 steps) stopped
#   after 30 steps; run B = the same stopped after 10 and resumed to 30; then 5 L1 + 5 MT val windows generated from
#   A's step 30 and scored per token file. Shows the peak GPU memory, the seconds per step (-> time per epoch of r10
#   and r20), the three val losses of the original model (step 0), and that a resumed run continues the same way.
# parity (~15 min): MT alone (mt_v0_rest, the S4 mt_full run) for its first 20 steps, once with the fixed
#   micro-batch of 4 (the code path of S1-S4) and once with passes (--micro-tokens 10000): the same steps must give
#   the same losses, and the label tokens of every step those of mt_full's own train_log.
# Verdict: train/smoke_s5d_check.py (last lines of the log). Outputs: runs/smoke_s5d/<job id>/ (small) and
# $CKPT_ROOT/smoke_s5d_<job id>/ (checkpoints, ~0.55 GB each: delete after).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source train/jobs/env.sh
export HF_HUB_OFFLINE=1
PART=${1:?usage: sbatch train/jobs/smoke_s5d.sbatch mix|parity}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

J=runs/smoke_s5d/$SLURM_JOB_ID
C=$CKPT_ROOT/smoke_s5d_$SLURM_JOB_ID
case "$PART" in
  mix)
    MIX=data/sft/l1_v0_rest.jsonl,data/sft/mt_v0_rest.jsonl,data/sft/replay_r20.jsonl
    echo "== A: sft_v0_r20, stopped after 30 steps"
    python train/sft_lora.py --data $MIX --run $J/a --out-dir $C/a --logging-steps 1 --stop-after 30
    echo "== B: stopped after 10 steps, then resumed to 30"
    python train/sft_lora.py --data $MIX --run $J/b --out-dir $C/b --logging-steps 1 --stop-after 10
    python train/sft_lora.py --data $MIX --run $J/b --out-dir $C/b --logging-steps 1 --stop-after 30
    echo "== generation from A at step 30: 5 L1 + 5 MT val windows, scored per token file"
    for D in data/sft/l1_v0_rest.jsonl data/sft/mt_v0_rest.jsonl; do
      python train/generate.py --data $D --run $J/a --limit 5 --mode greedy --adapter $C/a/checkpoint-30
      python scripts/21_eval_sft.py --run $J/a --data $D
    done ;;
  parity)
    MT=data/sft/mt_v0_rest.jsonl
    echo "== fixed micro-batch (the S1-S4 code path, as mt_full), stopped after 20 steps"
    python train/sft_lora.py --data $MT --run $J/fixed --out-dir $C/fixed --logging-steps 1 --stop-after 20
    echo "== passes (--micro-tokens 10000), stopped after 20 steps"
    python train/sft_lora.py --data $MT --run $J/passes --out-dir $C/passes --logging-steps 1 --stop-after 20 \
        --micro-tokens 10000 ;;
  *) echo "unknown part $PART: mix or parity"; exit 1 ;;
esac

echo "== verdict"
python train/smoke_s5d_check.py $J
