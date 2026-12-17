#!/bin/bash
#SBATCH -J s1_smoke
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|lovelace"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.log
# S1 smoke test (PLAN.md S1): LoRA on L1 for 20 steps (the val loss must fall below the original model's: the
# train loss of steps 1-20 is not comparable, batch lengths change from step to step), the same run
# stopped after step 10 and resumed, then 5 val windows generated (adapter: greedy + 4 samples; original: greedy)
# and parsed by scripts/21_eval_sft.py; verdict from train/smoke_check.py (last lines of the log).
# Submit from the repo root:   sbatch train/jobs/smoke.sbatch
# Outputs: runs/smoke/<job id>/ (small) and $CKPT_ROOT/smoke_<job id>/ (checkpoints, ~0.6 GB each; delete after).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source train/jobs/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

J=runs/smoke/$SLURM_JOB_ID
C=$CKPT_ROOT/smoke_$SLURM_JOB_ID
DATA=data/sft/l1_v0.jsonl
COMMON="--data $DATA --max-steps 20 --save-every 10 --logging-steps 1"

echo "== A: 20 steps"
python train/sft_lora.py $COMMON --run $J/a --out-dir $C/a
echo "== B: stopped after step 10, then resumed"
python train/sft_lora.py $COMMON --run $J/b --out-dir $C/b --stop-after 10
python train/sft_lora.py $COMMON --run $J/b --out-dir $C/b

echo "== generation: 5 val windows"
python train/generate.py --data $DATA --run $J --limit 5 --mode greedy --adapter $C/a/checkpoint-20
python train/generate.py --data $DATA --run $J --limit 5 --mode sample --adapter $C/a/checkpoint-20
python train/generate.py --data $DATA --run $J --limit 5 --mode greedy
python scripts/21_eval_sft.py --run $J --data $DATA --gen 'gen_step20_*' --out $J/metrics_step20.md
python scripts/21_eval_sft.py --run $J --data $DATA --gen 'gen_base_*' --out $J/metrics_base.md --baseline

echo "== verdict"
python train/smoke_check.py $J
