#!/bin/bash
#SBATCH -J midillm-rl
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 1:00:00
#SBATCH -o %x-%j.out
# GRPO for MIDI-LLM (bench/rl/grpo.py) on one GPU: vLLM rollouts and LoRA training share the card.
#   sbatch --export=ALL,RUN=rl_basic rl_job.sh                         resumes from RUN/ckpt.pt if present
#   sbatch --export=ALL,RUN=rl_smoke,SYNC=1,EXTRA="--steps 3" rl_job.sh  adapter sync check, then 3 steps
#   BUDGET (minutes, default 50) stops the loop in time to save; set it ~8 min under the job's -t.
#   EXTRA passes grpo.py flags (no commas: sbatch --export splits on them).
#   A run of hours goes to the regular partition as one job, not to gpu-debug (the lines above are for smoke
#   tests): sbatch -p gpu -t 4:10:00 --export=ALL,RUN=...,BUDGET=235,EXTRA="..." rl_job.sh
# Code: ~/midi_rl_oscar/rl_code (mirror of bench/{v0,v1,v3,rl,oscar}); output: ~/scratch/midi_rl_oscar/rl/$RUN
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTHONPATH=~/envs/fi_overlay VLLM_USE_FLASHINFER_SAMPLER=1 TORCH_CUDA_ARCH_LIST=8.9
export PATH=~/envs/midillm-vllm/bin:$PATH
: "${RUN:?}"
OUT=~/scratch/midi_rl_oscar/rl/$RUN
mkdir -p "$OUT"
cd ~/midi_rl_oscar/rl_code
$PY -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" || exit 1
{ echo "job $SLURM_JOB_ID node $(hostname) $(date -Is) budget ${BUDGET:-50} sync ${SYNC:-0} extra '${EXTRA:-}'";
  sha256sum bench/rl/*.py bench/rl/base_stats.json bench/rl/part_stats.json bench/v0/*.py bench/v1/*.py bench/v3/*.py bench/oscar/*.py; } >> "$OUT/provenance.txt"
LOG="$OUT/log_$SLURM_JOB_ID.txt"
if [ "${SYNC:-0}" = 1 ]; then
  $PY bench/rl/grpo.py --run_dir "$OUT" --check_sync ${EXTRA:-} > "$OUT/sync_$SLURM_JOB_ID.txt" 2>&1
  grep -E "SYNC|Error|error" "$OUT/sync_$SLURM_JOB_ID.txt" | cut -c1-600 | tail -20
fi
$PY bench/rl/grpo.py --run_dir "$OUT" --time_budget_min "${BUDGET:-50}" ${EXTRA:-} > "$LOG" 2>&1
grep -E "READY|resumed|STEP|TIME_BUDGET|DONE|Error|error" "$LOG" | cut -c1-600 | tail -40
