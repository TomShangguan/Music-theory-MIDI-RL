#!/bin/bash
#SBATCH -J sft-probe
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0:55:00
#SBATCH -o %x-%j.out
# Timing probe for fine-tuning on a benchmark-style token file. One GPU, under an hour.
# It runs the team's trainer (train/sft_lora.py of the team repo, copied unchanged to ~/midi_rl_oscar/team_sft)
# for a few steps on a random sample of the token file, at three pass sizes, and reports tokens per second and
# peak GPU memory for each. Checkpoints of the probe runs are deleted; the logs stay in sft/runs.
#   sbatch train_probe_job.sh
#   sbatch --export=ALL,STEPS=24,LIMIT_MIN=14,EPOCH_TOKENS=<n>,EPOCH_STEPS=<n> train_probe_job.sh
# The sample comes from bench/sft/sample_rows.py. peft and accelerate, which the trainer needs and the vLLM
# environment lacks, are in ~/envs/sft_overlay (pip install --no-deps --target, versions of the team's lock file).
set -uo pipefail
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
export PYTHONPATH=~/envs/sft_overlay PYTHONNOUSERSITE=1
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TEAM=~/midi_rl_oscar/team_sft
SFT=~/scratch/midi_rl_oscar/sft
PROBE=${PROBE:-$SFT/data/sft_v2_tokens_probe.jsonl}
STEPS=${STEPS:-24}
TAG=probe_${SLURM_JOB_ID}
RUNS=$SFT/runs
CKPT=$SFT/ckpt
mkdir -p "$RUNS" "$CKPT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -c "import torch, transformers, peft, accelerate; assert torch.cuda.is_available(); print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__, 'accelerate', accelerate.__version__)" || exit 1
echo "team code: $(cat "$TEAM/COMMIT")"
sha256sum "$TEAM"/train/*.py "$TEAM"/relabel/*.py "$PROBE"
cd "$TEAM" || exit 1
for cfg in "a 10000 4096" "b 20000 8192" "c 30000 12288"; do
  set -- $cfg
  run=${TAG}_$1
  extra=""
  [ "$1" != a ] && extra="--no-eval"
  echo "==== $(date -Is) run $run: passes of at most $2 tokens and $3 label tokens"
  timeout "${LIMIT_MIN:-14}m" $PY train/sft_lora.py --data "$PROBE" --run "$RUNS/$run" --out-dir "$CKPT/$run" \
      --micro-tokens "$2" --micro-labels "$3" --max-steps "$STEPS" --logging-steps 1 $extra
  echo "==== $(date -Is) run $run ended with exit code $?"
  rm -rf "${CKPT:?}/$run"
done
$PY -I ~/midi_rl_oscar/rl_code/bench/sft/probe_report.py "$RUNS/${TAG}_a" "$RUNS/${TAG}_b" "$RUNS/${TAG}_c" \
    ${EPOCH_TOKENS:+--epoch-tokens $EPOCH_TOKENS} ${EPOCH_STEPS:+--epoch-steps $EPOCH_STEPS} | tee "$RUNS/${TAG}_report.txt"
