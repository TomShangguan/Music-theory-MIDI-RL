#!/bin/bash
#SBATCH -J merge_sft
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|lovelace"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.log
# sft_v0 (sft_v0_r10, checkpoint-1383 = epoch 3) merged into MIDI-LLM as a full bf16 model with its tokenizer, for the
# teammate's RL (bench/rl/grpo.py --model) and benchmark (bench/oscar/gen_vllm.py --model): train/merge_lora.py, with
# its loss check on the first 16 val rows of each of sft_v0's three training files (base, base + adapter, merged).
# Submit from the repository root:
#   sbatch train/jobs/merge_sft.sbatch
# Output: $OUT (default: next to $CKPT_ROOT, <scratch>/csci2470/merged/sft_v0_r10_step1383), which gets MERGED_OK when
# the check has passed; the printout is also in runs/rl_sftv0/merge.txt. An earlier failed attempt's folder (no
# MERGED_OK) is removed first; a finished one is left alone.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source train/jobs/env.sh
export HF_HUB_OFFLINE=1
ADAPTER=${ADAPTER:-$CKPT_ROOT/sft_v0_r10/checkpoint-1383}
OUT=${OUT:-$(dirname "$CKPT_ROOT")/merged/sft_v0_r10_step1383}
CHECK=data/sft/l1_v0_rest.jsonl,data/sft/mt_v0_rest.jsonl,data/sft/replay_r10.jsonl
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter at $ADAPTER"; exit 1; }
for f in ${CHECK//,/ }; do
  [ -f "$f" ] || { echo "no $f: run bash train/sync.sh push-rl <brown-user> on the Mac"; exit 1; }
done
if [ -f "$OUT/MERGED_OK" ]; then
  echo "already merged: $OUT"; cat "$OUT/MERGED_OK"; exit 0
fi
rm -rf "${OUT:?}"
mkdir -p "$(dirname "$OUT")" runs/rl_sftv0
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python train/merge_lora.py "$ADAPTER" "$OUT" --check "$CHECK" --rows 16 2>&1 | tee runs/rl_sftv0/merge.txt
ls -la "$OUT"
echo "== merge_sft done"
