#!/bin/bash
#SBATCH -J merge_full
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|lovelace"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.log
# The full-data SFT model (sft_all_r10, checkpoint-10486 = 1 epoch over all eligible files) merged into MIDI-LLM as a
# full bf16 model with its tokenizer, for the teammate's benchmark (bench/v3/bench_v3_job.sh) and RL
# (bench/rl/grpo.py --model): train/merge_lora.py, as train/jobs/merge_sft.sbatch did it for sft_v0, with the loss
# check on the first 16 val rows of each training file. The full data's val rows are sft_v0's, row for row
# (data/sft/full_data_all_report.md on OSCAR), so the check reads them from sft_v0's three small token files, and its
# numbers line up with sft_v0's merge check (runs/rl_sftv0/merge.txt).
# Submitted by bash train/jobs/full_v3.sh merge, from the repository root.
# Output: $OUT (default <scratch>/csci2470/merged/sft_all_r10_step10486), which gets MERGED_OK when the check has
# passed; the printout also goes to runs/sft_all_r10/merge.txt. A failed attempt's folder (no MERGED_OK) is removed
# first; a finished one is left alone.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source train/jobs/env.sh
export HF_HUB_OFFLINE=1
ADAPTER=${ADAPTER:-$CKPT_ROOT/sft_all_r10/checkpoint-10486}
OUT=${OUT:-$(dirname "$CKPT_ROOT")/merged/sft_all_r10_step10486}
CHECK=data/sft/l1_v0_rest.jsonl,data/sft/mt_v0_rest.jsonl,data/sft/replay_r10.jsonl
PRINT=runs/sft_all_r10/merge.txt
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter at $ADAPTER"; exit 1; }
for f in ${CHECK//,/ }; do
  [ -f "$f" ] || { echo "no $f"; exit 1; }
done
if [ -f "$OUT/MERGED_OK" ]; then
  echo "already merged: $OUT"; cat "$OUT/MERGED_OK"; exit 0
fi
rm -rf "${OUT:?}"
mkdir -p "$(dirname "$OUT")" "$(dirname "$PRINT")"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python train/merge_lora.py "$ADAPTER" "$OUT" --check "$CHECK" --rows 16 2>&1 | tee "$PRINT"
ls -la "$OUT"
echo "== merge_full done"
