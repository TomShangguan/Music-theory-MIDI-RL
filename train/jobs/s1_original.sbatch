#!/bin/bash
#SBATCH -J s1_original
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|lovelace"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.log
# S1 with the original MIDI-LLM (PLAN.md S1): ① tokenizer check, ② REST probe, zero-shot baseline on L1 val (279)
# and MT val (237), greedy + 4 samples, scored with 21_eval_sft.py --baseline (L1 and MT in separate calls).
# Submit from the repo root:   sbatch train/jobs/s1_original.sbatch
# Needs runs/s1_checks/rest_probe_prompts.jsonl (made on the Mac) and data/out/*.jsonl (texts for ①).
# Outputs: runs/s1_checks/ (tokenizer_check.md, rest_probe*.{md,jsonl}, rest_baseline.md) and runs/baseline/.
# Stops at ① if MIDI-LLM's tokenizer disagrees with data/sft (the baseline prompts would be wrong).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source train/jobs/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "== ① tokenizer"
python train/check_midillm.py tokenizer
echo "== ② REST probe"
python train/check_midillm.py rest

bash train/jobs/baseline.sbatch l1 mt   # zero-shot baseline (same steps as sbatch train/jobs/baseline.sbatch)
echo "== done"
