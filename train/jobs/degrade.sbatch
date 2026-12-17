#!/bin/bash
#SBATCH -J degrade
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|lovelace"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.log
# S5b degradation check (PLAN.md): caption -> MIDI with the original batch settings (generate_vllm.py: temperature
# 1.0, top-p 0.98, no top-k), 1 sample per caption, up to 2048 tokens in total (whole triplets), on the caption
# prompts of $CAP (default data/sft/cap_eval200.jsonl, split "eval", made on the Mac by
# scripts/23_degrade_check.py captions). Arguments: "base" (the original model) and/or checkpoint directories,
# relative to $CKPT_ROOT or absolute. Submit from the repo root, e.g. (free account: at most 2 GPUs at once)
#   sbatch -J dg_base_l1 train/jobs/degrade.sbatch base l1_full_shuf/checkpoint-672
#   sbatch -J dg_mt train/jobs/degrade.sbatch mt_full/checkpoint-576
# Every model: EOS not allowed (the original setting) -> $OUT/noeos/ (default runs/degrade); checkpoints also with EOS
# allowed -> $OUT/eos/. Files gen_<name>_capeval200_sample.jsonl (+ gen_meta/), name = base or
# <run directory without _>-<ep k> (l1fullshuf-ep3). Existing files are skipped, so a resubmission continues.
# Metrics and report on the Mac: scripts/23_degrade_check.py report.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
source train/jobs/env.sh
export HF_HUB_OFFLINE=1
CAP=${CAP:-data/sft/cap_eval200.jsonl}
OUT=${OUT:-runs/degrade}
[ $# -ge 1 ] || { echo "usage: sbatch train/jobs/degrade.sbatch base|<run>/checkpoint-<step> ..."; exit 1; }
COMMON=(--data "$CAP" --split eval --mode sample --samples 1)
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
for M in "$@"; do
  if [ "$M" = base ]; then
    echo "== original model, EOS not allowed"
    python train/generate.py "${COMMON[@]}" --run "$OUT/noeos" --no-eos
    continue
  fi
  case "$M" in /*) CK=$M ;; *) CK=$CKPT_ROOT/$M ;; esac
  [ -d "$CK" ] || { echo "no checkpoint directory $CK"; exit 1; }
  NAME="$(basename "$(dirname "$CK")" | tr -d _)-{ckpt}"
  echo "== $CK, EOS not allowed"
  python train/generate.py "${COMMON[@]}" --run "$OUT/noeos" --no-eos --adapter "$CK" --name "$NAME"
  echo "== $CK, EOS allowed"
  python train/generate.py "${COMMON[@]}" --run "$OUT/eos" --adapter "$CK" --name "$NAME"
done
echo "== degrade done"
