#!/bin/bash
#SBATCH -J baseline
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint="ampere|lovelace"
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.log
# Zero-shot baseline of the original MIDI-LLM (PLAN.md S1) on the val windows of the given datasets (l1 = L1 val
# 279, mt = MT val 237; default both): greedy + 4 samples, always regenerated (--overwrite); each dataset scored in
# its own 21_eval_sft.py --baseline call (L1 and MT ids can coincide); then REST statistics of every baseline file.
# Submit from the repo root:   sbatch train/jobs/baseline.sbatch mt        (s1_original.sbatch runs it with l1 mt)
# Outputs: runs/baseline/ (gen_base_<d>_<mode>.jsonl, gen_meta/, metrics_<d>.md, eval_*.tsv) and
# runs/s1_checks/rest_baseline.md. About 30 min on an A6000 for both (MT samples: 20 min).
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source train/jobs/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader

echo "== zero-shot baseline: ${*:-l1 mt}"
for D in ${*:-l1 mt}; do
  for M in greedy sample; do
    python train/generate.py --data data/sft/${D}_v0.jsonl --run runs/baseline --mode $M --overwrite
  done
  python scripts/21_eval_sft.py --run runs/baseline --data data/sft/${D}_v0.jsonl --gen "gen_*_${D}_*" \
      --out runs/baseline/metrics_${D}.md --baseline
done
python train/check_midillm.py rest-stats --gen runs/baseline/gen_*.jsonl --out runs/s1_checks/rest_baseline.md
echo "== baseline done"
