#!/bin/bash
#SBATCH -J constraint-by-time
#SBATCH -p batch
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o constraint_by_time_%j.log
# Constraint pass rate vs. time cut on the caption + constraint generations of each eval run:
# bench/v0/by_time.py on <run>_2000/out_constraint.jsonl with that run's items (no new generation).
#   sbatch eval/constraint_by_time.sh [OUT_DIR] [RUN ...]     (default ~/scratch/eval/_bytime, the runs below)
# Then: python eval/plot_constraint_by_time.py OUT_DIR OUT.png
set -euo pipefail
module load python/3.11.11-5e66 >/dev/null 2>&1
PY=~/envs/clamp3/bin/python
REPO=~/vmtr; E=~/scratch/eval; R=$REPO/bench/v0/results
O=${1:-$E/_bytime}; shift || true
RUNS=${*:-base sft_v0 rl_v3_s200 rl_v3_s390 sft_v5}      # run labels; same order as model_names.RUNS
mkdir -p "$O"
for m in $RUNS; do
  echo "=== $m $(date)"
  $PY $REPO/bench/v0/by_time.py --outputs $E/${m}_2000/out_constraint.jsonl --items $E/${m}_2000/items_constraint.jsonl \
      --tag clamp3eval_${m}_constraint --workers 16 > "$O/${m}_stdout.txt"
  mv $R/clamp3eval_${m}_constraint_by_time.json $R/clamp3eval_${m}_constraint_by_time.txt "$O/"   # keep bench/ clean
done
echo "done $(date)"
