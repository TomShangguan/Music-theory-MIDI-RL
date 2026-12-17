#!/bin/bash
#SBATCH -J seed_score
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=24G
#SBATCH -t 1:30:00
#SBATCH -o logs/%x-%j.out
# Seed test scoring on CPU (scripts/33_seed_test_score.py with the teammate's benchmark scorer from their layout),
# after train/jobs/seed_test_gen.sbatch, for the models in MODELS (their outputs in $OUT/<model>/out_0of1.jsonl):
#   cd ~/CSCI2470 && sbatch --dependency=afterok:<gen job> train/jobs/seed_test_score.sbatch
# Output: ~/CSCI2470/$DEST (summary.md, summary.json, bar1.json, by_time/*). 2026-12-04: base and sftv0 into
# runs/seedtest (7.8 min); 2026-12-05: all four into runs/seedtest_rl (the default now), so the first run's files
# stay as they were (the draws for "other" are the same in every run, so base and sftv0 score the same again).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/CSCI2470}" || exit 1
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
OUT=${OUT:-/oscar/scratch/$USER/csci2470/seedtest}
BENCH=${BENCH:-$HOME/midi_rl_oscar/rl_code/bench/v0}
MODELS=${MODELS:-base sftv0 step200 step390}
DEST=${DEST:-runs/seedtest_rl}
[ -f "$BENCH/by_time.py" ] || { echo "no $BENCH/by_time.py (the teammate's layout from the RL runs)"; exit 1; }
args=()
for m in $MODELS; do
  [ -f "$OUT/$m/out_0of1.jsonl" ] || { echo "no $OUT/$m/out_0of1.jsonl (train/jobs/seed_test_gen.sbatch first)"; exit 1; }
  args+=("$m=$OUT/$m/out_0of1.jsonl")
done
nice -n 10 $PY scripts/33_seed_test_score.py --items data/seedtest/items.jsonl --captions data/seedtest/captions.jsonl \
  --bench "$BENCH" --outputs "${args[@]}" --out "$DEST" --workers "${SLURM_CPUS_PER_TASK:-8}"
