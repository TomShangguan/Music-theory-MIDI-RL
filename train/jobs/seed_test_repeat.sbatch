#!/bin/bash
#SBATCH -J seed_repeat
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 0:45:00
#SBATCH -o logs/%x-%j.out
# Seed test repetition check on CPU (scripts/34_seed_test_repeat.py score), after train/jobs/seed_test_gen.sbatch,
# for the models in MODELS. Needs data/seedtest/real_bars.jsonl, made on the Mac (`34_seed_test_repeat.py real`).
#   cd ~/CSCI2470 && sbatch --dependency=afterok:<gen job> train/jobs/seed_test_repeat.sbatch
# Output: ~/CSCI2470/$DEST/repeat.md, repeat.json, examples/ (MIDI of 6 items to listen to; the same 6 in every run).
# 2026-12-05: base and sftv0 into runs/seedtest, then all four into runs/seedtest_rl (the default now).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/CSCI2470}" || exit 1
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
OUT=${OUT:-/oscar/scratch/$USER/csci2470/seedtest}
BENCH=${BENCH:-$HOME/midi_rl_oscar/rl_code/bench/v0}
MODELS=${MODELS:-base sftv0 step200 step390}
DEST=${DEST:-runs/seedtest_rl}
[ -f data/seedtest/real_bars.jsonl ] || { echo "no data/seedtest/real_bars.jsonl (push it from the Mac)"; exit 1; }
[ -f "$BENCH/reward.py" ] || { echo "no $BENCH/reward.py (the teammate's layout from the RL runs)"; exit 1; }
args=()
for m in $MODELS; do
  [ -f "$OUT/$m/out_0of1.jsonl" ] || { echo "no $OUT/$m/out_0of1.jsonl (train/jobs/seed_test_gen.sbatch first)"; exit 1; }
  args+=("$m=$OUT/$m/out_0of1.jsonl")
done
nice -n 10 $PY scripts/34_seed_test_repeat.py score --bench "$BENCH" --outputs "${args[@]}" \
  --out "$DEST" --examples 6 --workers "${SLURM_CPUS_PER_TASK:-8}"
