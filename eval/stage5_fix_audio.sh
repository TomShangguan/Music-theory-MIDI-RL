#!/bin/bash
#SBATCH -J eval-fix-audio
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 2:00:00
# Stage 5: repair renders where FluidSynth never stopped, re-embed only those files, put their embeddings
# in place of the bad ones, and rewrite the results.
#   sbatch --export=ALL,RUN=base_2000 ~/vmtr/eval/stage5_fix_audio.sh
set -euo pipefail
: "${RUN:?}"
R=~/scratch/eval/$RUN
source ~/vmtr/eval/clamp3_env.sh
python ~/vmtr/eval/fix_long_renders.py "$R"
for d in "$R"/fixwav_*; do
  name=$(basename "$d")
  embed "$R" "$name"
  target="$R/feat/${name#fix}"
  n=$(ls "$R/feat/$name" | wc -l)
  [ "$n" -eq "$(ls "$d" | wc -l)" ] || { echo "embedding count mismatch in $name"; exit 1; }
  cp "$R/feat/$name"/*.npy "$target"/
  echo "   replaced $n embeddings in $(basename "$target")"
done
python ~/vmtr/eval/aggregate.py "$R" --model "$(cat "$R/model.txt" 2>/dev/null || echo base)"
echo STAGE5_DONE
