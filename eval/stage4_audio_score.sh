#!/bin/bash
#SBATCH -J eval-audio-score
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 8:00:00
# Stage 4: MERT features + CLaMP 3 (C2) embeddings for every audio folder, then rewrite the results
# with the audio rows added (the MIDI rows are recomputed from the same embeddings, unchanged).
#   sbatch --export=ALL,RUN=base_2000 ~/vmtr/eval/stage4_audio_score.sh
set -euo pipefail
KINDS=${KINDS:-caption constraint}
: "${RUN:?}"
R=~/scratch/eval/$RUN
source ~/vmtr/eval/clamp3_env.sh
for kind in $KINDS; do
  embed "$R" wav_t10_$kind wav_t20_$kind wav_t30_$kind wav_t60_$kind wav_full_$kind
done
python ~/vmtr/eval/aggregate.py "$R" --model "$(cat "$R/model.txt" 2>/dev/null || echo base)"
echo STAGE4_DONE
