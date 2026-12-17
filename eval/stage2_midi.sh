#!/bin/bash
#SBATCH -J eval-midi-score
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 4:00:00
# Stage 2: cut the MIDI to 10/20/30/60 s, embed captions and every MIDI folder with CLaMP 3 (C2),
# then write scores.csv, summary.csv and alignment.png.
#   sbatch --export=ALL,RUN=base_2000 ~/vmtr/eval/stage2_midi.sh
set -euo pipefail
KINDS=${KINDS:-caption constraint}
: "${RUN:?}"
R=~/scratch/eval/$RUN
source ~/vmtr/eval/clamp3_env.sh
python ~/vmtr/eval/truncate_midi.py "$R" --kinds $KINDS
python ~/vmtr/eval/write_texts.py "$R"
embed "$R" text_caption
for kind in $KINDS; do
  embed "$R" midi_full_$kind midi_t10_$kind midi_t20_$kind midi_t30_$kind midi_t60_$kind
done
python ~/vmtr/eval/aggregate.py "$R" --model "$(cat "$R/model.txt" 2>/dev/null || echo base)"
echo STAGE2_DONE
