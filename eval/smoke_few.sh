#!/bin/bash
#SBATCH -J eval-smoke-few
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH -t 0:30:00
# Score the few real MidiCaps pairs fetched by smoke_few.py.
set -euo pipefail
OUT=~/scratch/eval/smoke_few
source ~/vmtr/eval/clamp3_env.sh
embed "$OUT" text_few midi_few midi_few_orig
python ~/vmtr/eval/smoke_few.py score "$OUT"
echo SMOKE_DONE
