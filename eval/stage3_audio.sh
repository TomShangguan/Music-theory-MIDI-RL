#!/bin/bash
#SBATCH -J eval-render
#SBATCH -p batch
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 6:00:00
# Stage 3 (CPU): render the whole MIDI with FluidSynth + FluidR3_GM, cut the audio to 10/20/30/60 s.
#   sbatch --export=ALL,RUN=base_2000 ~/vmtr/eval/stage3_audio.sh
set -euo pipefail
KINDS=${KINDS:-caption constraint}
: "${RUN:?}"
module load python/3.11.11-5e66
~/envs/clamp3/bin/python ~/vmtr/eval/render_audio.py ~/scratch/eval/$RUN --workers ${SLURM_CPUS_PER_TASK:-8} --kinds $KINDS
du -sh ~/scratch/eval/$RUN/wav_*
echo STAGE3_DONE
