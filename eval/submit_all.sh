#!/bin/bash
# Submit the whole evaluation of one checkpoint as a chain of Slurm jobs, each starting when the previous succeeds:
#   gen (GPU) -> stage2 MIDI scores (GPU) -> stage3 audio render (CPU) -> stage4 audio scores (GPU)
#   bash eval/submit_all.sh RUN MODEL_NAME [MODEL_PATH]
#   bash eval/submit_all.sh sft_2000 sft /path/to/sft_checkpoint
# Results: ~/scratch/eval/RUN/results/{summary.csv,scores.csv,alignment.png}; logs in eval/logs/.
# Extra Slurm options (e.g. --partition, --account) go in SBATCH_EXTRA; extra gen_vllm.py flags in GEN_ARGS.
# KINDS picks the prompt kinds (default "caption constraint"; KINDS=key for caption + key sentence only).
# The two CLaMP 3 stages are named clamp3-embed and run as a Slurm singleton: clamp3_embd.py shares
# ~/clamp3/temp, so embedding jobs of different runs must never overlap.
set -euo pipefail
RUN=${1:?RUN}; MODEL_NAME=${2:?MODEL_NAME}; MODEL_PATH=${3:-slseanwu/MIDI-LLM_Llama-3.2-1B}
E=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$E/logs"
sub() { sbatch --parsable -o "$E/logs/%x-%j.out" ${SBATCH_EXTRA:-} "$@"; }
KINDS=${KINDS:-caption constraint}
env="ALL,RUN=$RUN,MODEL_NAME=$MODEL_NAME,MODEL_PATH=$MODEL_PATH,KINDS=$KINDS"
j1=$(sub --export="$env" "$E/gen.sh")
j2=$(sub --export="$env" -J clamp3-embed --dependency=afterok:$j1,singleton "$E/stage2_midi.sh")
j3=$(sub --export="$env" --dependency=afterok:$j2 "$E/stage3_audio.sh")
j4=$(sub --export="$env" -J clamp3-embed --dependency=afterok:$j3,singleton "$E/stage4_audio_score.sh")
echo "$RUN ($MODEL_NAME, $KINDS): gen $j1 -> midi scores $j2 -> render $j3 -> audio scores $j4"
