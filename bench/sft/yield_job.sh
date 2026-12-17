#!/bin/bash
#SBATCH -J midillm-yield
#SBATCH -p batch
#SBATCH -c 16
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#SBATCH -o %x-%j.out
# Label yield of real clips (bench/sft/label_yield.py) on CPU: the opening of each MidiCaps train file
# behind the RL environment's 9,995 captions, measured at several clip lengths.
#   sbatch yield_job.sh                              TAG (default train10k) names the output files
#   TAG=pop909 GLOB="$HOME/scratch/pop909/POP909-Dataset/POP909/*/*.mid" sbatch yield_job.sh
#                                                    GLOB: measure these MIDI files instead (quote it; "~" is not expanded)
# Code: ~/midi_rl_oscar/rl_code (mirror of bench/{v0,v1,rl,oscar,sft}); MIDI: ~/scratch/midicaps/midi/lmd_full
# Output: ~/scratch/midi_rl_oscar/sft/yield
set -uo pipefail
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
TAG=${TAG:-train10k}
OUT=~/scratch/midi_rl_oscar/sft/yield
mkdir -p "$OUT"
cd ~/midi_rl_oscar/rl_code
if [ -n "${GLOB:-}" ]; then SRC=(--midi-glob "$GLOB")
else SRC=(--captions bench/oscar/captions/midicaps_train10k_stripped_qwen38_27b.jsonl --midi-root ~/scratch/midicaps/midi); fi
{ echo "job $SLURM_JOB_ID node $(hostname) $(date -Is) tag $TAG glob '${GLOB:-}' extra '${EXTRA:-}'";
  sha256sum bench/sft/*.py bench/v0/reward.py bench/v0/prompts.py bench/v1/check.py bench/v1/vocab.py \
            bench/oscar/captions/midicaps_train10k_stripped_qwen38_27b.jsonl; } >> "$OUT/provenance.txt"
$PY -I bench/sft/label_yield.py scan "${SRC[@]}" --out "$OUT/yield_$TAG.jsonl" --workers 16 ${EXTRA:-} || exit 1
$PY -I bench/sft/label_yield.py report "$OUT/yield_$TAG.jsonl" --json "$OUT/yield_${TAG}_summary.json" \
    | tee "$OUT/yield_${TAG}_report.txt"
