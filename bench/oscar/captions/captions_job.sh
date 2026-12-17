#!/bin/bash
#SBATCH -J midicaps-strip
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o %x-%j.out
# Strip key/tempo/meter/chords from the MidiCaps test captions.
#   LIMIT=200 for a trial run; TAG names the output files.
#   REPAIR=1 INPUT=<earlier kept+rejected jsonl> re-checks an earlier run and only repairs what fails.
set -uo pipefail
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
cd ~/midi_rl_oscar/captions
nvidia-smi --query-gpu=name,memory.total --format=csv
MODEL=${MODEL:-Qwen/Qwen3-30B-A3B-Instruct-2507-FP8}
TAG=${TAG:-full}
INPUT=${INPUT:-midicaps_test_raw.jsonl}
EXTRA=""
[ -n "${LIMIT:-}" ] && EXTRA="$EXTRA --limit $LIMIT"
[ -n "${REPAIR:-}" ] && EXTRA="$EXTRA --repair_only"
$PY strip_captions.py --input "$INPUT" --model "$MODEL" $EXTRA \
  --out "midicaps_test_stripped_$TAG.jsonl" --rejects "midicaps_test_rejected_$TAG.jsonl" 2>&1 \
  | grep -v -E "it/s\]|Processed prompts|^\S*\(EngineCore|^INFO|^WARNING|Gloo" | tail -30
