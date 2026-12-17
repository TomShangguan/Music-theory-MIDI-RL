#!/bin/bash
#SBATCH -J midillm-sft-build
#SBATCH -p batch
#SBATCH -c 16
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o %x-%j.out
# Variable-length fine-tuning rows for benchmark v0 (bench/sft/build_sft.py) on CPU: the opening of each MidiCaps
# train file behind the RL environment's 9,995 captions, at 192 / 384 / 768 / 1,536 / 2,046 tokens, each labelled
# with constraints it already meets. Then every row is scored again, and the rows are turned into token-file rows
# for the team's trainer.
#   sbatch build_sft_job.sh            TAG (default sft_v1) names the output files; EXTRA passes build flags
# Code: ~/midi_rl_oscar/rl_code (mirror of bench/{v0,v1,rl,oscar,sft}); MIDI: ~/scratch/midicaps/midi/lmd_full
# Output: ~/scratch/midi_rl_oscar/sft/data
set -uo pipefail
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
TAG=${TAG:-sft_v1}
OUT=~/scratch/midi_rl_oscar/sft/data
CAPS=bench/oscar/captions/midicaps_train10k_stripped_qwen38_27b.jsonl
mkdir -p "$OUT"
cd ~/midi_rl_oscar/rl_code
{ echo "job $SLURM_JOB_ID node $(hostname) $(date -Is) tag $TAG extra '${EXTRA:-}'";
  sha256sum bench/sft/*.py bench/v0/reward.py bench/v0/prompts.py bench/v1/check.py bench/v1/vocab.py \
            bench/oscar/gen_vllm.py "$CAPS"; } >> "$OUT/provenance.txt"
$PY -I bench/sft/test_build_sft.py || exit 1
$PY -I bench/sft/build_sft.py build --captions "$CAPS" --midi-root ~/scratch/midicaps/midi \
    --meta ~/scratch/midicaps/train.json --out "$OUT/$TAG.jsonl" --workers 16 ${EXTRA:-} || exit 1
$PY -I bench/sft/build_sft.py check "$OUT/$TAG.jsonl" --workers 16 --report "$OUT/${TAG}_report.txt" || exit 1
$PY -I bench/sft/to_token_file.py "$OUT/$TAG.jsonl" --out "$OUT/${TAG}_tokens.jsonl" | tee "$OUT/${TAG}_tokens_report.txt"
sha256sum "$OUT/$TAG.jsonl" "$OUT/${TAG}_tokens.jsonl" | tee -a "$OUT/provenance.txt"
