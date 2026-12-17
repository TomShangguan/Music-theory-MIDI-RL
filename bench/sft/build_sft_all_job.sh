#!/bin/bash
#SBATCH -J midillm-sft-all
#SBATCH -p batch
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 5:00:00
#SBATCH -o %x-%j.out
# The larger fine-tuning set (CPU only): join the stripped captions of the whole MidiCaps train split, then build,
# check and convert the rows exactly as build_sft_job.sh does for the 9,995 captions.
#   sbatch --dependency=afterok:<captions_rest_job id> build_sft_all_job.sh
# Needs every part of ~/scratch/midi_rl_oscar/captions_train_rest (captions/captions_rest_job.sh) to be done.
# Output: ~/scratch/midi_rl_oscar/captions_train_all (captions) and ~/scratch/midi_rl_oscar/sft/data/$TAG* (rows)
set -uo pipefail
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
TAG=${TAG:-sft_v2}
REST=~/scratch/midi_rl_oscar/captions_train_rest
ALL=~/scratch/midi_rl_oscar/captions_train_all
OUT=~/scratch/midi_rl_oscar/sft/data
CAPS=$ALL/midicaps_train_all_stripped_qwen38_27b.jsonl
mkdir -p "$ALL" "$OUT"
cd ~/midi_rl_oscar/captions || exit 1
ROWS=$(wc -l < midicaps_train_rest_raw.jsonl)
WANT=$(( (ROWS + 9999) / 10000 ))
HAVE=$(ls "$REST"/stats_midicaps_train_rest_qwen38_27b_p*.json 2>/dev/null | wc -l)
if [ "$HAVE" -ne "$WANT" ]; then echo "only $HAVE of $WANT caption parts are done; stopping"; exit 1; fi
$PY -I merge_cmp.py --dir "$REST" --tag qwen38_27b --prefix midicaps_train_rest | tee "$REST/merge_summary.md" || exit 1
$PY -I strip_captions.py --check_only --input "$REST/midicaps_train_rest_stripped_qwen38_27b.jsonl" || exit 1
KEPT=$(wc -l < "$REST/midicaps_train_rest_stripped_qwen38_27b.jsonl")
REJ=$(wc -l < "$REST/midicaps_train_rest_rejected_qwen38_27b.jsonl")
if [ $((KEPT + REJ)) -ne "$ROWS" ]; then echo "kept $KEPT + rejected $REJ is not the $ROWS raw captions; stopping"; exit 1; fi
cd ~/midi_rl_oscar/rl_code || exit 1
$PY -I bench/sft/join_captions.py bench/oscar/captions/midicaps_train10k_stripped_qwen38_27b.jsonl \
    "$REST/midicaps_train_rest_stripped_qwen38_27b.jsonl" --out "$CAPS" --expect $((9995 + KEPT)) || exit 1
{ echo "job $SLURM_JOB_ID node $(hostname) $(date -Is) tag $TAG extra '${EXTRA:-}'";
  sha256sum bench/sft/*.py bench/v0/reward.py bench/v0/prompts.py bench/v1/check.py bench/v1/vocab.py \
            bench/oscar/gen_vllm.py "$CAPS"; } >> "$OUT/provenance.txt"
$PY -I bench/sft/test_build_sft.py || exit 1
$PY -I bench/sft/build_sft.py build --captions "$CAPS" --midi-root ~/scratch/midicaps/midi \
    --meta ~/scratch/midicaps/train.json --out "$OUT/$TAG.jsonl" --workers 16 ${EXTRA:-} || exit 1
$PY -I bench/sft/build_sft.py check "$OUT/$TAG.jsonl" --workers 16 --report "$OUT/${TAG}_report.txt" || exit 1
$PY -I bench/sft/to_token_file.py "$OUT/$TAG.jsonl" --out "$OUT/${TAG}_tokens.jsonl" | tee "$OUT/${TAG}_tokens_report.txt"
sha256sum "$OUT/$TAG.jsonl" "$OUT/${TAG}_tokens.jsonl" | tee -a "$OUT/provenance.txt"
