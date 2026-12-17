#!/bin/bash
#SBATCH -J midillm-sft-v5
#SBATCH -p batch
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 6:00:00
#SBATCH -o %x-%j.out
# sft_v5 (CPU only): fine-tuning rows for benchmark v3, from the same captions and files as sft_v2..v4.
#   - only clips in which every instrument the caption lists plays at least 8 notes (--instrument-filter)
#   - the range is benchmark v3's: one sentence per restricted instrument, only where one of the benchmark's own
#     ranges holds the part as it is (--range-mode instrument); no range-cut rows
#   - the 15 combinations of constraint types in the benchmark's proportions (a plan from the unplanned build)
#   sbatch --export=ALL,TAG=sft_v5_pilot,LIMIT=10000 build_sft_v5_job.sh     # the first 10,000 captions
#   sbatch --export=ALL,TAG=sft_v5 build_sft_v5_job.sh                      # the whole train split
# Output: ~/scratch/midi_rl_oscar/sft/data/$TAG* (raw rows, counts, plan, rows, report, token file)
set -uo pipefail
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${TAG:?set TAG to the name of the set}"
OUT=~/scratch/midi_rl_oscar/sft/data
CAPS=~/scratch/midi_rl_oscar/captions_train_all/midicaps_train_all_stripped_qwen38_27b.jsonl
SRC="--captions $CAPS --midi-root $HOME/scratch/midicaps/midi --meta $HOME/scratch/midicaps/train.json --workers 16"
V5="--range-mode instrument --instrument-filter ${LIMIT:+--limit $LIMIT}"
cd ~/midi_rl_oscar/rl_code || exit 1
{ echo "job $SLURM_JOB_ID node $(hostname) $(date -Is) tag $TAG limit '${LIMIT:-}'";
  sha256sum bench/sft/*.py bench/v0/reward.py bench/v0/prompts.py bench/v1/check.py bench/v1/vocab.py \
            bench/v3/prompts_v3.py bench/v3/instruments.py bench/v3/instrument_table.json \
            bench/oscar/gen_vllm.py "$CAPS"; } >> "$OUT/provenance.txt"
$PY -I bench/sft/test_build_sft.py || exit 1
# The old range rule is still the default and must rebuild sft_v2: its first rows again, byte for byte.
$PY -I bench/sft/build_sft.py build $SRC --out "$OUT/${TAG}_v2check.jsonl" --limit 300 > /dev/null || exit 1
N=$(wc -l < "$OUT/${TAG}_v2check.jsonl")
if [ "$N" -lt 1000 ] || ! cmp <(head -n "$N" "$OUT/sft_v2.jsonl") "$OUT/${TAG}_v2check.jsonl"; then
  echo "the old rule does not rebuild the first $N rows of sft_v2; stopping"; exit 1
fi
echo "old rule: the first $N rows of sft_v2 rebuilt byte for byte"
rm "$OUT/${TAG}_v2check.jsonl" "$OUT/${TAG}_v2check_build.json"
# 1. Every clip that can be used, each stating a random subset of what is true for it.
$PY -I bench/sft/build_sft.py build $SRC $V5 --out "$OUT/${TAG}_raw.jsonl" > "$OUT/${TAG}_raw_build.log" || { tail -5 "$OUT/${TAG}_raw_build.log"; exit 1; }
tail -1 "$OUT/${TAG}_raw_build.log"
# 2. What is true for how many clips, and the plan that gives the benchmark's proportions.
$PY -I bench/sft/combo_counts.py "$OUT/${TAG}_raw.jsonl" --out "$OUT/${TAG}_combo_counts.json" || exit 1
$PY -I bench/sft/combo_plan.py "$OUT/${TAG}_combo_counts.json" --out "$OUT/${TAG}_combo_plan.json" \
    --report "$OUT/${TAG}_combo_plan.txt" > /dev/null || exit 1
head -3 "$OUT/${TAG}_combo_plan.txt"
# 3. The set, its check and the trainer's token file.
$PY -I bench/sft/build_sft.py build $SRC $V5 --combo-plan "$OUT/${TAG}_combo_plan.json" --out "$OUT/$TAG.jsonl" > "$OUT/${TAG}_build.log" || { tail -5 "$OUT/${TAG}_build.log"; exit 1; }
tail -1 "$OUT/${TAG}_build.log"
$PY -I bench/sft/build_sft.py check "$OUT/$TAG.jsonl" --workers 16 --report "$OUT/${TAG}_report.txt" > /dev/null || { cat "$OUT/${TAG}_report.txt" | head -5; echo "CHECK FAILED"; exit 1; }
head -4 "$OUT/${TAG}_report.txt"
$PY -I bench/sft/to_token_file.py "$OUT/$TAG.jsonl" --out "$OUT/${TAG}_tokens.jsonl" | tee "$OUT/${TAG}_tokens_report.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
sha256sum "$OUT/$TAG.jsonl" "$OUT/${TAG}_tokens.jsonl" | tee -a "$OUT/provenance.txt"
echo "$(date -Is) done"
