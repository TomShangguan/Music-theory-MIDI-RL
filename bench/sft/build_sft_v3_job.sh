#!/bin/bash
#SBATCH -J midillm-sft-v3
#SBATCH -p batch
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o %x-%j.out
# sft_v3 (CPU only): the same captions and files as sft_v2, with a range sentence only on a clip that fits a range as
# the benchmark asks for them, plus one row per file cut where its opening stops fitting (--range-mode benchmark).
#   sbatch --export=ALL,TAG=sft_v3_pilot,LIMIT=10000 build_sft_v3_job.sh     # the first 10,000 captions
#   sbatch --export=ALL,TAG=sft_v3 build_sft_v3_job.sh                      # the whole train split
# sft_v4: the same rows, stating the 15 combinations of constraint types in the benchmark's proportions (a plan
# from combo_counts.py on sft_v3.jsonl, then combo_plan.py); rows the plan has no place for are left out:
#   TAG=sft_v4 EXTRA="--combo-plan $HOME/scratch/midi_rl_oscar/sft/data/sft_v4_combo_plan.json" sbatch --export=ALL build_sft_v3_job.sh
# Output: ~/scratch/midi_rl_oscar/sft/data/$TAG* (rows, report, token file)
set -uo pipefail
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${TAG:?set TAG to the name of the set}"
OUT=~/scratch/midi_rl_oscar/sft/data
CAPS=~/scratch/midi_rl_oscar/captions_train_all/midicaps_train_all_stripped_qwen38_27b.jsonl
SRC="--captions $CAPS --midi-root $HOME/scratch/midicaps/midi --meta $HOME/scratch/midicaps/train.json --workers 16"
cd ~/midi_rl_oscar/rl_code || exit 1
{ echo "job $SLURM_JOB_ID node $(hostname) $(date -Is) tag $TAG limit '${LIMIT:-}' extra '${EXTRA:-}'";
  sha256sum bench/sft/*.py bench/v0/reward.py bench/v0/prompts.py bench/v1/check.py bench/v1/vocab.py \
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
$PY -I bench/sft/build_sft.py build $SRC --range-mode benchmark ${LIMIT:+--limit $LIMIT} ${EXTRA:-} --out "$OUT/$TAG.jsonl" || exit 1
$PY -I bench/sft/build_sft.py check "$OUT/$TAG.jsonl" --workers 16 --report "$OUT/${TAG}_report.txt" || exit 1
$PY -I bench/sft/to_token_file.py "$OUT/$TAG.jsonl" --out "$OUT/${TAG}_tokens.jsonl" | tee "$OUT/${TAG}_tokens_report.txt"
[ "${PIPESTATUS[0]}" -eq 0 ] || exit 1
sha256sum "$OUT/$TAG.jsonl" "$OUT/${TAG}_tokens.jsonl" | tee -a "$OUT/provenance.txt"
echo "$(date -Is) done"
