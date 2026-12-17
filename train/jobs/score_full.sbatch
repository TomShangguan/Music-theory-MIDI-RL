#!/bin/bash
#SBATCH -J score_full
#SBATCH -p batch
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x_%j.log
# Full-data SFT (2026-12-07): score a run's val and test generations and compare them with another run, CPU only
# (conda env midi-data). From ~/CSCI2470 on OSCAR, after train/jobs/gen_ckpt.sbatch (val and test) of <run>:
#   sbatch -J sc_s1383 train/jobs/score_full.sbatch sft_all_s1383_r10              # vs sft_v0_r10 (default)
#   sbatch -J sc_all   train/jobs/score_full.sbatch sft_all_r10
#   sbatch -J sc_allc  train/jobs/score_full.sbatch sft_all_r10 sft_all_s1383_r10  # more steps on the full data
# 1. scripts/21_eval_sft.py on <run> (skipped if its metrics file exists): val -> metrics_{l1allrest,mtallrest}.md,
#    test -> metrics_test_{l1,mt}.md, and eval_gen_*.tsv.
# 2. data/sft/full_data_nodup_{val,test}_{l1,mt}.txt from data/sft/full_data_dups.json (scripts/40_full_data_dups.py):
#    the windows with no exact duplicate (same answer ids or same note text) among the full-data train rows.
# 3. scripts/22_compare_sft.py <run> minus <other> (--pair-by steps: each run's generated checkpoint with the other's
#    nearest in optimizer steps), on val (--data = v0's token files: their val rows = the full-data files') and test,
#    L1 and MT, all windows and the no-duplicate windows, paired bootstrap CIs. Writes
#    compare_<a>_vs_<b>_<split>_<l1|mt>[_nodup].md into both run folders (<a>, <b> = run names without sft_ / _r10:
#    new names, no existing file is overwritten).
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load miniforge3
eval "$(conda shell.bash hook)"
conda activate midi-data
export PYTHONUNBUFFERED=1
RUN=${1:?usage: sbatch train/jobs/score_full.sbatch <run> [<other run, default sft_v0_r10>]}
OTHER=${2:-sft_v0_r10}
short() { local s=${1#sft_}; echo "${s%_r10}"; }
A=$(short "$RUN")
B=$(short "$OTHER")
for d in "runs/$RUN" "runs/$OTHER"; do [ -d "$d" ] || { echo "no $d"; exit 1; }; done
run() { echo "== $(date '+%F %T') $*"; /usr/bin/time -f "[time] %e s wall, max RSS %M KB, exit %x" "$@"; }
echo "host $(hostname); job ${SLURM_JOB_ID:-?}; $RUN minus $OTHER; python $(python -V 2>&1)"

for R in "$RUN" "$OTHER"; do
  [[ $R == sft_all* ]] || continue
  for LV in l1 mt; do
    [ -f "runs/$R/metrics_${LV}allrest.md" ] || run python scripts/21_eval_sft.py --run "runs/$R" --data "data/sft/${LV}_all_rest.jsonl"
    [ -f "runs/$R/metrics_test_${LV}.md" ] || run python scripts/21_eval_sft.py --run "runs/$R" \
        --data "data/sft/${LV}_test_rest.jsonl" --split test --gen "gen_*_${LV}testrest_*" --out "runs/$R/metrics_test_${LV}.md"
  done
done

python - <<'EOF'
import json
d = json.load(open("data/sft/full_data_dups.json"))
for split, levels in d.items():
    for lv, flags in levels.items():
        keep = sorted(i for i, f in flags.items() if not {"all_target", "all_body"} & set(f))
        p = f"data/sft/full_data_nodup_{split}_{lv}.txt"
        with open(p, "w") as fh:
            fh.write(f"# {split} {lv.upper()} windows with no exact duplicate (same answer ids or same note text) among the "
                     f"full-data train rows (data/sft/full_data_dups.json): {len(keep)} of {len(flags)}\n")
            fh.write("\n".join(keep) + "\n")
        print(f"{p}: {len(keep)} of {len(flags)} windows")
EOF

for SPLIT in val test; do
  for LV in l1 mt; do
    if [ $SPLIT = val ]; then D=data/sft/${LV}_v0_rest.jsonl; SP=(); else D=data/sft/${LV}_test_rest.jsonl; SP=(--split test); fi
    run python scripts/22_compare_sft.py --data "$D" "${SP[@]}" --runs "runs/$RUN" "runs/$OTHER" --pair-by steps \
        --out-name "compare_${A}_vs_${B}_${SPLIT}_${LV}.md"
    run python scripts/22_compare_sft.py --data "$D" "${SP[@]}" --runs "runs/$RUN" "runs/$OTHER" --pair-by steps \
        --ids-from "data/sft/full_data_nodup_${SPLIT}_${LV}.txt" --out-name "compare_${A}_vs_${B}_${SPLIT}_${LV}_nodup.md"
  done
done
echo "== score_full done $(date '+%F %T')"
