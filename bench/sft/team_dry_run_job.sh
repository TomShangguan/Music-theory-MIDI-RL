#!/bin/bash
#SBATCH -J sft-dryrun
#SBATCH -p batch
#SBATCH -c 2
#SBATCH --mem=96G
#SBATCH -t 1:00:00
#SBATCH -o %x-%j.out
# The team trainer's own dry run on a whole token file (CPU only, nothing written): every row goes through the
# team's loader and its row check, and the trainer prints the rows, tokens and steps of one pass over the file.
# The memory and time this takes are what a real training job needs before its first step.
#   sbatch team_dry_run_job.sh                       (TAG=sft_v2)
#   sbatch --dependency=afterany:<job id> team_dry_run_job.sh
set -uo pipefail
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
export PYTHONPATH=~/envs/sft_overlay PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
TEAM=~/midi_rl_oscar/team_sft
SFT=~/scratch/midi_rl_oscar/sft
TAG=${TAG:-sft_v2}
echo "team code: $(cat "$TEAM/COMMIT")"
cd "$TEAM" || exit 1
/usr/bin/time -v $PY train/sft_lora.py --data "$SFT/data/${TAG}_tokens.jsonl" --run "$SFT/runs/dryrun_${TAG}" \
    --micro-tokens "${MICRO_TOKENS:-10000}" --micro-labels "${MICRO_LABELS:-4096}" --epochs 1 --dry-run \
    2> "$SFT/runs/dryrun_${TAG}_time.txt" | tee "$SFT/runs/dryrun_${TAG}.txt"
RC=${PIPESTATUS[0]}
echo "exit code $RC"
# the time file also holds the trainer's error output, which comes before the "Command being timed" line
[ "$RC" -ne 0 ] && grep -v -E "^\s" "$SFT/runs/dryrun_${TAG}_time.txt" | tail -n 30
grep -E "Maximum resident set size|Elapsed \(wall clock\)" "$SFT/runs/dryrun_${TAG}_time.txt"
exit "$RC"
