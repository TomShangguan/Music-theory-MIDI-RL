#!/bin/bash
# Mac <-> OSCAR sync for the SFT work (PLAN.md S1+). Run on the Mac from anywhere:
#   bash train/sync.sh push <brown-user>   # code, token files, texts (for ①), probe captions -> ~/CSCI2470
#   bash train/sync.sh pull <brown-user>   # runs/, logs/ and the pip lock file back to the Mac (adds, never deletes)
#   bash train/sync.sh push-rl <brown-user>     # RL from sft_v0 with the teammate's code (train/jobs/rl_v3_sftv0.sh):
#                                          # their bench/{v0,v1,v3,rl,oscar} (read only), our train/ and relabel/, the
#                                          # val rows of the merge check, data/sft/bench_v0_captions.jsonl (the caption
#                                          # file the teammate's by_time.py reads; scripts/27_bench_v0.py captions), and
#                                          # the commit of bench/ (runs/rl_v3_sftv0/bench_commit.txt)
# <brown-user> may also be given as user@ssh.ccv.brown.edu.
# Each rsync is one SSH login (password + Duo); an ssh ControlMaster entry in ~/.ssh/config avoids repeats.
# DEST=<dir> instead of a user: push into a local directory (to check what would be sent).
set -eo pipefail
cd "$(dirname "$0")/.."
usage() { echo "usage: bash train/sync.sh push|pull|push-rl <brown-user>"; exit 1; }
[ $# -ge 1 ] || usage
if [ -n "${DEST:-}" ]; then
  REMOTE=$DEST
else
  [ -n "${2:-}" ] || usage
  case "$2" in
    *@*) REMOTE="$2:CSCI2470" ;;                       # user@host given
    *)   REMOTE="$2@ssh.ccv.brown.edu:CSCI2470" ;;
  esac
fi
case "$1" in
  push)  # logs/ goes as an empty directory: Slurm opens logs/<job>.log before a job script runs
    [ -d data/sft ] || { echo "no data/sft/ in $(pwd): run the project's own train/sync.sh, not a copy (e.g. github/)"; exit 1; }
    rsync -avR --exclude __pycache__ --exclude .DS_Store --exclude 'logs/*' \
      relabel train scripts/21_eval_sft.py requirements-train.txt data/sft logs \
      data/out/l1_v0.jsonl data/out/l1_mido_v0.jsonl data/out/mt_v0.jsonl data/out/mt_mido_v0.jsonl \
      runs/s1_checks/rest_probe_prompts.jsonl "$REMOTE/" ;;
  push-rl)  # into ~/CSCI2470; on OSCAR, bash train/jobs/rl_v3_sftv0.sh layout copies the bench code into the
            # teammate's folder layout (~/midi_rl_oscar), where their job scripts expect it
    [ -f bench/rl/grpo.py ] && [ -f bench/v3/bench_v3_job.sh ] \
      || { echo "no bench/rl/grpo.py or bench/v3 in $(pwd)"; exit 1; }
    mkdir -p runs/rl_v3_sftv0
    { git log -1 --format='bench/ at %h (%ad) %s' --date=short -- bench 2>/dev/null || echo "bench/, commit unknown"
      [ -z "$(git status --porcelain -- bench 2>/dev/null)" ] || echo "  (with local changes in bench/)"
    } > runs/rl_v3_sftv0/bench_commit.txt
    rsync -avzR --exclude __pycache__ --exclude .DS_Store --exclude 'logs/*' \
      bench/v0 bench/v1 bench/v3 bench/rl bench/oscar \
      relabel train logs data/sft/bench_v0_captions.jsonl \
      data/sft/l1_v0_rest.jsonl data/sft/mt_v0_rest.jsonl data/sft/replay_r10.jsonl \
      runs/rl_v3_sftv0/bench_commit.txt "$REMOTE/" ;;
  pull)
    rsync -av --exclude 'gen_*.jsonl.tmp' "$REMOTE/runs/" runs/
    rsync -av "$REMOTE/logs/" logs/
    rsync -av "$REMOTE/train/requirements-train.lock.txt" train/ || echo "(no lock file yet)" ;;
  *) usage ;;
esac
