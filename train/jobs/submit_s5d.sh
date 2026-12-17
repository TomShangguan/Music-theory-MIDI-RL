#!/bin/bash
# S5d (PLAN.md): submit the two runs and every job that waits for them. From the repo root on OSCAR:
#   bash train/jobs/submit_s5d.sh
# sft_v0_r10 / sft_v0_r20 = L1 + MT + replay_r10 / replay_r20 (train.sbatch, one GPU each; smoke 9411447: ~3.7 /
# ~4.8 h on a 3090). Then, each only once its training job has ended without error (Slurm afterok; the free account
# runs 2 GPUs at once, the rest waits in the queue): ev3_* = generation + scoring of L1 val and MT val at the end of
# epoch 3 (the main result), dg_s5d = the S5b degradation check on both runs' epoch 3, ev12_* = epochs 1 and 2.
# A job that failed: resubmit only its own line below (train.sbatch resumes from the last checkpoint; gen_eval.sbatch
# and degrade.sbatch skip the files they already wrote), then the jobs that waited for it (cancelled by Slurm).
set -euo pipefail
cd "$(dirname "$0")/../.."
D=data/sft
EV=$D/l1_v0_rest.jsonl,$D/mt_v0_rest.jsonl
for F in l1_v0_rest mt_v0_rest replay_r10 replay_r20; do
  [ -s "$D/$F.jsonl" ] || { echo "[s5d] missing $D/$F.jsonl: push first (Mac: bash train/sync.sh push <user>)"; exit 1; }
done
for R in sft_v0_r10 sft_v0_r20; do
  [ ! -e "runs/$R" ] || { echo "[s5d] runs/$R exists: submitted before? To resume, resubmit only its train.sbatch line"; exit 1; }
done
if [ -n "$(squeue -h -u "$USER" -n sft_v0_r10,sft_v0_r20 -o %i)" ]; then
  echo "[s5d] sft_v0_r10 / sft_v0_r20 already in the queue (squeue -u $USER)"; exit 1
fi
sub() { sbatch --parsable --kill-on-invalid-dep=yes "$@" | cut -d';' -f1; }
J10=$(sub -J sft_v0_r10 train/jobs/train.sbatch sft_v0_r10 "$EV,$D/replay_r10.jsonl")
J20=$(sub -J sft_v0_r20 train/jobs/train.sbatch sft_v0_r20 "$EV,$D/replay_r20.jsonl")
E10=$(sub -d "afterok:$J10" -J ev3_r10 train/jobs/gen_eval.sbatch sft_v0_r10 "$EV" --epochs 3)
E20=$(sub -d "afterok:$J20" -J ev3_r20 train/jobs/gen_eval.sbatch sft_v0_r20 "$EV" --epochs 3)
DG=$(sub -d "afterok:$J10:$J20" -J dg_s5d train/jobs/degrade.sbatch sft_v0_r10/checkpoint-1383 sft_v0_r20/checkpoint-1557)
F10=$(sub -d "afterok:$J10" -J ev12_r10 train/jobs/gen_eval.sbatch sft_v0_r10 "$EV" --epochs 1 2)
F20=$(sub -d "afterok:$J20" -J ev12_r20 train/jobs/gen_eval.sbatch sft_v0_r20 "$EV" --epochs 1 2)
echo "[s5d] submitted: sft_v0_r10 $J10, sft_v0_r20 $J20 | ev3_r10 $E10, ev3_r20 $E20, dg_s5d $DG | ev12_r10 $F10, ev12_r20 $F20"
squeue -u "$USER" -o "%.10i %.10j %.9T %.10M %R"
