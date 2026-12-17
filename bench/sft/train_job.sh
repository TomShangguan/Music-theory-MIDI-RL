#!/bin/bash
#SBATCH -J sft-train
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 5:00:00
#SBATCH -o %x-%j.out
# One fine-tuning run on a benchmark-style token file with the team's trainer (train/sft_lora.py of the team repo,
# copied unchanged to ~/midi_rl_oscar/team_sft). One GPU. Submitting the same line again resumes from the last
# checkpoint. Measured on an L40S: about 8,800 input tokens a second, 12.6 GiB of GPU memory, and 32 GiB of RAM
# and 7 minutes to load the whole sft_v2 file. A val pass over the file's val rows (19 minutes for sft_v2) runs at
# step 0 and at the end.
#   a finished short run, 1,357 steps = one eighth of sft_v2 (about 3.5 h):
#     sbatch --export=ALL,RUN=sft_v2_s1357,STEPS=1357,SAVE_EVERY=340 train_job.sh
#   one pass over sft_v2 (about 22 h):
#     sbatch -t 30:00:00 --export=ALL,RUN=sft_v2_e1,EPOCHS=1,SAVE_EVERY=1357 train_job.sh
#   one pass over sft_v4 (6,506 steps, about 11.5 h; DATA picks the token file):
#     sbatch -t 16:00:00 --export=ALL,RUN=sft_v4_e1,EPOCHS=1,SAVE_EVERY=650,DATA=$HOME/scratch/midi_rl_oscar/sft/data/sft_v4_tokens.jsonl train_job.sh
# Output: ~/scratch/midi_rl_oscar/sft/runs/$RUN (logs, summary) and sft/ckpt/$RUN/checkpoint-<step> (LoRA adapters).
set -uo pipefail
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
export PYTHONPATH=~/envs/sft_overlay PYTHONNOUSERSITE=1
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
: "${RUN:?set RUN to the name of the run}"
TEAM=~/midi_rl_oscar/team_sft
SFT=~/scratch/midi_rl_oscar/sft
DATA=${DATA:-$SFT/data/sft_v2_tokens.jsonl}
ARGS="--micro-tokens ${MICRO_TOKENS:-10000} --micro-labels ${MICRO_LABELS:-4096} --logging-steps ${LOG_EVERY:-10}"
if [ -n "${STEPS:-}" ]; then ARGS="$ARGS --max-steps $STEPS"
elif [ -n "${EPOCHS:-}" ]; then ARGS="$ARGS --epochs $EPOCHS"
else echo "set STEPS or EPOCHS"; exit 1; fi
[ -n "${SAVE_EVERY:-}" ] && ARGS="$ARGS --save-every $SAVE_EVERY"
mkdir -p "$SFT/runs/$RUN" "$SFT/ckpt"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -c "import torch, peft, accelerate; assert torch.cuda.is_available()" || exit 1
{ echo "job $SLURM_JOB_ID node $(hostname) $(date -Is) run $RUN args '$ARGS ${EXTRA:-}'";
  echo "team code: $(cat "$TEAM/COMMIT")";
  sha256sum "$TEAM"/train/*.py "$TEAM"/relabel/*.py "$DATA"; } | tee -a "$SFT/runs/$RUN/provenance.txt"
cd "$TEAM" || exit 1
$PY train/sft_lora.py --data "$DATA" --run "$SFT/runs/$RUN" --out-dir "$SFT/ckpt/$RUN" $ARGS ${EXTRA:-}
RC=$?
echo "$(date -Is) trainer exit code $RC"
ls -la "$SFT/ckpt/$RUN" 2>/dev/null
exit $RC
