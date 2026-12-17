#!/bin/bash
#SBATCH -J midillm-readprobe
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0:30:00
#SBATCH -o %x-%j.out
# Request-reading probe (bench/rl/read_probe.py): forward passes only, a few minutes per model.
#   sbatch --export=ALL,TAG=read_probe_v5,N=400 read_probe_job.sh
# Output: ~/scratch/midi_rl_oscar/rl/$TAG
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
: "${TAG:?}"
RL=/users/xhuan175/scratch/midi_rl_oscar/rl
SFT=/users/xhuan175/scratch/midi_rl_oscar/sft
OUT=$RL/$TAG
mkdir -p "$OUT"
cd ~/midi_rl_oscar/rl_code
$PY -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" || exit 1
K=$RL/merged/rl_v3_keyrange_step200
{ echo "job $SLURM_JOB_ID node $(hostname) $(date -Is) n ${N:-400}"; sha256sum bench/rl/read_probe.py bench/rl/grpo.py bench/rl/credit.py bench/v3/prompts_v3.py bench/v0/prompts.py; } >> "$OUT/provenance.txt"
# SET=pairs: the paired-range run (rl_v3_pairs_target_w1) at four steps, next to the model it started from.
if [ "${SET:-first}" = pairs ]; then
  P=$RL/rl_v3_pairs_target_w1/adapters
  MODELS="rl_keyrange=$K rl_pairs_s100=$K@$P/step_00100 rl_pairs_s130=$K@$P/step_00130 rl_pairs_s160=$K@$P/step_00160 rl_pairs_s190=$K@$P/step_00190"
elif [ "${SET:-first}" = pairs2 ]; then
  # the window-pair run with key credit (rl_v3_pairs2_key) at four steps, next to the model it started from
  P=$RL/rl_v3_pairs2_key/adapters
  MODELS="rl_keyrange=$K rl_pairs2_s100=$K@$P/step_00100 rl_pairs2_s150=$K@$P/step_00150 rl_pairs2_s170=$K@$P/step_00170 rl_pairs2_s180=$K@$P/step_00180"
else
  MODELS="base=slseanwu/MIDI-LLM_Llama-3.2-1B sft_v5=$SFT/merged/sft_v5_e1_step2409 rl_keyrange=$K rl_target=$K@$RL/rl_v3_target_w1/adapters/step_00190 rl_dense_w10=$K@$RL/rl_v3_dense_w10/adapters/step_00190"
fi
$PY bench/rl/read_probe.py --data "$SFT/data/sft_v5.jsonl" --out "$OUT" --n "${N:-400}" --models $MODELS \
  > "$OUT/log_$SLURM_JOB_ID.txt" 2>&1
grep -E "CASES|RESULT|MODEL|DONE|Error|error|Traceback" "$OUT/log_$SLURM_JOB_ID.txt" | cut -c1-400
