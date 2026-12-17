#!/bin/bash
#SBATCH -J midillm-main
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o %x-%j.out
# Benchmark generation with the fastest measured setting (see SPEED.md):
# FlashInfer sampler + async scheduling + set-based stop check, max_num_seqs 256.
#   sbatch --export=ALL,INPUT=main.jsonl,TAG=v0_main,SHARD=0/2,N=1 main_job.sh   (one job per shard)
#   EXTRA="--max_tokens 1854 --max_model_len 4224" passes extra gen_vllm.py flags (no commas: sbatch --export splits on them)
# Output: ~/scratch/midi_rl_oscar/main/$TAG/out_<i>of<k>.jsonl (+ stats.jsonl, provenance)
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTHONPATH=~/envs/fi_overlay VLLM_USE_FLASHINFER_SAMPLER=1 TORCH_CUDA_ARCH_LIST=8.9
export PATH=~/envs/midillm-vllm/bin:$PATH
: "${INPUT:?}" "${TAG:?}"
SHARD=${SHARD:-0/1}
N=${N:-1}
SEED=${SEED:-0}
OUT=~/scratch/midi_rl_oscar/main/$TAG
mkdir -p "$OUT"
cd ~/midi_rl_oscar
$PY -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" || exit 1
i=${SHARD%/*}; k=${SHARD#*/}
{ echo "job $SLURM_JOB_ID node $(hostname) shard $SHARD n $N seed $SEED extra '${EXTRA:-}' $(date -Is)";
  sha256sum gen_vllm.py "$INPUT"; } >> "$OUT/provenance.txt"
$PY gen_vllm.py --input "$INPUT" --output "$OUT/out_${i}of${k}.jsonl" --stats "$OUT/stats.jsonl" \
  --shard "$SHARD" --n "$N" --seed "$SEED" --max_num_seqs 256 --fast_stop --async_sched ${EXTRA:-} \
  > "$OUT/log_${i}of${k}.txt" 2>&1
grep -E "READY|STATS|Error" "$OUT/log_${i}of${k}.txt" | cut -c1-600
