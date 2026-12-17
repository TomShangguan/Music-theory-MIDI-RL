#!/bin/bash
#SBATCH -J v3_orig
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH -o logs/%x-%j.out
# Benchmark v3 for the original MIDI-LLM (no fine-tuning): all 15,000 prompts of bench/v3/main.jsonl, as our other
# three models got them (the start model sft_v0 and the RL steps 200 and 390), so the four outputs score the same way.
# The teammate's bench/v3/bench_v3_job.sh gives the original model only the 8,000 prompts of main_range.jsonl (BASE=1)
# and takes the other 7,000 from a stored v0 run that this account does not have. This job is that script's
# generate() with main.jsonl as the input: no --model (gen_vllm.py's default, slseanwu/MIDI-LLM_Llama-3.2-1B from
# ~/scratch/hf, offline), 2,046 tokens, no time stop, n = 1, seed 0, FlashInfer sampler, one L40S on the regular gpu
# partition (about 70 minutes). A complete output is skipped, so the same line can be submitted again.
# Submitted by bash train/jobs/rl_v3_sftv0.sh bench-original, which sets ITEMS (the code mirror's bench/v3/main.jsonl)
# and OUT (~/scratch/midi_rl_oscar/main/v3_main_original): out_0of1.jsonl, stats.jsonl, provenance.txt, log_0of1.txt.
set -uo pipefail
: "${ITEMS:?}" "${OUT:?}"
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PATH=~/envs/midillm-vllm/bin:$PATH
SEED=${SEED:-0}
$PY -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" || exit 1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

n=$(grep -c . "$ITEMS")
mkdir -p "$OUT" || exit 1
if [ "$(cat "$OUT/out_0of1.jsonl" 2>/dev/null | wc -l)" -eq "$n" ]; then
  echo "$OUT: all $n samples are there already; skipped"
  exit 0
fi
( export PYTHONPATH=~/envs/fi_overlay VLLM_USE_FLASHINFER_SAMPLER=1 TORCH_CUDA_ARCH_LIST=8.9
  cd ~/midi_rl_oscar || exit 1
  { echo "job $SLURM_JOB_ID node $(hostname) shard 0/1 n 1 seed $SEED model base $(date -Is)";
    sha256sum gen_vllm.py "$ITEMS"; } >> "$OUT/provenance.txt"
  $PY gen_vllm.py --input "$ITEMS" --output "$OUT/out_0of1.jsonl" --stats "$OUT/stats.jsonl" \
    --shard 0/1 --n 1 --seed "$SEED" --max_num_seqs 256 --fast_stop --async_sched --stop_s 0 \
    > "$OUT/log_0of1.txt" 2>&1 )
rc=$?
grep -E "READY|STATS|Error" "$OUT/log_0of1.txt" | cut -c1-600
got=$(cat "$OUT/out_0of1.jsonl" 2>/dev/null | wc -l)
echo "$(date -Is) $OUT: generation exit code $rc; $got of $n samples written"
[ "$rc" -eq 0 ] && [ "$got" -eq "$n" ]
