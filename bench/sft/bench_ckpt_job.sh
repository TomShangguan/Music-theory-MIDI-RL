#!/bin/bash
#SBATCH -J sft-bench
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o %x-%j.out
# Benchmark one checkpoint of a fine-tuning run. One GPU, under an hour per shard.
# The first shard merges the checkpoint's LoRA adapter into MIDI-LLM (bench/sft/merge_peft.py, with a check that the
# merged model matches the adapter); every shard then generates its part of the benchmark's prompts with the
# settings of the base model's run (bench/oscar/main_job.sh with EXTRA="--stop_s 0": 2,046 tokens, no time stop).
# The 15,000 prompts take about 66 minutes, so they run as two shards, one after the other:
#   A=$(sbatch --parsable --export=ALL,RUN=sft_v2_s1357,STEP=1357,SHARD=0/2 bench_ckpt_job.sh)
#   sbatch --dependency=afterok:$A --export=ALL,RUN=sft_v2_s1357,STEP=1357,SHARD=1/2 bench_ckpt_job.sh
# Output: ~/scratch/midi_rl_oscar/main/v0_main_${RUN}_step$STEP/out_<i>of<k>.jsonl (+ stats, provenance, merge.txt).
# Score with bench/v0/by_length.py and bench/v0/analyze_main.py (items: bench/v0/main.jsonl).
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PATH=~/envs/midillm-vllm/bin:$PATH
: "${RUN:?set RUN}" "${STEP:?set STEP}"
SHARD=${SHARD:-0/1}
SEED=${SEED:-0}
INPUT=${INPUT:-main_p148.jsonl}
SFT=~/scratch/midi_rl_oscar/sft
ADAPTER=$SFT/ckpt/$RUN/checkpoint-$STEP
MERGED=$SFT/merged/${RUN}_step$STEP
OUT=~/scratch/midi_rl_oscar/main/v0_main_${RUN}_step$STEP
mkdir -p "$OUT" "$SFT/merged"
$PY -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" || exit 1
if [ ! -f "$MERGED/MERGED_OK" ]; then
  [ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter at $ADAPTER"; exit 1; }
  rm -rf "${MERGED:?}"
  PYTHONPATH=~/envs/sft_overlay PYTHONNOUSERSITE=1 $PY ~/midi_rl_oscar/rl_code/bench/sft/merge_peft.py \
      "$ADAPTER" "$MERGED" --check "$SFT/data/sft_v2_tokens_probe.jsonl" 2>&1 | tee "$OUT/merge.txt"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "merge failed"; exit 1; }
  touch "$MERGED/MERGED_OK"
fi
export PYTHONPATH=~/envs/fi_overlay VLLM_USE_FLASHINFER_SAMPLER=1 TORCH_CUDA_ARCH_LIST=8.9
cd ~/midi_rl_oscar || exit 1
i=${SHARD%/*}; k=${SHARD#*/}
{ echo "job $SLURM_JOB_ID node $(hostname) shard $SHARD n 1 seed $SEED model $MERGED $(date -Is)";
  sha256sum gen_vllm.py "$INPUT" "$ADAPTER/adapter_model.safetensors"; } >> "$OUT/provenance.txt"
$PY gen_vllm.py --input "$INPUT" --output "$OUT/out_${i}of${k}.jsonl" --stats "$OUT/stats.jsonl" \
  --shard "$SHARD" --n 1 --seed "$SEED" --max_num_seqs 256 --fast_stop --async_sched --stop_s 0 --model "$MERGED" \
  > "$OUT/log_${i}of${k}.txt" 2>&1
RC=$?
grep -E "READY|STATS|Error" "$OUT/log_${i}of${k}.txt" | cut -c1-600
echo "generation exit code $RC; $(wc -l < "$OUT/out_${i}of${k}.jsonl" 2>/dev/null) samples written"
exit $RC
