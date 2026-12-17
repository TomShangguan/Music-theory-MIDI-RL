#!/bin/bash
#SBATCH -J v3-bench
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH -o %x-%j.out
# Benchmark v3 generation: one GPU on the regular gpu partition (it takes hours, so not gpu-debug), one shard.
#   1. RUN + STEP: a checkpoint of a fine-tuning run. Its LoRA adapter is merged into MIDI-LLM
#      (bench/sft/merge_peft.py, with its check that the merged model matches the adapter), then the merged model
#      generates all 15,000 prompts of bench/v3/main.jsonl.
#   2. BASE=1: the base model generates the 8,000 prompts of bench/v3/main_range.jsonl. Its stored v0 run
#      (v0_main_p148) covers the other 7,000 items, which v3 shares with v0.
# Settings are those of every earlier benchmark run (bench/sft/bench_ckpt_job.sh): 2,046 tokens, no time stop,
# n = 1, seed 0. A part whose output is already complete is skipped, so the same line can be submitted again.
#   sbatch --dependency=afterok:<training job> --export=ALL,RUN=sft_v5_e1,STEP=2409,BASE=1 bench_v3_job.sh
# Expected: 15,000 prompts took about 66 minutes on an L40S, so both parts together about 1 h 50 min.
# Output: ~/scratch/midi_rl_oscar/main/v3_main_${RUN}_step$STEP/ and ~/scratch/midi_rl_oscar/main/v3_range_base/
#         (out_0of1.jsonl, stats.jsonl, provenance.txt, log_0of1.txt; merge.txt for a checkpoint).
# Score with bench/v3/score.py.
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PATH=~/envs/midillm-vllm/bin:$PATH
SEED=${SEED:-0}
SFT=~/scratch/midi_rl_oscar/sft
MAIN=~/scratch/midi_rl_oscar/main
V3=~/midi_rl_oscar/rl_code/bench/v3
$PY -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" || exit 1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

generate() {   # generate INPUT OUT_DIR [MODEL_DIR]: every prompt of INPUT, with the base model unless MODEL_DIR is given
  local input=$1 out=$2 model=${3:-} n got rc
  n=$(grep -c . "$input")
  mkdir -p "$out"
  if [ "$(cat "$out/out_0of1.jsonl" 2>/dev/null | wc -l)" -eq "$n" ]; then
    echo "$out: all $n samples are there already; skipped"
    return 0
  fi
  ( export PYTHONPATH=~/envs/fi_overlay VLLM_USE_FLASHINFER_SAMPLER=1 TORCH_CUDA_ARCH_LIST=8.9
    cd ~/midi_rl_oscar || exit 1
    { echo "job $SLURM_JOB_ID node $(hostname) shard 0/1 n 1 seed $SEED model ${model:-base} $(date -Is)";
      sha256sum gen_vllm.py "$input"; } >> "$out/provenance.txt"
    $PY gen_vllm.py --input "$input" --output "$out/out_0of1.jsonl" --stats "$out/stats.jsonl" \
      --shard 0/1 --n 1 --seed "$SEED" --max_num_seqs 256 --fast_stop --async_sched --stop_s 0 \
      ${model:+--model "$model"} > "$out/log_0of1.txt" 2>&1 )
  rc=$?
  grep -E "READY|STATS|Error" "$out/log_0of1.txt" | cut -c1-600
  got=$(cat "$out/out_0of1.jsonl" 2>/dev/null | wc -l)
  echo "$(date -Is) $out: generation exit code $rc; $got of $n samples written"
  [ "$rc" -eq 0 ] && [ "$got" -eq "$n" ]
}

merge() {   # merge ADAPTER MERGED OUT_DIR: fold the adapter into MIDI-LLM once, with the script's own check
  local adapter=$1 merged=$2 out=$3
  [ -f "$merged/MERGED_OK" ] && return 0
  [ -f "$adapter/adapter_model.safetensors" ] || { echo "no adapter at $adapter"; return 1; }
  rm -rf "${merged:?}"
  PYTHONPATH=~/envs/sft_overlay PYTHONNOUSERSITE=1 $PY ~/midi_rl_oscar/rl_code/bench/sft/merge_peft.py \
      "$adapter" "$merged" --check "${CHECK:-$SFT/data/sft_v5_tokens.jsonl}" 2>&1 | tee "$out/merge.txt"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "merge failed"; return 1; }
  grep -q "merge check OK" "$out/merge.txt" || { echo "merge check did not pass"; return 1; }
  sha256sum "$adapter/adapter_model.safetensors" >> "$out/provenance.txt"
  touch "$merged/MERGED_OK"
}

RC=0
if [ -n "${RUN:-}" ]; then
  : "${STEP:?set STEP with RUN}"
  OUT=$MAIN/v3_main_${RUN}_step$STEP
  MERGED=$SFT/merged/${RUN}_step$STEP
  mkdir -p "$OUT" "$SFT/merged"
  if merge "$SFT/ckpt/$RUN/checkpoint-$STEP" "$MERGED" "$OUT"; then
    generate "$V3/main.jsonl" "$OUT" "$MERGED" || RC=1
  else
    RC=1
  fi
fi
if [ "${BASE:-0}" = 1 ]; then
  generate "$V3/main_range.jsonl" "$MAIN/v3_range_base" || RC=1
fi
echo "$(date -Is) done, exit code $RC"
exit $RC
