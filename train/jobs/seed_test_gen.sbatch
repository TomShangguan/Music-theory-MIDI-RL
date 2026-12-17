#!/bin/bash
#SBATCH -J seed_gen
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH -o logs/%x-%j.out
# Seed test generation (items: scripts/32_seed_test_items.py): every model in MODELS samples every line of
# data/seedtest/gen_items.jsonl once (kinds A, B, C of every item), with the benchmark's settings: the teammate's
# gen_vllm.py from their layout (~/midi_rl_oscar), 2,046 new tokens, no time stop, temperature 1.0, top-p 0.98,
# top-k 50, n = 1, seed 0, FlashInfer sampler. Kind C's bar-1 tokens go in as "prefix_tokens" (after the AMT start
# token; the output keeps them in front). Regular gpu partition, one L40S (the FlashInfer overlay is built for it).
# MODELS (default: all four, one after the other; a model whose output is already complete is skipped, so the same
# line can be submitted again):
#   base               the original MIDI-LLM
#   sftv0              the merged sft_v0 (MERGED)
#   step200, step390   the RL run rl_v3_sftv0_keyrange (train/jobs/rl_v3_sftv0.sh) at that step, as the teammate's
#                      bench/rl/bench_adapter_job.sh merged it for benchmark v3: $RL_MERGED/<run>_step<N> (MERGED_OK)
# 2026-12-04: base and sftv0, ~27 min each. 2026-12-05: step200 and step390 added (base and sftv0 skipped).
#   cd ~/CSCI2470 && sbatch train/jobs/seed_test_gen.sbatch
# Output: $OUT/<model>/out_0of1.jsonl, stats.jsonl, provenance.txt, log_0of1.txt
#         (OUT=/oscar/scratch/$USER/csci2470/seedtest). Then train/jobs/seed_test_score.sbatch and seed_test_repeat.sbatch.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$HOME/CSCI2470}" || exit 1
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PATH=~/envs/midillm-vllm/bin:$PATH
INPUT=${INPUT:-$PWD/data/seedtest/gen_items.jsonl}
OUT=${OUT:-/oscar/scratch/$USER/csci2470/seedtest}
MERGED=${MERGED:-/oscar/scratch/$USER/csci2470/merged/sft_v0_r10_step1383}
RL_MERGED=${RL_MERGED:-$HOME/scratch/midi_rl_oscar/rl/merged}   # bench_adapter_job.sh's merged RL steps
RL_RUN=${RL_RUN:-rl_v3_sftv0_keyrange}
MODELS=${MODELS:-base sftv0 step200 step390}
GEN=~/midi_rl_oscar   # gen_vllm.py, midi_llm_utils.py, topk_logitsproc.py

[ -f "$INPUT" ] || { echo "no $INPUT (push data/seedtest first)"; exit 1; }
[ -f "$GEN/gen_vllm.py" ] || { echo "no $GEN/gen_vllm.py (the teammate's layout from the RL runs)"; exit 1; }
grep -q prefix_tokens "$GEN/gen_vllm.py" || { echo "$GEN/gen_vllm.py cannot take prefix_tokens (old copy)"; exit 1; }
$PY -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" || exit 1
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

model_dir() {   # model_dir NAME: the folder gen_vllm.py gets as --model; nothing for the original MIDI-LLM
  case "$1" in
    base) echo "" ;;
    sftv0) echo "$MERGED" ;;
    step[0-9]*) echo "$RL_MERGED/${RL_RUN}_step${1#step}" ;;
    *) return 1 ;;
  esac
}

generate() {   # generate NAME: every line of INPUT with that model, unless its output is complete already
  local name=$1 out=$OUT/$1 model n got rc
  n=$(grep -c . "$INPUT")
  if [ "$(cat "$out/out_0of1.jsonl" 2>/dev/null | wc -l)" -eq "$n" ]; then
    echo "$out: all $n samples are there already; skipped"
    return 0
  fi
  model=$(model_dir "$name") || { echo "$name: not a model name (base, sftv0, step<N>)"; return 1; }
  if [ -n "$model" ] && [ ! -f "$model/MERGED_OK" ]; then
    echo "$name: no $model/MERGED_OK (not merged, or gone in a scratch purge)"
    return 1
  fi
  mkdir -p "$out"
  ( export PYTHONPATH=~/envs/fi_overlay VLLM_USE_FLASHINFER_SAMPLER=1 TORCH_CUDA_ARCH_LIST=8.9
    cd "$GEN" || exit 1
    { echo "job ${SLURM_JOB_ID:-} node $(hostname) $name model ${model:-base} n 1 seed 0 $(date -Is)";
      sha256sum gen_vllm.py "$INPUT"; } >> "$out/provenance.txt"
    $PY gen_vllm.py --input "$INPUT" --output "$out/out_0of1.jsonl" --stats "$out/stats.jsonl" \
      --shard 0/1 --n 1 --seed 0 --max_tokens 2046 --max_num_seqs 256 --fast_stop --async_sched --stop_s 0 \
      ${model:+--model "$model"} > "$out/log_0of1.txt" 2>&1 )
  rc=$?
  grep -E "READY|STATS|Error" "$out/log_0of1.txt" | cut -c1-400
  got=$(cat "$out/out_0of1.jsonl" 2>/dev/null | wc -l)
  echo "$(date -Is) $name: exit code $rc; $got of $n samples"
  [ "$rc" -eq 0 ] && [ "$got" -eq "$n" ]
}

RC=0
for name in $MODELS; do
  generate "$name" || RC=1
done
echo "$(date -Is) done, exit code $RC"
exit $RC
