#!/bin/bash
#SBATCH -J midillm-speed
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o %x-%j.out
# Throughput of gen_vllm.py under several settings, on one GPU.
#   CONFIGS="name=arg+arg+... name2=..."   ('+' stands for a space in the gen_vllm.py args)
#   a name starting with p2x runs two engines on the GPU (each gets half the items and --gpu_mem 0.44)
#   FLASHINFER=1 uses FlashInfer's top-k/top-p sampler (overlay in ~/envs/fi_overlay, JIT-built once)
#   CONFIGS=smoke runs 12 prompts and the sanity script.
set -uo pipefail
module load python/3.11.11-5e66
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
if [ -n "${FLASHINFER:-}" ]; then
  module load cuda/12.9.0-cinr
  export PYTHONPATH=~/envs/fi_overlay VLLM_USE_FLASHINFER_SAMPLER=1 TORCH_CUDA_ARCH_LIST=8.9
  export PATH=~/envs/midillm-vllm/bin:$PATH  # the JIT build calls ninja from PATH
fi
CODE=~/midi_rl_oscar
OUT=${OUT:-~/scratch/midi_rl_oscar/speed}
INPUT=${INPUT:-speed_prompts.jsonl}
STATS="$OUT/stats.jsonl"
mkdir -p "$OUT"
cd "$CODE"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" || exit 1

for c in ${CONFIGS:?set CONFIGS}; do
  name=${c%%=*}
  args=""
  [[ $c == *=* ]] && args=${c#*=} && args=${args//+/ }
  echo "=== $name [$args] $(date +%T)"
  if [ "$name" = smoke ]; then
    $PY gen_vllm.py --input "$INPUT" --output "$OUT/smoke.jsonl" --limit 12 $args 2>&1 | grep -E "READY|STATS|Error"
    $PY sanity.py --vllm "$OUT/smoke.jsonl" --local structure_outputs --decode 3 --decode_dir "$OUT/smoke_mid" | tail -6
  elif [[ $name == p2x* ]]; then
    B="$OUT/barrier_$name"; rm -rf "$B"
    $PY gen_vllm.py --input "$INPUT" --output "$OUT/${name}_0.jsonl" --stats "$STATS" $args \
      --gpu_mem 0.44 --shard 0/2 --barrier "$B" > "$OUT/${name}_0.log" 2>&1 &
    P0=$!
    # start the second engine only after the first has finished profiling memory
    for i in $(seq 600); do grep -q READY "$OUT/${name}_0.log" && break; kill -0 $P0 2>/dev/null || break; sleep 1; done
    $PY gen_vllm.py --input "$INPUT" --output "$OUT/${name}_1.jsonl" --stats "$STATS" $args \
      --gpu_mem 0.44 --shard 1/2 --barrier "$B" > "$OUT/${name}_1.log" 2>&1 &
    P1=$!
    wait $P0 $P1
    grep -h -E "READY|STATS|Error" "$OUT/${name}_0.log" "$OUT/${name}_1.log" | cut -c1-600
  else
    $PY gen_vllm.py --input "$INPUT" --output "$OUT/$name.jsonl" --stats "$STATS" $args > "$OUT/$name.log" 2>&1
    grep -E "READY|STATS|Error" "$OUT/$name.log" | cut -c1-600
  fi
done
echo "=== done $(date +%T)"
