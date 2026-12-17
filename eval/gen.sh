#!/bin/bash
#SBATCH -J eval-gen
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 4:00:00
# Stage 1: one MIDI-LLM checkpoint on the selected v3 items, caption only and caption + constraint, then decode.
# Benchmark sampling: 2,046 tokens, no time stop, T=1, top-p 0.98, top-k 50, seed 0.
#   sbatch --export=ALL,RUN=sft_2000,MODEL_NAME=sft,MODEL_PATH=/path/to/hf_checkpoint eval/gen.sh
# RUN         folder under ~/scratch/eval
# MODEL_NAME  label used in the results and charts (default base)
# MODEL_PATH  HF model id or a local folder vLLM can load: merged weights + tokenizer, not a LoRA adapter
#             (default the base MIDI-LLM)
# ITEMS_FROM  run whose items_*.jsonl are copied when RUN has none (default base_2000), so every model
#             answers the same prompts
# KINDS       prompt kinds to generate, each from items_<kind>.jsonl (default "caption constraint");
#             KINDS=key uses items_key.jsonl from make_key_items.py (caption + key sentence only)
set -euo pipefail
: "${RUN:?}"
MODEL_NAME=${MODEL_NAME:-base}
MODEL_PATH=${MODEL_PATH:-slseanwu/MIDI-LLM_Llama-3.2-1B}
ITEMS_FROM=${ITEMS_FROM:-base_2000}
KINDS=${KINDS:-caption constraint}
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PATH=~/envs/midillm-vllm/bin:$PATH
REPO=~/vmtr
OUT=~/scratch/eval/$RUN
mkdir -p "$OUT"
for kind in $KINDS; do
  [ -s "$OUT/items_$kind.jsonl" ] || cp ~/scratch/eval/$ITEMS_FROM/items_$kind.jsonl "$OUT/"
done
if [ -s "$OUT/model.txt" ] && [ "$(cat "$OUT/model.txt")" != "$MODEL_NAME" ]; then
  echo "$OUT already belongs to model '$(cat "$OUT/model.txt")'"; exit 1
fi
echo "$MODEL_NAME" > "$OUT/model.txt"
$PY -c "import torch; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))"
{ echo "job ${SLURM_JOB_ID:-} node $(hostname) $(date -Is) model $MODEL_NAME = $MODEL_PATH, seed 0, stop_s 0, kinds $KINDS";
  sha256sum "$REPO/bench/oscar/gen_vllm.py" "$OUT"/items_*.jsonl; } >> "$OUT/provenance.txt"
cd "$REPO/bench/oscar"
for kind in $KINDS; do
  if [ ! -s "$OUT/out_$kind.jsonl" ]; then
    $PY gen_vllm.py --model "$MODEL_PATH" --input "$OUT/items_$kind.jsonl" --output "$OUT/out_$kind.jsonl" \
      --stats "$OUT/stats.jsonl" --stop_s 0 --seed 0 --max_num_seqs 256 --fast_stop --async_sched ${GEN_ARGS:-}
  fi
  $PY "$REPO/eval/decode_midi.py" "$OUT/out_$kind.jsonl" "$OUT/midi_full_$kind" > "$OUT/decode_$kind.txt"
  tail -1 "$OUT/decode_$kind.txt"
done
echo GEN_DONE
