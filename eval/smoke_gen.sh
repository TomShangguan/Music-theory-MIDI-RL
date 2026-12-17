#!/bin/bash
#SBATCH -J midillm-smoke
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 0:30:00
# Smoke test of the base MIDI-LLM on 3 benchmark v3 items, as caption only and as caption + constraint.
# Same sampling as the benchmark runs (2,046 tokens, no time stop, T=1, top-p 0.98, top-k 50, seed 0).
# Without hxy's FlashInfer overlay (~/envs/fi_overlay): slower sampler, same distribution.
#   sbatch ~/vmtr/eval/smoke_gen.sh
set -euo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PATH=~/envs/midillm-vllm/bin:$PATH

REPO=~/vmtr
OUT=~/scratch/eval/smoke
mkdir -p "$OUT"
$PY -c "import torch; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))"

# 3 items from v3; caption-only copies get the stripped caption as their prompt.
head -3 "$REPO/bench/v3/main.jsonl" > "$OUT/items_constraint.jsonl"
$PY -c "
import json, sys
for l in open('$OUT/items_constraint.jsonl'):
    r = json.loads(l)
    print(json.dumps({'id': r['id'] + '_cap', 'caption_id': r['caption_id'], 'prompt': r['caption']}))
" > "$OUT/items_caption.jsonl"

cd "$REPO/bench/oscar"
for kind in caption constraint; do
  $PY gen_vllm.py --input "$OUT/items_$kind.jsonl" --output "$OUT/out_$kind.jsonl" \
    --stats "$OUT/stats.jsonl" --stop_s 0 --seed 0 --fast_stop
  $PY "$REPO/eval/decode_midi.py" "$OUT/out_$kind.jsonl" "$OUT/midi_$kind"
done
echo SMOKE_DONE
