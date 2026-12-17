#!/bin/bash
#SBATCH -J caps-rest
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 13:00:00
#SBATCH -o %x-%j.out
# Strip the MidiCaps train captions outside the RL environment's 10,000 (midicaps_train_rest_raw.jsonl, 141,547 rows)
# with the same model, revision, flags and script as the train10k run. ONE job on ONE GPU: the parts of SIZE captions
# run one after another inside it, each writing its own files when it ends.
#   sbatch captions_rest_job.sh
#   sbatch -p gpu-debug -t 0:20:00 --export=ALL,ROWS=300,SIZE=300,OUTSUB=captions_train_rest_smoke captions_rest_job.sh   # smoke test
# Resumable: a part whose stats file exists is skipped, so after a timeout or failure the same line continues.
# Measured on an L40S (train10k): 118 s to load the model per part, 4.1 captions/s -> about 10.3 h for all 15 parts.
# Output: ~/scratch/midi_rl_oscar/$OUTSUB (default captions_train_rest); join the parts with
#   merge_cmp.py --dir <that dir> --tag qwen38_27b --prefix midicaps_train_rest
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PYENV=${PYENV:-~/envs/vllm032-cu129}
PY=$PYENV/bin/python
export PATH=$PYENV/bin:$PATH
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TORCH_CUDA_ARCH_LIST=8.9
MODEL=Qwen/Qwen3.8-27B-FP8
REVISION=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
TAG=qwen38_27b
FLAGS="--no_thinking --language_model_only --max_num_seqs 128 --gpu_mem 0.94"
INPUT=${INPUT:-midicaps_train_rest_raw.jsonl}
PREFIX=${PREFIX:-midicaps_train_rest}
OUT=~/scratch/midi_rl_oscar/${OUTSUB:-captions_train_rest}
SIZE=${SIZE:-10000}
cd ~/midi_rl_oscar/captions || exit 1
ROWS=${ROWS:-$(wc -l < "$INPUT")}
N=$(( (ROWS + SIZE - 1) / SIZE ))
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
{ echo "job $SLURM_JOB_ID node $(hostname) model $MODEL rev $REVISION flags '$FLAGS' rows $ROWS size $SIZE parts $N $(date -Is)";
  sha256sum strip_captions.py "$INPUT"; } >> "$OUT/provenance.txt"
for ((i = 0; i < N; i++)); do
  part=$(printf "p%02dof%02d" "$i" "$N")
  stats=$OUT/stats_${PREFIX}_${TAG}_$part.json
  if [ -s "$stats" ]; then echo "$part: already done"; continue; fi
  off=$((i * SIZE))
  lim=$SIZE
  [ $((off + lim)) -gt "$ROWS" ] && lim=$((ROWS - off))
  log=$OUT/log_${PREFIX}_${TAG}_$part.txt
  echo "$(date -Is) $part: rows $off..$((off + lim - 1))"
  $PY strip_captions.py --input "$INPUT" --model "$MODEL" --revision "$REVISION" $FLAGS --offset "$off" --limit "$lim" \
    --out "$OUT/${PREFIX}_stripped_${TAG}_$part.jsonl" --rejects "$OUT/${PREFIX}_rejected_${TAG}_$part.jsonl" \
    --stats "$stats" > "$log" 2>&1
  rc=$?
  grep -v -E "it/s\]|Processed prompts|Gloo" "$log" | grep -E "startup|round|kept|Error|error|Traceback" | cut -c1-300 | tail -8
  if [ ! -s "$stats" ]; then echo "$(date -Is) $part FAILED (exit $rc); stopping"; exit 1; fi
done
echo "$(date -Is) ALL $N PARTS DONE"
