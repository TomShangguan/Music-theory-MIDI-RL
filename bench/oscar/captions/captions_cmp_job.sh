#!/bin/bash
#SBATCH -J caps-cmp
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o %x-%j.out
# Caption-stripping model comparison (2026-11-16): one model, one GPU, from the raw captions.
#   sbatch --export=ALL,MODEL=Qwen/Qwen3.8-27B-FP8,REVISION=<sha>,TAG=qwen38_27b,LIMIT=300,FLAGS="--no_thinking --language_model_only" captions_cmp_job.sh
#   sbatch --export=ALL,MODEL=Qwen/Qwen3-30B-A3B-Instruct-2507-FP8,TAG=q3_30b_rerun captions_cmp_job.sh
# OFFSET + LIMIT run one part of the set (parts go one after another: 1 GPU at a time); PART names the part.
# PREFIX (default midicaps_test) names the output files; OUTSUB (default captions_cmp/$TAG) is the output dir under
# ~/scratch/midi_rl_oscar. With a PREFIX, stats are stats_<PREFIX>_<TAG>[_<PART>].json.
# Uses the separate env ~/envs/vllm032-cu129 (vLLM 0.32.0, torch 2.13.0+cu129); PYENV overrides it.
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PYENV=${PYENV:-~/envs/vllm032-cu129}
PY=$PYENV/bin/python
export PATH=$PYENV/bin:$PATH
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 TORCH_CUDA_ARCH_LIST=8.9
: "${MODEL:?}" "${TAG:?}"
INPUT=${INPUT:-midicaps_test_raw.jsonl}
OUT=~/scratch/midi_rl_oscar/${OUTSUB:-captions_cmp/$TAG}
NAME=$TAG${PART:+_$PART}
PREFIX_=${PREFIX:-midicaps_test}
STATS=$OUT/stats_${PREFIX:+${PREFIX}_}$NAME.json
mkdir -p "$OUT"
cd ~/midi_rl_oscar/captions
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
EXTRA="${FLAGS:-}"
[ -n "${LIMIT:-}" ] && EXTRA="$EXTRA --limit $LIMIT"
[ -n "${OFFSET:-}" ] && EXTRA="$EXTRA --offset $OFFSET"
[ -n "${REVISION:-}" ] && EXTRA="$EXTRA --revision $REVISION"
{ echo "job $SLURM_JOB_ID node $(hostname) model $MODEL rev ${REVISION:-default} flags '$EXTRA' $(date -Is)";
  sha256sum strip_captions.py "$INPUT"; } >> "$OUT/provenance.txt"
$PY strip_captions.py --input "$INPUT" --model "$MODEL" $EXTRA \
  --out "$OUT/${PREFIX_}_stripped_$NAME.jsonl" --rejects "$OUT/${PREFIX_}_rejected_$NAME.jsonl" \
  --stats "$STATS" > "$OUT/log_${PREFIX:+${PREFIX}_}$NAME.txt" 2>&1
echo "exit $?"
grep -v -E "it/s\]|Processed prompts|Gloo" "$OUT/log_${PREFIX:+${PREFIX}_}$NAME.txt" | grep -E "regex hits|startup|round|kept|Error|error|Traceback" | cut -c1-400 | tail -30
