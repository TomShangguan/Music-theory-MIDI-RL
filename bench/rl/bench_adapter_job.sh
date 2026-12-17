#!/bin/bash
#SBATCH -J rl-bench
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 1:00:00
#SBATCH -o %x-%j.out
# Benchmark one adapter of an RL run. One GPU, under an hour per shard.
# The first shard folds the adapter into the model the run started from (bench/rl/merge_adapter.py, with a check
# on the run's own rollouts that the merged model matches the adapter); every shard then generates its part of
# the benchmark's prompts with the settings of the SFT model's run (bench/sft/bench_ckpt_job.sh: 2,046 tokens,
# no time stop, same input file and seed, so the samples pair up item by item).
# The 15,000 prompts take about 66 minutes, so they run as two shards, one after the other:
#   A=$(sbatch --parsable --export=ALL,RUN=rl_pn_key2,STEP=40,SHARD=0/2 bench_adapter_job.sh)
#   sbatch --dependency=afterok:$A --export=ALL,RUN=rl_pn_key2,STEP=40,SHARD=1/2 bench_adapter_job.sh
# Shard i/2 takes items i, i+2, ...; the benchmark file lists 1,000 items per combination, so each shard has
# 500 of every combination.
# Output: ~/scratch/midi_rl_oscar/main/v0_main_${RUN}_step$STEP/out_<i>of<k>.jsonl (+ stats, provenance, merge.txt).
# Score with bench/v0/by_length.py (items: bench/v0/main.jsonl).
# Benchmark v3 (all 15,000 prompts of bench/v3/main.jsonl): one job on the regular partition, not gpu-debug,
# since merge plus generation take about 75 minutes:
#   sbatch -p gpu -t 2:00:00 --export=ALL,RUN=rl_v3_keyrange,STEP=200,PREFIX=v3_main,INPUT=$HOME/midi_rl_oscar/rl_code/bench/v3/main.jsonl bench_adapter_job.sh
# Output then: ~/scratch/midi_rl_oscar/main/v3_main_${RUN}_step$STEP/out_0of1.jsonl; score with bench/v3/score.py.
set -uo pipefail
module load python/3.11.11-5e66 cuda/12.9.0-cinr
PY=~/envs/midillm-vllm/bin/python
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PATH=~/envs/midillm-vllm/bin:$PATH
: "${RUN:?set RUN}" "${STEP:?set STEP}"
SHARD=${SHARD:-0/1}
SEED=${SEED:-0}
INPUT=${INPUT:-main_p148.jsonl}
RL=~/scratch/midi_rl_oscar/rl
ADAPTER=$RL/$RUN/adapters/step_$(printf %05d "$STEP")
MERGED=$RL/merged/${RUN}_step$STEP
OUT=~/scratch/midi_rl_oscar/main/${PREFIX:-v0_main}_${RUN}_step$STEP
mkdir -p "$OUT" "$RL/merged"
$PY -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))" || exit 1
if [ ! -f "$MERGED/MERGED_OK" ]; then
  [ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter at $ADAPTER"; exit 1; }
  BASE=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['model'])" "$RL/$RUN/args.json") || exit 1
  CHECK=$RL/$RUN/rollouts/step_$(printf %05d $((STEP + 1))).jsonl      # sampled with this adapter
  [ -f "$CHECK" ] || { echo "no rollouts at $CHECK"; exit 1; }
  rm -rf "${MERGED:?}"
  $PY ~/midi_rl_oscar/rl_code/bench/rl/merge_adapter.py "$ADAPTER" "$MERGED" --model "$BASE" --check "$CHECK" \
      2>&1 | grep -v Warning | tee "$OUT/merge.txt"
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "merge failed"; exit 1; }
  grep -q "CHECK OK" "$OUT/merge.txt" || { echo "merge check did not pass"; exit 1; }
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
