#!/bin/bash
# Run the caption-model comparison as sequential 1-GPU gpu-debug jobs: submit one, wait for it to end,
# check its stats file, then submit the next. Run detached on a login node:
#   setsid nohup bash ~/midi_rl_oscar/captions/run_cmp_seq.sh > ~/run_cmp_seq.log 2>&1 < /dev/null &
cd ~/midi_rl_oscar/captions || exit 1
REV38=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
HALF=8419   # 16,838 raw test captions = 2 x 8,419
F38="--no_thinking --language_model_only --max_num_seqs 128 --gpu_mem 0.94"

run() {  # run TAG PART OFFSET MODEL REVISION FLAGS
  local tag=$1 part=$2 off=$3 model=$4 rev=$5 flags=$6
  local id
  id=$(FLAGS="$flags" sbatch --parsable --export=ALL,MODEL=$model,REVISION=$rev,TAG=$tag,PART=$part,OFFSET=$off,LIMIT=$HALF captions_cmp_job.sh)
  echo "$(date -Is) submitted $id $tag $part"
  while squeue -h -j "$id" 2>/dev/null | grep -q .; do sleep 30; done
  sacct -j "$id" -X --format=JobID,State,Elapsed,NodeList -n
  if [ ! -s ~/scratch/midi_rl_oscar/captions_cmp/$tag/stats_${tag}_$part.json ]; then
    echo "$(date -Is) STOP: no stats for $tag $part"; tail -20 caps-cmp-$id.out; exit 1
  fi
  tail -8 caps-cmp-$id.out
}

run qwen38_27b p0of2 0     Qwen/Qwen3.8-27B-FP8 $REV38 "$F38"
run qwen38_27b p1of2 $HALF Qwen/Qwen3.8-27B-FP8 $REV38 "$F38"
run q3_30b_rerun p0of2 0     Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 "" ""
run q3_30b_rerun p1of2 $HALF Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 "" ""
echo "$(date -Is) ALL_DONE"
