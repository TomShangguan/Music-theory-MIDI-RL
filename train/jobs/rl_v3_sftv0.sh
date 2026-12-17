#!/bin/bash
# RL from our sft_v0 with the teammate's benchmark-v3 recipe, then benchmark v3 for the start model and for the
# step-200 adapter. Their code and job scripts run unchanged (bench/{v0,v1,v3,rl,oscar}):
#   start model  bench/v3/bench_v3_job.sh with RUN=sft_v0_r10 STEP=1383: all 15,000 prompts of bench/v3/main.jsonl,
#                one shard, seed 0, no time stop, 2,046 tokens. It finds our merged sft_v0 through a link, whose
#                MERGED_OK makes it skip the merge. Output ~/scratch/midi_rl_oscar/main/v3_main_sft_v0_r10_step1383/
#   RL           bench/rl/rl_job.sh, run rl_v3_sftv0_keyrange: the EXTRA of their run rl_v3_keyrange
#                (bench/rl/runs/rl_v3_keyrange/provenance.txt, line 1) with only --model changed; budget 228 min in
#                one 4:10:00 job; SYNC=1 runs the adapter hand-off check first
#   step 200     bench/rl/bench_adapter_job.sh with PREFIX=v3_main, INPUT=.../bench/v3/main.jsonl: the adapter
#                folded into merged sft_v0 (checked on the run's step-201 rollouts), then all 15,000 prompts
#   tables       bench/rl/blocks.py, rollout_check_v3.py (10/20/30 s) and replay_range_v3.py on our run, as the
#                teammate made them for rl_v3_keyrange: a CPU job, train/jobs/rl_v3_tables.sbatch
#   original     train/jobs/bench_v3_original.sbatch: the original MIDI-LLM on the same 15,000 prompts (bench_v3_job.sh's
#                generate() with no --model; their BASE=1 gives it only the 8,000 range prompts).
#                Output ~/scratch/midi_rl_oscar/main/v3_main_original/
# Every GPU job goes to the regular gpu partition (-p gpu), not gpu-debug. The free QoS allows 2 GPUs and 12 CPUs
# at once: the start model's job (4 CPUs) and the RL job (8 CPUs) fit together.
# The layout is the teammate's (bench/oscar/README.md): ~/midi_rl_oscar (copy of bench/oscar),
# ~/midi_rl_oscar/rl_code/bench (copy of bench/{v0,v1,v3,rl,oscar}), ~/envs/midillm-vllm and ~/envs/fi_overlay
# (FlashInfer 0.3.1 for vLLM's sampler; L40S), ~/scratch/midi_rl_oscar/{rl,main,sft/merged}.
# Run on OSCAR from ~/CSCI2470, after bash train/sync.sh push-rl <brown-user> on the Mac. Slurm logs go to logs/.
#   bash train/jobs/rl_v3_sftv0.sh flashinfer    login node, once, after bench/oscar/setup_env.sh: FlashInfer 0.3.1
#                                                for vLLM's sampler into ~/envs/fi_overlay
#   bash train/jobs/rl_v3_sftv0.sh layout        login node: checks, the code into the layout, the merged-model link
#   bash train/jobs/rl_v3_sftv0.sh bench-start   the start model on the 15,000 v3 prompts (-t 2:00:00, ~70 min)
#   bash train/jobs/rl_v3_sftv0.sh bench-original  the original MIDI-LLM on the 15,000 v3 prompts (-t 2:00:00)
#   bash train/jobs/rl_v3_sftv0.sh rl            the RL run (-t 4:10:00, budget 228 min, SYNC=1)
#       resuming from ckpt.pt needs a walltime and a budget ~8 min under it: T=1:30:00 BUDGET=80 bash ... rl
#   bash train/jobs/rl_v3_sftv0.sh bench-rl 200  the step-200 adapter on the 15,000 v3 prompts (-t 2:00:00)
#   bash train/jobs/rl_v3_sftv0.sh tables        the teammate's training tables on our run (CPU job on batch)
#   bash train/jobs/rl_v3_sftv0.sh report STAGE  bench-start | bench-original | rl | bench-rl 200 | tables:
#                                                what to paste back
#   bash train/jobs/rl_v3_sftv0.sh collect       the run's logs, rollouts and tables -> runs/rl_v3_sftv0/; each
#                                                benchmark output that check_outputs.py passes -> runs/bench_v3/<tag>/;
#                                                then on the Mac: bash train/sync.sh pull <brown-user>
# T sets a job's walltime; SB_OPTS adds sbatch options to every job, e.g. SB_OPTS=--exclude=gpu3005.
set -uo pipefail
SELF=$(readlink -f "$0")
cd "$(dirname "$SELF")/../.." || exit 1
ROOT=$(pwd)
SRC=$ROOT/bench                                 # the teammate's code as pushed from the Mac (read only)
MRO=$HOME/midi_rl_oscar
CODE=$MRO/rl_code/bench
SCR=$HOME/scratch/midi_rl_oscar
eval "$(grep -E '^export CKPT_ROOT=' "$ROOT/train/jobs/env.sh")"          # our checkpoint folder, as in env.sh
MERGED=${MERGED:-$(dirname "$CKPT_ROOT")/merged/sft_v0_r10_step1383}     # = train/jobs/merge_sft.sbatch's OUT
START_RUN=sft_v0_r10
START_STEP=1383
LINK=$SCR/sft/merged/${START_RUN}_step$START_STEP   # where bench_v3_job.sh looks for RUN=sft_v0_r10 STEP=1383
START_TAG=v3_main_${START_RUN}_step$START_STEP
ORIG_TAG=v3_main_original                         # the original MIDI-LLM's v3 output (bench-original)
RUN=rl_v3_sftv0_keyrange
REF=$CODE/rl/runs/rl_v3_keyrange                  # the teammate's run whose recipe this repeats
V3_ITEMS=$CODE/v3/main.jsonl
# Their EXTRA without --model (rl_report.py args checks the resulting args.json against theirs; rl checks this string
# against their provenance.txt before it submits).
RECIPE="--bench v3 --lr 1e-4 --chance_cap 1.0 --scale_ema 0.9 --adv_clip 20 --combos all --credit pair --w_seq 0.25 --credit_fams key+range --stops 10/20/30 --guard_credit --narrow_charge 0.5 --narrow_from 0.5 --miss_cost 1.0 --steps 400 --rollouts_every 5"
OUT_RL=$ROOT/runs/rl_v3_sftv0
OUT_BENCH=$ROOT/runs/bench_v3
LOGS=$ROOT/logs
REPORT="python3 $ROOT/train/rl_report.py"
read -r -a SBX <<< "${SB_OPTS:-}"                 # extra sbatch options (see the top)
mkdir -p "$LOGS"
if ! type module >/dev/null 2>&1; then           # Lmod's module command, when the shell does not have it yet
  set +u; source /etc/profile >/dev/null 2>&1; set -u
fi

die() { echo "rl_v3_sftv0: $*" >&2; exit 1; }
need_layout() {
  [ -f "$CODE/rl/rl_job.sh" ] && [ -f "$CODE/v3/bench_v3_job.sh" ] && [ -f "$V3_ITEMS" ] && [ -f "$MRO/gen_vllm.py" ] \
    && [ -f "$REF/args.json" ] || die "no v3 code in $CODE: run bash train/jobs/rl_v3_sftv0.sh layout first"
}
need_env() {
  [ -x "$HOME/envs/midillm-vllm/bin/python" ] || die "no ~/envs/midillm-vllm (the teammate's setup_env.sh)"
  ls -d "$HOME"/envs/fi_overlay/flashinfer >/dev/null 2>&1 || die "no FlashInfer in ~/envs/fi_overlay: bash train/jobs/rl_v3_sftv0.sh flashinfer"
}
need_merged() { [ -f "$MERGED/MERGED_OK" ] || die "no $MERGED/MERGED_OK: the merged sft_v0 is gone (scratch purge?)"; }
need_link() { [ -f "$LINK/MERGED_OK" ] || die "no $LINK/MERGED_OK: run bash train/jobs/rl_v3_sftv0.sh layout first"; }
not_queued() {                                     # one job of each kind at a time
  local ids
  ids=$(squeue -u "$USER" -h -n "$1" -o %i 2>/dev/null | tr '\n' ' ')
  [ -z "${ids// /}" ] || die "a job named $1 is already queued or running (job $ids); see squeue -u $USER"
}
queue() {
  echo "== your jobs ($(date '+%F %T'))"
  squeue -u "$USER" -o '%.10i %.14j %.9P %.8T %.10M %.10l %.4C %R' 2>/dev/null || echo "(squeue failed)"
}
latest() { ls -t "$LOGS"/$1 2>/dev/null | head -1; }      # the newest Slurm log matching a pattern
show() { local f; f=$(latest "$1"); [ -n "$f" ] && { echo "== $f"; grep -v '^STEP ' "$f"; } || echo "== no logs/$1"; }
sb() {                                             # sbatch, with $SB_OPTS
  [ -n "${SB_OPTS:-}" ] && echo "(sbatch options from SB_OPTS: $SB_OPTS)" >&2
  sbatch ${SBX[@]+"${SBX[@]}"} "$@"
}
# vLLM log lines worth seeing: whether its sampler uses FlashInfer, and the GPU memory it found (another process on
# the GPU shows up here). Colour codes, the "(EngineCore_DP0 pid=…)" prefixes and time stamps are dropped, so equal
# lines from several logs count together; gen_vllm.py's own READY/STATS lines are left out.
vllm_lines() {
  local esc=$'\033'
  grep -h -i -E "flashinfer|falling back|free memory on device|available kv cache memory|gpu kv cache size" "$@" \
    2>/dev/null \
    | sed -E "s/${esc}\[[0-9;]*m//g; s/^(\([^)]*\) +)+//; s/^(INFO|WARNING|ERROR|DEBUG) [0-9]{2}-[0-9]{2} [0-9:]{8} \[[^]]*\] /\1 /" \
    | grep -v -E '^(READY|STATS) ' | cut -c1-200 | sort | uniq -c | head -12
}
errors() {                                         # error lines in logs (counted), or "none"
  local n
  n=$(cat "$@" 2>/dev/null | grep -c -i -E "traceback|error|out of memory")
  echo "$n line(s) with traceback/error/out of memory in $*"
  [ "$n" -gt 0 ] && cat "$@" 2>/dev/null | grep -i -E "traceback|error|out of memory" | cut -c1-200 | sort | uniq -c | head -8
  return 0
}
atime() {                                          # last access (scratch purges what goes 30 days unread), size
  local f t
  for f in "$@"; do
    if [ -e "$f" ]; then
      t=$(stat -L -c '%x' "$f" 2>/dev/null | cut -c1-16)
      echo "   ${t:-?} read last, $(du -shL "$f" | cut -f1): $f"
    else
      echo "   MISSING: $f"
    fi
  done
}
step5() { printf %05d "$1"; }
their_recipe() {   # their EXTRA (provenance.txt line 1, job 10022478) without --model
  head -1 "$REF/provenance.txt" | tr -d '\r' | sed -n "s/.* extra '\(.*\)'$/\1/p" \
    | sed -E 's/--model [^ ]+//' | tr -s ' ' | sed -E 's/^ //; s/ $//'
}
recipe_check() {
  local t
  t=$(their_recipe)
  [ -n "$t" ] || die "could not read the EXTRA on line 1 of $REF/provenance.txt"
  [ "$t" = "$RECIPE" ] || die "RECIPE is not rl_v3_keyrange's EXTRA without --model:
  ours:   $RECIPE
  theirs: $t"
  echo "recipe = rl_v3_keyrange's EXTRA without --model (provenance.txt line 1)"
}
code_check() {     # the code their run hashed (provenance.txt) against our mirror; their files have Windows line ends
  local h f lf crlf same=0 crlf_same=0 bad=0
  while read -r h f; do
    [ -n "$f" ] || continue
    if [ ! -f "$MRO/rl_code/$f" ]; then echo "   MISSING $f"; bad=$((bad + 1)); continue; fi
    lf=$(sha256sum < "$MRO/rl_code/$f" | cut -c1-64)
    if [ "$lf" = "$h" ]; then same=$((same + 1)); continue; fi
    crlf=$(perl -pe 's/\r?\n/\r\n/' "$MRO/rl_code/$f" | sha256sum | cut -c1-64)
    if [ "$crlf" = "$h" ]; then crlf_same=$((crlf_same + 1)); else echo "   DIFFERENT $f"; bad=$((bad + 1)); fi
  done < <(tail -n +2 "$REF/provenance.txt" | tr -d '\r')
  echo "== code: $((same + crlf_same)) files the same as the ones rl_v3_keyrange ran ($crlf_same of them only by" \
    "Windows line ends), $bad different or missing"
}
file_check() {     # FILE NAME_IN_THEIR_PROVENANCE: our file against the hash in their v3 benchmark's provenance.txt
  local theirs lf crlf
  theirs=$(grep -h -F "$2" "$MRO"/outputs/v3_main_*/provenance.txt 2>/dev/null | tr -d '\r' | head -1 | cut -c1-64)
  lf=$(sha256sum < "$1" | cut -c1-64)
  crlf=$(perl -pe 's/\r?\n/\r\n/' "$1" | sha256sum | cut -c1-64)
  if [ -z "$theirs" ]; then echo "   $1: ${lf:0:12} (no hash of theirs to compare)"
  elif [ "$lf" = "$theirs" ] || [ "$crlf" = "$theirs" ]; then echo "   $1: the same as in their v3 runs (${theirs:0:12})"
  else echo "   $1: DIFFERENT from their v3 runs (ours ${lf:0:12}, theirs ${theirs:0:12})"; fi
}
prompts_check() {  # gen_vllm.py's prompts for all v3 items: the merged folder's tokenizer vs the original one
  ( set +u; module load python/3.11.11-5e66 >/dev/null 2>&1; set -u
    cd "$MRO" && HF_HOME=$HOME/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      "$HOME/envs/midillm-vllm/bin/python" - "$MERGED" "$V3_ITEMS" <<'EOF'
import json
import sys
from transformers import AutoTokenizer
import gen_vllm as g
items = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
a = AutoTokenizer.from_pretrained(g.MODEL, pad_token="<|eot_id|>")
b = AutoTokenizer.from_pretrained(sys.argv[1], pad_token="<|eot_id|>")
pa, pb = g.build_prompts(a, items), g.build_prompts(b, items)
same = sum(x == y for x, y in zip(pa, pb))
print(f"{same} of {len(items)} v3 prompts identical (original vs merged tokenizer; vocab {len(a)} vs {len(b)})"
      + ("" if same == len(items) else "  <-- DIFFERENT"))
EOF
  ) 2>&1 | grep -v -i warn | tail -3
}

layout() {
  [ -f "$SRC/v3/bench_v3_job.sh" ] && [ -f "$SRC/rl/replay_range_v3.py" ] \
    || die "no bench/v3 in $SRC: on the Mac run bash train/sync.sh push-rl <brown-user> first"
  need_env
  echo "== pushed: $(cat "$OUT_RL/bench_commit.txt" 2>/dev/null || echo '(no runs/rl_v3_sftv0/bench_commit.txt)')"
  mkdir -p "$CODE" || die "cannot make $CODE"
  rsync -a --exclude __pycache__ "$SRC/v0" "$SRC/v1" "$SRC/v3" "$SRC/rl" "$SRC/oscar" "$CODE/" || die "copy failed"
  rsync -a --exclude __pycache__ "$SRC/oscar/" "$MRO/" || die "copy failed"
  echo "   copied into $CODE/{v0,v1,v3,rl,oscar} and $MRO"
  code_check
  echo "== benchmark v3: $(grep -c . "$V3_ITEMS") items in $V3_ITEMS"
  file_check "$V3_ITEMS" bench/v3/main.jsonl
  file_check "$MRO/gen_vllm.py" gen_vllm.py
  recipe_check
  echo "== merged sft_v0: $MERGED"
  need_merged
  echo "   $(ls "$MERGED" | tr '\n' ' ')"
  echo "   MERGED_OK: $(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(", ".join(f"{k}={v}" for k, v in d.items())[:400])' "$MERGED/MERGED_OK" 2>&1 | tail -1)"
  atime "$MERGED"/model*.safetensors "$CKPT_ROOT/sft_v0_r10/checkpoint-1383/adapter_model.safetensors"
  mkdir -p "$(dirname "$LINK")" "$SCR/rl" "$SCR/main" || die "cannot make $SCR"
  if [ -L "$LINK" ]; then
    [ "$(readlink -f "$LINK")" = "$(readlink -f "$MERGED")" ] || die "$LINK points to $(readlink "$LINK"), not $MERGED"
    echo "== link already there: $LINK -> $(readlink "$LINK")"
  elif [ -e "$LINK" ]; then
    die "$LINK exists and is not a link (bench_v3_job.sh would take it as the start model); move it away first"
  else
    ln -s "$MERGED" "$LINK" || die "cannot make the link $LINK"
    echo "== link made: $LINK -> $MERGED"
  fi
  need_link
  echo "   bench_v3_job.sh RUN=$START_RUN STEP=$START_STEP finds MERGED_OK there and skips the merge"
  local hub=$HOME/scratch/hf/hub/models--slseanwu--MIDI-LLM_Llama-3.2-1B
  echo "== MIDI-LLM in ~/scratch/hf: snapshots $(ls "$hub/snapshots" 2>/dev/null | tr '\n' ' ')| refs/main $(cat "$hub/refs/main" 2>/dev/null)"
  echo "== env: $(ls -d "$HOME"/envs/fi_overlay/flashinfer_python-*.dist-info 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"
  for d in "$SCR/main/$START_TAG" "$SCR/rl/$RUN" "$SCR/main/v3_main_${RUN}_step200"; do
    [ -e "$d" ] && echo "== NOTE: $d exists already: $(ls "$d" | head -8 | tr '\n' ' ')"
  done
  echo "== prompts"; prompts_check
  echo "== quota"
  (checkquota 2>/dev/null || echo "(no checkquota command)") | head -12
}

bench_start() {
  need_layout; need_env; need_merged; need_link; not_queued v3_start
  sb -p gpu -t "${T:-2:00:00}" -J v3_start -o "$LOGS/%x-%j.out" \
    --export="ALL,RUN=$START_RUN,STEP=$START_STEP,BASE=0,SEED=0" "$CODE/v3/bench_v3_job.sh"
}

bench_original() {
  need_layout; need_env; not_queued v3_orig
  mkdir -p "$SCR/main" || die "cannot make $SCR/main"
  sb -p gpu -t "${T:-2:00:00}" -J v3_orig -o "$LOGS/%x-%j.out" \
    --export="ALL,ITEMS=$V3_ITEMS,OUT=$SCR/main/$ORIG_TAG,SEED=0" "$ROOT/train/jobs/bench_v3_original.sbatch"
}

rl_run() {
  local d=$SCR/rl/$RUN t budget sync
  need_layout; need_env; need_merged; not_queued rl_v3_sftv0
  recipe_check
  if [ -f "$d/ckpt.pt" ]; then             # a resume: rl_job.sh continues from ckpt.pt (every 10 steps)
    [ -n "${T:-}" ] && [ -n "${BUDGET:-}" ] || die "$d/ckpt.pt exists (last logged step $(tail -1 "$d/log.jsonl" \
      2>/dev/null | grep -o '"step": [0-9]*' | grep -o '[0-9]*')), so this resumes it: give the job's walltime and a \
budget ~8 min under it, e.g. T=1:30:00 BUDGET=80 bash train/jobs/rl_v3_sftv0.sh rl"
    t=$T budget=$BUDGET sync=${SYNC:-0}
    echo "resuming $RUN from ckpt.pt: -t $t, budget $budget min, SYNC=$sync"
  else
    t=${T:-4:10:00} budget=${BUDGET:-228} sync=${SYNC:-1}
  fi
  sb -p gpu -t "$t" -J rl_v3_sftv0 -o "$LOGS/%x-%j.out" \
    --export="ALL,RUN=$RUN,BUDGET=$budget,SYNC=$sync,EXTRA=--model $MERGED $RECIPE" "$CODE/rl/rl_job.sh"
}

bench_rl() {
  local step=${1:-200}
  need_layout; need_env; not_queued "v3_rl$step"
  [ -f "$SCR/rl/$RUN/adapters/step_$(step5 "$step")/adapter_model.safetensors" ] \
    || die "no step-$step adapter in $SCR/rl/$RUN/adapters"
  [ -f "$SCR/rl/$RUN/rollouts/step_$(step5 $((step + 1))).jsonl" ] \
    || die "no rollouts of step $((step + 1)) in $SCR/rl/$RUN/rollouts (the merge check reads them)"
  sb -p gpu -t "${T:-2:00:00}" -J "v3_rl$step" -o "$LOGS/%x-%j.out" \
    --export="ALL,RUN=$RUN,STEP=$step,SHARD=0/1,SEED=0,PREFIX=v3_main,INPUT=$V3_ITEMS" "$CODE/rl/bench_adapter_job.sh"
}

tables() {
  local d=$SCR/rl/$RUN
  need_layout; need_env; not_queued rl_v3_tables
  [ -f "$d/log.jsonl" ] && [ -f "$d/args.json" ] && ls "$d"/rollouts/step_*.jsonl >/dev/null 2>&1 \
    || die "no log.jsonl, args.json and rollouts in $d"
  squeue -u "$USER" -h -n rl_v3_sftv0 -o %i 2>/dev/null | grep -q . && echo "NOTE: the RL job is still running"
  mkdir -p "$OUT_RL"
  sb -J rl_v3_tables -o "$LOGS/%x-%j.out" --export="ALL,RUN_DIR=$d,CODE=$CODE,DEST=$OUT_RL" \
    "$ROOT/train/jobs/rl_v3_tables.sbatch"
}

bench_copy() {     # check a benchmark output against the v3 items, then copy it to runs/bench_v3/<tag>/
  local d=$1 tag dst
  tag=$(basename "$d")
  dst=$OUT_BENCH/$tag
  [ -f "$d/out_0of1.jsonl" ] || { echo "skip $tag: no out_0of1.jsonl yet"; return 0; }
  python3 "$MRO/check_outputs.py" --input "$V3_ITEMS" --outdir "$d" --n 1 > "$d/check_outputs.txt" 2>&1
  if [ "$(tail -1 "$d/check_outputs.txt")" != OK ]; then
    tail -5 "$d/check_outputs.txt"
    echo "NOT copied: check_outputs.py did not pass on $d"
    return 1
  fi
  mkdir -p "$dst"
  rsync -a "$d/out_0of1.jsonl" "$d/stats.jsonl" "$d/provenance.txt" "$d/check_outputs.txt" "$dst/" || return 1
  [ -f "$d/merge.txt" ] && rsync -a "$d/merge.txt" "$dst/"
  echo "copied $tag -> runs/bench_v3/$tag/ ($(ls "$dst" | paste -sd ' ' -), $(du -sh "$dst" | cut -f1))"
}

collect() {
  local d=$SCR/rl/$RUN x
  mkdir -p "$OUT_RL" "$OUT_BENCH"
  if [ -d "$d" ]; then
    rsync -a --exclude adapters --exclude adapter_live --exclude 'ckpt.*' --exclude sync_check "$d/" "$OUT_RL/"
    echo "copied $d -> runs/rl_v3_sftv0/ ($(du -sh "$OUT_RL" | cut -f1), no adapters or ckpt): $(ls "$OUT_RL" | tr '\n' ' ')"
  fi
  bench_copy "$SCR/main/$START_TAG"
  bench_copy "$SCR/main/$ORIG_TAG"
  for x in "$SCR/main/v3_main_${RUN}"_step*; do
    [ -d "$x" ] && bench_copy "$x"
  done
  echo "next, on the Mac: bash train/sync.sh pull <brown-user>"
}

bench_report() {   # DIR LOG_PATTERN: one benchmark job and its output
  local d=$1
  queue
  show "$2"
  [ -f "$d/merge.txt" ] && { echo "== merge check ($d/merge.txt)"; grep -v -i -E "warn|deprecated" "$d/merge.txt" | tail -4; }
  echo "== provenance"; cat "$d/provenance.txt" 2>/dev/null | cut -c1-250
  echo "== stats"; cut -c1-700 "$d/stats.jsonl" 2>/dev/null
  echo "== vLLM: FlashInfer sampler, GPU memory"; vllm_lines "$d/log_0of1.txt"
  echo "== errors: $(errors "$d/log_0of1.txt")"
  echo "== samples"; $REPORT out "$d/out_0of1.jsonl"
  echo "== check_outputs.py"; python3 "$MRO/check_outputs.py" --input "$V3_ITEMS" --outdir "$d" --n 1
}

report() {
  local d
  case "${1:-}" in
    bench-start)
      bench_report "$SCR/main/$START_TAG" 'v3_start-*.out' ;;
    bench-original)
      bench_report "$SCR/main/$ORIG_TAG" 'v3_orig-*.out' ;;
    rl)
      d=$SCR/rl/$RUN
      queue
      show 'rl_v3_sftv0-*.out'
      echo "== adapter hand-off check (SYNC=1)"; grep -h -E "^SYNC" "$d"/sync_*.txt 2>/dev/null | cut -c1-400
      echo "== vLLM: FlashInfer sampler, GPU memory"; vllm_lines "$d"/log_*.txt
      echo "== errors: $(errors "$d"/log_*.txt "$d"/sync_*.txt)"
      echo "== settings"; $REPORT args "$d" "$REF/args.json"
      echo "== log"; $REPORT log "$d" --ref "$REF/log.jsonl" --block 23
      echo "== the table of bench/rl/README.md (\"First v3 run\"), ours and theirs"; $REPORT v3 "$d" "$REF"
      echo "== adapters: $(ls "$d/adapters" 2>/dev/null | tr '\n' ' ')"
      echo "== rollouts: $(ls "$d/rollouts" 2>/dev/null | sed 's/step_0*//; s/\.jsonl//' | tr '\n' ' ')"
      echo "== ckpt.pt: $(ls -la "$d/ckpt.pt" 2>/dev/null || echo none)" ;;
    bench-rl)
      bench_report "$SCR/main/v3_main_${RUN}_step${2:-200}" "v3_rl${2:-200}-*.out" ;;
    tables)
      queue
      show 'rl_v3_tables-*.out'
      echo "== $(ls "$OUT_RL"/blocks.txt "$OUT_RL"/rollout_check_*.txt "$OUT_RL"/replay_range.txt 2>/dev/null | wc -l) of 5 tables in runs/rl_v3_sftv0" ;;
    *) die "usage: bash train/jobs/rl_v3_sftv0.sh report bench-start|bench-original|rl|bench-rl STEP|tables" ;;
  esac
}

# FlashInfer 0.3.1 for vLLM's sampler, as an overlay on the teammate's env (moved here from the earlier RL script)
fi_overlay() {
  [ -x "$HOME/envs/midillm-vllm/bin/python" ] || die "no ~/envs/midillm-vllm (the teammate's setup_env.sh)"
  module load python/3.11.11-5e66 cuda/12.9.0-cinr || die "module load failed"
  export PATH=$HOME/envs/midillm-vllm/bin:$PATH
  "$HOME/envs/midillm-vllm/bin/pip" install --upgrade --no-deps --target "$HOME/envs/fi_overlay" \
    flashinfer-python==0.3.1 2>&1 | tail -4
  [ "${PIPESTATUS[0]}" -eq 0 ] || die "pip install failed (see above)"
  PYTHONPATH=$HOME/envs/fi_overlay "$HOME/envs/midillm-vllm/bin/python" - <<'EOF'
import importlib
import shutil
# flashinfer-python 0.3.1's own requirements; --no-deps above left them to the vLLM env
for mod, pkg in [("numpy", "numpy"), ("torch", "torch"), ("ninja", "ninja"), ("requests", "requests"),
                 ("pynvml", "pynvml / nvidia-ml-py"), ("einops", "einops"), ("click", "click"), ("tqdm", "tqdm"),
                 ("tabulate", "tabulate"), ("packaging", "packaging"), ("cudnn", "nvidia-cudnn-frontend")]:
    try:
        m = importlib.import_module(mod)
        print(f"have    {pkg} {getattr(m, '__version__', '')}")
    except Exception as e:
        print(f"MISSING {pkg} ({type(e).__name__}: {e})")
print("nvcc:", shutil.which("nvcc"), "| ninja:", shutil.which("ninja"))
try:
    import flashinfer
    import flashinfer.sampling  # noqa: F401
    print("flashinfer", flashinfer.__version__, "from", flashinfer.__file__)
except Exception as e:
    print("FLASHINFER IMPORT FAILED:", type(e).__name__, e)
try:
    from vllm.utils.flashinfer import has_flashinfer
    print("vLLM sees FlashInfer:", has_flashinfer())
except Exception as e:
    print("(vLLM's own check not run:", type(e).__name__, str(e)[:120], ")")
EOF
}

case "${1:-}" in
  flashinfer) fi_overlay ;;
  layout) layout ;;
  bench-start) bench_start ;;
  bench-original) bench_original ;;
  rl) rl_run ;;
  bench-rl) shift; bench_rl "$@" ;;
  tables) tables ;;
  report) shift; report "$@" ;;
  collect) collect ;;
  *) awk 'NR > 1 && /^set -uo/ {exit} NR > 1' "$SELF"; exit 1 ;;
esac
