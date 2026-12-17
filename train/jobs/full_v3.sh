#!/bin/bash
# Benchmark v3 and RL for the full-data SFT model, done the way train/jobs/rl_v3_sftv0.sh did both for sft_v0, so the
# two start models and their RL runs compare directly. Start model: sft_all_r10 checkpoint-10486 (1 epoch over all
# 111,079 eligible files; docs/full_data_sft.md).
#   merge        train/jobs/merge_full.sbatch: the adapter folded into MIDI-LLM, with train/merge_lora.py's loss check
#                -> <scratch>/csci2470/merged/sft_all_r10_step10486 (+ MERGED_OK)
#   bench-start  the teammate's bench/v3/bench_v3_job.sh with RUN=sft_all_r10 STEP=10486: all 15,000 prompts of
#                bench/v3/main.jsonl, one shard, seed 0, no time stop, 2,046 tokens. It finds the merged model through
#                the link ~/scratch/midi_rl_oscar/sft/merged/sft_all_r10_step10486, whose MERGED_OK makes it skip its
#                own merge. Output ~/scratch/midi_rl_oscar/main/v3_main_sft_all_r10_step10486/
#   rl           bench/rl/rl_job.sh, run rl_v3_sftall_keyrange, with the recipe of sft_v0's run: the teammate's
#                rl_v3_keyrange EXTRA without --model (--steps 400 included); only --model differs. All 400 steps in one
#                job (-t 8:00:00, budget 458 min; sft_v0's run took two jobs, 215 + 185 steps); SYNC=1 runs the
#                adapter hand-off check first
#   bench-rl S   bench/rl/bench_adapter_job.sh: the step-S adapter folded into the merged full model (checked on the
#                run's step-(S+1) rollouts), then all 15,000 prompts; S = 200 and 390, as for sft_v0's run
#   tables       train/jobs/rl_v3_tables.sbatch on this run (CPU job on batch) -> runs/rl_v3_sftall/
# Code: the mirror that bash train/jobs/rl_v3_sftv0.sh layout made in ~/midi_rl_oscar/rl_code (the bench/ code of
# sft_v0's runs). This script copies no code; layout checks the mirror against the teammate's hashes.
# Nothing of sft_v0's runs is written: other run, job and folder names (runs/rl_v3_sftall/, runs/bench_v3_full/).
# Run on OSCAR from ~/CSCI2470; Slurm logs go to logs/. AFTER=<job id> queues a job behind another one (afterok; the
# job is dropped if that one fails), so the whole chain can be submitted at once; checks for files that the awaited
# job makes are then skipped.
#   bash train/jobs/full_v3.sh layout                      login node: checks, and the link for bench_v3_job.sh
#   bash train/jobs/full_v3.sh merge                       the merge (gpu-debug, a few minutes)
#   AFTER=<merge> bash train/jobs/full_v3.sh bench-start   the start model on the 15,000 prompts (-t 2:00:00, ~70 min)
#   AFTER=<merge> bash train/jobs/full_v3.sh rl            the RL run (-t 8:00:00, budget 458 min, SYNC=1)
#       resuming from ckpt.pt needs a walltime and a budget ~8 min under it: T=1:30:00 BUDGET=80 bash ... rl
#   AFTER=<rl> bash train/jobs/full_v3.sh bench-rl 200     the step-200 adapter on the 15,000 prompts (-t 2:00:00)
#   AFTER=<rl> bash train/jobs/full_v3.sh tables           the teammate's training tables on this run
#   bash train/jobs/full_v3.sh report STAGE                merge | bench-start | rl | bench-rl STEP | tables
#   bash train/jobs/full_v3.sh collect                     the run's logs, rollouts and tables -> runs/rl_v3_sftall/;
#                                                          each benchmark output that check_outputs.py passes ->
#                                                          runs/bench_v3_full/<tag>/
# T sets a job's walltime; SB_OPTS adds sbatch options to every job, e.g. SB_OPTS=--exclude=gpu3005.
set -uo pipefail
SELF=$(readlink -f "$0")
cd "$(dirname "$SELF")/../.." || exit 1
ROOT=$(pwd)
MRO=$HOME/midi_rl_oscar
CODE=$MRO/rl_code/bench
SCR=$HOME/scratch/midi_rl_oscar
eval "$(grep -E '^export CKPT_ROOT=' "$ROOT/train/jobs/env.sh")"          # our checkpoint folder, as in env.sh
START_RUN=sft_all_r10
START_STEP=10486
ADAPTER=$CKPT_ROOT/$START_RUN/checkpoint-$START_STEP
MERGED=$(dirname "$CKPT_ROOT")/merged/${START_RUN}_step$START_STEP         # = train/jobs/merge_full.sbatch's OUT
LINK=$SCR/sft/merged/${START_RUN}_step$START_STEP   # where bench_v3_job.sh looks for RUN=sft_all_r10 STEP=10486
START_TAG=v3_main_${START_RUN}_step$START_STEP
RUN=rl_v3_sftall_keyrange
V0_RUN=$SCR/rl/rl_v3_sftv0_keyrange               # sft_v0's run with the same recipe (read only, for the reports)
REF=$CODE/rl/runs/rl_v3_keyrange                  # the teammate's run whose recipe both runs repeat
V3_ITEMS=$CODE/v3/main.jsonl
# Their EXTRA without --model, the string train/jobs/rl_v3_sftv0.sh used (rl checks it against their provenance.txt
# before it submits; rl_report.py args checks the resulting args.json against theirs).
RECIPE="--bench v3 --lr 1e-4 --chance_cap 1.0 --scale_ema 0.9 --adv_clip 20 --combos all --credit pair --w_seq 0.25 --credit_fams key+range --stops 10/20/30 --guard_credit --narrow_charge 0.5 --narrow_from 0.5 --miss_cost 1.0 --steps 400 --rollouts_every 5"
OUT_RL=$ROOT/runs/rl_v3_sftall
OUT_BENCH=$ROOT/runs/bench_v3_full
LOGS=$ROOT/logs
REPORT="python3 $ROOT/train/rl_report.py"
J_MERGE=merge_full J_START=v3_sall J_RL=rl_v3_sall J_BRL=v3_sallrl J_TAB=rl_tab_sall   # job names (not sft_v0's)
read -r -a SBX <<< "${SB_OPTS:-}"                 # extra sbatch options (see the top)
mkdir -p "$LOGS"
if ! type module >/dev/null 2>&1; then           # Lmod's module command, when the shell does not have it yet
  set +u; source /etc/profile >/dev/null 2>&1; set -u
fi

die() { echo "full_v3: $*" >&2; exit 1; }
need_layout() {
  [ -f "$CODE/rl/rl_job.sh" ] && [ -f "$CODE/v3/bench_v3_job.sh" ] && [ -f "$V3_ITEMS" ] && [ -f "$MRO/gen_vllm.py" ] \
    && [ -f "$REF/args.json" ] || die "no v3 code in $CODE (bash train/jobs/rl_v3_sftv0.sh layout made it)"
}
need_env() {
  [ -x "$HOME/envs/midillm-vllm/bin/python" ] || die "no ~/envs/midillm-vllm (the teammate's setup_env.sh)"
  ls -d "$HOME"/envs/fi_overlay/flashinfer >/dev/null 2>&1 || die "no FlashInfer in ~/envs/fi_overlay: bash train/jobs/rl_v3_sftv0.sh flashinfer"
}
need_merged() { [ -f "$MERGED/MERGED_OK" ] || die "no $MERGED/MERGED_OK: run bash train/jobs/full_v3.sh merge first"; }
need_link() { [ -f "$LINK/MERGED_OK" ] || die "no $LINK/MERGED_OK: run layout and merge first"; }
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
sb() {                                             # sbatch, with $SB_OPTS and, given AFTER, a dependency
  local dep=()
  [ -n "${AFTER:-}" ] && dep=("--dependency=afterok:$AFTER" --kill-on-invalid-dep=yes)
  [ -n "${SB_OPTS:-}" ] && echo "(sbatch options from SB_OPTS: $SB_OPTS)" >&2
  [ -n "${AFTER:-}" ] && echo "(queued behind job $AFTER: starts only if it ends well)" >&2
  sbatch ${SBX[@]+"${SBX[@]}"} ${dep[@]+"${dep[@]}"} "$@"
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
  echo "recipe = rl_v3_keyrange's EXTRA without --model (provenance.txt line 1), as for sft_v0's run"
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
  need_layout; need_env
  echo "== code mirror (from rl_v3_sftv0.sh layout, not copied again):" \
    "$(head -1 "$ROOT/runs/rl_v3_sftv0/bench_commit.txt" 2>/dev/null || echo 'commit file missing')"
  code_check
  echo "== benchmark v3: $(grep -c . "$V3_ITEMS") items in $V3_ITEMS"
  file_check "$V3_ITEMS" bench/v3/main.jsonl
  file_check "$MRO/gen_vllm.py" gen_vllm.py
  recipe_check
  [ -f "$ADAPTER/adapter_model.safetensors" ] || die "no adapter at $ADAPTER"
  echo "== adapter $ADAPTER: sha256 $(sha256sum "$ADAPTER/adapter_model.safetensors" | cut -c1-16)…," \
    "$(du -shL "$ADAPTER/adapter_model.safetensors" | cut -f1)"
  if [ -f "$MERGED/MERGED_OK" ]; then
    echo "== merged: $MERGED ($(du -shL "$MERGED" | cut -f1)), MERGED_OK there"
  else
    echo "== not merged yet: $MERGED (bash train/jobs/full_v3.sh merge)"
  fi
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
  echo "   bench_v3_job.sh RUN=$START_RUN STEP=$START_STEP finds MERGED_OK there (once merged) and skips its merge"
  for d in "$SCR/main/$START_TAG" "$SCR/rl/$RUN" "$SCR/main/v3_main_${RUN}_step200" "$SCR/main/v3_main_${RUN}_step390"; do
    [ -e "$d" ] && echo "== NOTE: $d exists already: $(ls "$d" | head -8 | tr '\n' ' ')"
  done
  if [ -f "$MERGED/MERGED_OK" ]; then echo "== prompts"; prompts_check; fi
  echo "== quota"
  (checkquota 2>/dev/null || echo "(no checkquota command)") | head -4
}

merge() {
  not_queued "$J_MERGE"
  [ -f "$ADAPTER/adapter_model.safetensors" ] || die "no adapter at $ADAPTER"
  if [ -f "$MERGED/MERGED_OK" ]; then echo "already merged: $MERGED"; return 0; fi
  sb -J "$J_MERGE" --export="ALL,ADAPTER=$ADAPTER,OUT=$MERGED" "$ROOT/train/jobs/merge_full.sbatch"
}

bench_start() {
  need_layout; need_env; not_queued "$J_START"
  [ -L "$LINK" ] || die "no link $LINK: run bash train/jobs/full_v3.sh layout first"
  [ -n "${AFTER:-}" ] || { need_merged; need_link; }
  sb -p gpu -t "${T:-2:00:00}" -J "$J_START" -o "$LOGS/%x-%j.out" \
    --export="ALL,RUN=$START_RUN,STEP=$START_STEP,BASE=0,SEED=0" "$CODE/v3/bench_v3_job.sh"
}

rl_run() {
  local d=$SCR/rl/$RUN t budget sync
  need_layout; need_env; not_queued "$J_RL"
  [ -n "${AFTER:-}" ] || need_merged
  recipe_check
  if [ -f "$d/ckpt.pt" ]; then             # a resume: rl_job.sh continues from ckpt.pt (every 10 steps)
    [ -n "${T:-}" ] && [ -n "${BUDGET:-}" ] || die "$d/ckpt.pt exists (last logged step $(tail -1 "$d/log.jsonl" \
      2>/dev/null | grep -o '"step": [0-9]*' | grep -o '[0-9]*')), so this resumes it: give the job's walltime and a \
budget ~8 min under it, e.g. T=1:30:00 BUDGET=80 bash train/jobs/full_v3.sh rl"
    t=$T budget=$BUDGET sync=${SYNC:-0}
    echo "resuming $RUN from ckpt.pt: -t $t, budget $budget min, SYNC=$sync"
  else
    t=${T:-8:00:00} budget=${BUDGET:-458} sync=${SYNC:-1}
  fi
  sb -p gpu -t "$t" -J "$J_RL" -o "$LOGS/%x-%j.out" \
    --export="ALL,RUN=$RUN,BUDGET=$budget,SYNC=$sync,EXTRA=--model $MERGED $RECIPE" "$CODE/rl/rl_job.sh"
}

bench_rl() {
  local step=${1:-200}
  need_layout; need_env; not_queued "$J_BRL$step"
  if [ -z "${AFTER:-}" ]; then
    [ -f "$SCR/rl/$RUN/adapters/step_$(step5 "$step")/adapter_model.safetensors" ] \
      || die "no step-$step adapter in $SCR/rl/$RUN/adapters"
    [ -f "$SCR/rl/$RUN/rollouts/step_$(step5 $((step + 1))).jsonl" ] \
      || die "no rollouts of step $((step + 1)) in $SCR/rl/$RUN/rollouts (the merge check reads them)"
  fi
  sb -p gpu -t "${T:-2:00:00}" -J "$J_BRL$step" -o "$LOGS/%x-%j.out" \
    --export="ALL,RUN=$RUN,STEP=$step,SHARD=0/1,SEED=0,PREFIX=v3_main,INPUT=$V3_ITEMS" "$CODE/rl/bench_adapter_job.sh"
}

tables() {
  local d=$SCR/rl/$RUN
  need_layout; need_env; not_queued "$J_TAB"
  if [ -z "${AFTER:-}" ]; then
    [ -f "$d/log.jsonl" ] && [ -f "$d/args.json" ] && ls "$d"/rollouts/step_*.jsonl >/dev/null 2>&1 \
      || die "no log.jsonl, args.json and rollouts in $d"
    squeue -u "$USER" -h -n "$J_RL" -o %i 2>/dev/null | grep -q . && echo "NOTE: the RL job is still running"
  fi
  mkdir -p "$OUT_RL"
  sb -J "$J_TAB" -o "$LOGS/%x-%j.out" --export="ALL,RUN_DIR=$d,CODE=$CODE,DEST=$OUT_RL" \
    "$ROOT/train/jobs/rl_v3_tables.sbatch"
}

bench_copy() {     # check a benchmark output against the v3 items, then copy it to runs/bench_v3_full/<tag>/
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
  echo "copied $tag -> runs/bench_v3_full/$tag/ ($(ls "$dst" | paste -sd ' ' -), $(du -sh "$dst" | cut -f1))"
}

collect() {
  local d=$SCR/rl/$RUN x
  mkdir -p "$OUT_RL" "$OUT_BENCH"
  if [ -d "$d" ]; then
    rsync -a --exclude adapters --exclude adapter_live --exclude 'ckpt.*' --exclude sync_check "$d/" "$OUT_RL/"
    echo "copied $d -> runs/rl_v3_sftall/ ($(du -sh "$OUT_RL" | cut -f1), no adapters or ckpt): $(ls "$OUT_RL" | tr '\n' ' ')"
  fi
  bench_copy "$SCR/main/$START_TAG"
  for x in "$SCR/main/v3_main_${RUN}"_step*; do
    [ -d "$x" ] && bench_copy "$x"
  done
  return 0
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
    merge)
      queue
      show "${J_MERGE}_*.log"
      echo "== MERGED_OK"; if [ -f "$MERGED/MERGED_OK" ]; then head -60 "$MERGED/MERGED_OK"; else echo "(none)"; fi ;;
    bench-start)
      bench_report "$SCR/main/$START_TAG" "$J_START-*.out" ;;
    rl)
      d=$SCR/rl/$RUN
      queue
      show "$J_RL-*.out"
      echo "== adapter hand-off check (SYNC=1)"; grep -h -E "^SYNC" "$d"/sync_*.txt 2>/dev/null | cut -c1-400
      echo "== vLLM: FlashInfer sampler, GPU memory"; vllm_lines "$d"/log_*.txt
      echo "== errors: $(errors "$d"/log_*.txt "$d"/sync_*.txt)"
      echo "== settings (against the teammate's rl_v3_keyrange)"; $REPORT args "$d" "$REF/args.json"
      echo "== settings (against sft_v0's run)"; $REPORT args "$d" "$V0_RUN/args.json"
      echo "== log, sft_v0's run on the same steps"; $REPORT log "$d" --ref "$V0_RUN/log.jsonl" --block 23
      echo "== the table of bench/rl/README.md (\"First v3 run\"): this run, sft_v0's, the teammate's"
      $REPORT v3 "$d" "$V0_RUN" "$REF"
      echo "== adapters: $(ls "$d/adapters" 2>/dev/null | tr '\n' ' ')"
      echo "== rollouts: $(ls "$d/rollouts" 2>/dev/null | sed 's/step_0*//; s/\.jsonl//' | tr '\n' ' ')"
      echo "== ckpt.pt: $(ls -la "$d/ckpt.pt" 2>/dev/null || echo none)" ;;
    bench-rl)
      bench_report "$SCR/main/v3_main_${RUN}_step${2:-200}" "$J_BRL${2:-200}-*.out" ;;
    tables)
      queue
      show "$J_TAB-*.out"
      echo "== $(ls "$OUT_RL"/blocks.txt "$OUT_RL"/rollout_check_*.txt "$OUT_RL"/replay_range.txt 2>/dev/null | wc -l) of 5 tables in runs/rl_v3_sftall" ;;
    *) die "usage: bash train/jobs/full_v3.sh report merge|bench-start|rl|bench-rl STEP|tables" ;;
  esac
}

case "${1:-}" in
  layout) layout ;;
  merge) merge ;;
  bench-start) bench_start ;;
  rl) rl_run ;;
  bench-rl) shift; bench_rl "$@" ;;
  tables) tables ;;
  report) shift; report "$@" ;;
  collect) collect ;;
  *) awk 'NR > 1 && /^set -uo/ {exit} NR > 1' "$SELF"; exit 1 ;;
esac
