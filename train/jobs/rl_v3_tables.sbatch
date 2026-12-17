#!/bin/bash
#SBATCH -J rl_v3_tables
#SBATCH -p batch
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 1:30:00
#SBATCH -o logs/%x-%j.out
# The teammate's training tables of rl_v3_keyrange (bench/rl/runs/rl_v3_keyrange: blocks.txt,
# rollout_check_10/20/30.txt, replay_range.txt), made the same way for our run, on CPUs. Submitted by
# bash train/jobs/rl_v3_sftv0.sh tables, which sets RUN_DIR (the run on scratch), CODE (the code mirror,
# ~/midi_rl_oscar/rl_code/bench) and DEST (runs/rl_v3_sftv0). replay_range_v3.py imports grpo.py, so torch: the
# teammate's env (~/envs/midillm-vllm); no GPU.
# Their scripts read one folder with args.json, log.jsonl and the saved steps (step_*.jsonl), so the job builds one in
# a temporary folder: links to the run's files, and a log.jsonl with one row per step (a resumed job logs the steps
# after its last checkpoint again; the later row is kept, as the rollout files of those steps are the later job's).
set -uo pipefail
: "${RUN_DIR:?}" "${CODE:?}" "${DEST:?}"
type module >/dev/null 2>&1 || { set +u; source /etc/profile >/dev/null 2>&1; set -u; }
module load python/3.11.11-5e66 >/dev/null 2>&1
PY=${PY:-$HOME/envs/midillm-vllm/bin/python}
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2} PYTHONUNBUFFERED=1
NAME=$(basename "$RUN_DIR")
TMP=$(mktemp -d) || exit 1
trap 'rm -rf "$TMP"' EXIT
V=$TMP/$NAME
mkdir -p "$V" "$DEST" || exit 1
ln -s "$RUN_DIR/args.json" "$V/args.json"
for f in "$RUN_DIR"/rollouts/step_*.jsonl; do ln -s "$f" "$V/"; done
"$PY" - "$RUN_DIR/log.jsonl" "$V/log.jsonl" <<'EOF' || exit 1
import json
import sys
rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8") if line.strip()]
last = {r["step"]: r for r in rows}
with open(sys.argv[2], "w", encoding="utf-8") as fh:
    fh.writelines(json.dumps(last[s]) + "\n" for s in sorted(last))
print(f"log.jsonl: {len(rows)} rows, steps {min(last)}-{max(last)} ({len(rows) - len(last)} logged twice, the later row kept)")
EOF
echo "saved steps: $(ls "$V" | grep -c '^step_') ($(ls "$V" | grep '^step_' | head -1) to $(ls "$V" | grep '^step_' | tail -1))"
cd "$TMP" || exit 1
RC=0
table() {          # OUT_FILE SCRIPT ARGS...: one table into DEST
  local out=$1 t0=$SECONDS rc
  shift
  "$PY" "$@" --out "$DEST/$out" > /dev/null
  rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "$out: $(wc -l < "$DEST/$out") lines, $((SECONDS - t0)) s"
  else
    echo "$out: FAILED (exit code $rc)"
    RC=1
  fi
}
table blocks.txt "$CODE/rl/blocks.py" "$NAME/log.jsonl"
for s in 10 20 30; do
  table "rollout_check_$s.txt" "$CODE/rl/rollout_check_v3.py" "$NAME" --stop "$s" --block 6
done
table replay_range.txt "$CODE/rl/replay_range_v3.py" "$NAME" --block 6
for f in rollout_check_20.txt replay_range.txt; do
  echo "== $f"
  cat "$DEST/$f" 2>/dev/null
done
echo "$(date '+%F %T') done, exit code $RC"
exit $RC
