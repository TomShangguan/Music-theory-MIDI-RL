#!/bin/bash
# Benchmark v3 scores of our outputs with the teammate's scorer (bench/v0, v1, v3), unchanged, on
# the Mac. Each folder holds one out_0of1.jsonl for all 15,000 prompts of bench/v3/main.jsonl, as
# train/jobs/rl_v3_sftv0.sh bench-* writes them (runs/bench_v3/v3_main_<model>). Per folder, what bench/v3/score.py
# runs:
#   bench/v0/by_time.py            all constraints met by stop time next to chance ("other"), by type, combination
#   bench/v3/range_report.py       the per-instrument range: play / met / other, by number of restricted
#                                  instruments and by instrument and kind
#   bench/v3/instrument_report.py  instrument following: do the instruments the caption names play
# and bench/v3/range_respond.py (the 8,000 range prompts: does a restricted part move with the requested bounds,
# or only play narrowly?).
# The scorer writes its reports into its own code tree, so it runs from a copy of the code in a temporary folder
# (bench/ stays untouched); items and captions are read from bench/. score.py itself is not called: it gives
# instrument_report.py no --workers (8 processes). Reports go to $OUT (default runs/bench_v3/scores), named like the
# teammate's bench/v3/results: <tag>.txt and .json (by_time), <tag>_range.txt, <tag>_instruments.txt,
# <tag>_range_respond.txt, where folder v3_main_<model> gets tag v3_<model>.
#   bash train/bench_v3_score.sh runs/bench_v3/v3_main_original [MORE_FOLDERS ...]
# WORKERS (default 4) pool processes, under nice -n 10, one model at a time. PY (default python3) needs numpy.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -ge 1 ] || { echo "usage: bash train/bench_v3_score.sh runs/bench_v3/v3_main_<model> [...]"; exit 1; }
PY=${PY:-python3}
WORKERS=${WORKERS:-4}
OUT=${OUT:-runs/bench_v3/scores}
B=bench
ITEMS=$B/v3/main.jsonl
RANGE_ITEMS=$B/v3/main_range.jsonl
CAPS=$B/oscar/captions/midicaps_test_stripped_qwen38_27b.jsonl
for f in "$ITEMS" "$RANGE_ITEMS" "$CAPS" $B/v0/by_time.py $B/v3/range_report.py $B/v3/instrument_report.py \
         $B/v3/range_respond.py $B/v3/instrument_table.json; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
"$PY" -c "import numpy" || { echo "$PY has no numpy: set PY to a Python that has it"; exit 1; }
n=$(grep -c . "$ITEMS")
for d in "$@"; do
  [ -f "$d/out_0of1.jsonl" ] || { echo "missing $d/out_0of1.jsonl"; exit 1; }
  got=$(grep -c . "$d/out_0of1.jsonl")
  [ "$got" -eq "$n" ] || echo "warning: $d/out_0of1.jsonl has $got samples, not $n"
done
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$TMP/bench" "$OUT"
rsync -a --exclude results --exclude __pycache__ --exclude '*.jsonl' $B/v0 $B/v1 $B/v3 "$TMP/bench/"
C=$TMP/bench
run() { nice -n 10 "$PY" -I -B "$@" > /dev/null; }
for d in "$@"; do
  name=$(basename "$d")
  tag=v3_${name#v3_main_}
  o=$d/out_0of1.jsonl
  t0=$SECONDS
  run "$C/v0/by_time.py" --outputs "$o" --tag "$tag" --items "$ITEMS" --captions "$CAPS" --workers "$WORKERS"
  cp "$C/v0/results/${tag}_by_time.txt" "$OUT/$tag.txt"
  cp "$C/v0/results/${tag}_by_time.json" "$OUT/$tag.json"
  run "$C/v3/range_report.py" --outputs "$o" --items "$ITEMS" --tag "$tag"
  run "$C/v3/instrument_report.py" --outputs "$o" --items "$ITEMS" --captions "$CAPS" --workers "$WORKERS" --tag "$tag"
  run "$C/v3/range_respond.py" --outputs "$o" --items "$RANGE_ITEMS" --tag "$tag"
  cp "$C/v3/results/${tag}_range.txt" "$C/v3/results/${tag}_instruments.txt" "$C/v3/results/${tag}_range_respond.txt" "$OUT/"
  echo "$(date '+%F %T') $tag: $((SECONDS - t0)) s -> $OUT/$tag.txt .json _range.txt _instruments.txt _range_respond.txt"
done
