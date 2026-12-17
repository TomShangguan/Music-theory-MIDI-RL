#!/bin/bash
#SBATCH -J build_all
#SBATCH -p batch
#SBATCH -c 32
#SBATCH --mem=64G
#SBATCH -t 4:00:00
#SBATCH -o logs/%x_%j.log
# Full-data SFT build (2026-12-06): the v0 data pipeline on every eligible file instead of v0's 5,000 (CPU only, conda env
# midi-data = requirements-data.txt at the Mac's versions). From ~/CSCI2470 on OSCAR:
#   sbatch train/jobs/build_all.sbatch v0chk   # v0's own 5,000 files through the same steps (tag v0chk): the token and
#                                              # replay files must equal v0's byte for byte; also times every step
#   sbatch train/jobs/build_all.sbatch all     # every file of v0_files.parquet minus the 100 test files and the replay
#                                              # val files -> data/sft/{l1_all_rest,mt_all_rest,replay_all_r10}.jsonl
# Val stays v0's (05/12_render --val-only-from: a file outside v0's 5,000 is always train); the replay rows are drawn as
# v0's replay_r10 (same pool, seed, order), 10% of all rows. Then scripts/39_full_data_report.py checks and counts.
# Needs data/raw/midicaps/{midicaps.tar.gz or lmd_full/, train.json} and the Llama 3.2 tokenizer.json at $TOK.
# Every step runs under GNU time: wall time and the peak memory of its largest process.
set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module purge
module load miniforge3
eval "$(conda shell.bash hook)"
conda activate midi-data
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
TAG=${1:?usage: sbatch train/jobs/build_all.sbatch v0chk|all}
TOK=${TOK:-data/raw/llama32_tokenizer.json}
W=${SLURM_CPUS_PER_TASK:-8}
run() { echo "== $(date '+%F %T') $*"; /usr/bin/time -f "[time] %e s wall, max RSS %M KB, exit %x" "$@"; }
echo "host $(hostname); job ${SLURM_JOB_ID:-?}; $W workers; tag $TAG; python $(python -V 2>&1); symusic $(python -c 'import symusic; print(symusic.__version__)')"

RAW=data/raw/midicaps
if [ ! -d $RAW/lmd_full ]; then
  echo "== unpacking $RAW/midicaps.tar.gz"
  run tar xzf $RAW/midicaps.tar.gz -C $RAW
fi
echo "MIDI files under $RAW/lmd_full: $(find -L $RAW/lmd_full -name '*.mid' | wc -l) (Mac: 168,385)"

case $TAG in
  v0chk) SAMPLE=(--n-files 5000 --seed 0 --tag v0chk) ;;
  all)   SAMPLE=(--n-files 1000000 --seed 0 --tag all
                 --exclude-files data/index/windows_l1_files_test.parquet data/index/replay_val_lakh_ids.txt) ;;
  *) echo "unknown tag $TAG (v0chk or all)"; exit 1 ;;
esac
# the window cutters write their summary last, so a summary means the step finished; a resubmission skips it
# (REDO=1 sbatch ... cuts the windows again)
if [ -f data/index/windows_l1_${TAG}_summary.md ] && [ "${REDO:-0}" != 1 ]; then
  echo "== skip 04: data/index/windows_l1_${TAG}_summary.md exists ($(grep -m1 -o '[0-9,]* windows' data/index/windows_l1_${TAG}_summary.md))"
else
  run python scripts/04_make_windows.py "${SAMPLE[@]}" --workers $W --tokenizer $TOK
fi
if [ -f data/index/windows_mt_${TAG}_summary.md ] && [ "${REDO:-0}" != 1 ]; then
  echo "== skip 12 (windows): data/index/windows_mt_${TAG}_summary.md exists"
else
  run python scripts/12_make_windows_mt.py "${SAMPLE[@]}" --workers $W --tokenizer $TOK
fi
# the renderers write only when every check passed (05 writes its summary after the jsonl; 12_render: the jsonl has
# one line per window); finished ones are skipped as above
if [ -f data/out/l1_${TAG}_summary.md ] && [ "${REDO:-0}" != 1 ]; then
  echo "== skip 05: data/out/l1_${TAG}_summary.md exists"
else
  run python scripts/05_render_l1.py --index data/index/windows_l1_$TAG.parquet --name l1_$TAG \
    --val-only-from data/index/windows_l1_files.parquet --no-review --tokenizer $TOK
fi
n_mt=$(python -c "import pandas as pd; print(len(pd.read_parquet('data/index/windows_mt_$TAG.parquet', columns=['window_id'])))")
if [ -f data/out/mt_${TAG}.jsonl ] && [ "$(wc -l < data/out/mt_${TAG}.jsonl)" -eq "$n_mt" ] && [ "${REDO:-0}" != 1 ]; then
  echo "== skip 12 (render): data/out/mt_${TAG}.jsonl has all $n_mt windows"
else
  run python scripts/12_render_mt.py --index data/index/windows_mt_$TAG.parquet --name mt_$TAG --no-mido --no-review \
    --l1-jsonl data/out/l1_$TAG.jsonl --val-only-from data/index/windows_l1_files.parquet --workers $W --tokenizer $TOK
fi
run python scripts/20_build_sft.py --datasets l1_$TAG,mt_$TAG --pad-rest --workers $W --tokenizer $TOK

# replay: 10% of all rows = (L1 + MT train rows) / 9, rounded (v0: 26,544 / 9 -> 2,949)
n1=$(grep -c '"split":"train"' data/sft/l1_${TAG}_rest.jsonl)
n2=$(grep -c '"split":"train"' data/sft/mt_${TAG}_rest.jsonl)
N=$(( (n1 + n2 + 4) / 9 ))
SHARE=()
[ $TAG = v0chk ] || SHARE=(--train-may-share l1_${TAG}_rest.jsonl mt_${TAG}_rest.jsonl)
echo "L1 train $n1 + MT train $n2 -> replay train rows $N"
run python scripts/25_build_replay.py --tag $TAG --n-train $N --n-small 2949 --same-as data/sft/replay_r10.jsonl \
  "${SHARE[@]}" --train-data --workers $W --tokenizer $TOK
run python scripts/39_full_data_report.py --tag $TAG
# the training run's data, schedule and memory without a GPU (sft_lora.py --dry-run: no torch, nothing written);
# its peak memory sizes the GPU job's --mem
run python train/sft_lora.py --data data/sft/l1_${TAG}_rest.jsonl,data/sft/mt_${TAG}_rest.jsonl,data/sft/replay_${TAG}_r10.jsonl \
  --run runs/sft_${TAG}_r10 --epochs $([ $TAG = v0chk ] && echo 3 || echo 1) --dry-run
echo "== $(date '+%F %T') done"
