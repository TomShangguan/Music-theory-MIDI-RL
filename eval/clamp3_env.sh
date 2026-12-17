# Sourced by the eval jobs: CLaMP 3 environment and a helper that embeds folders one after another
# (clamp3_embd.py shares ~/clamp3/temp between runs, so they must not run at the same time).
module load python/3.11.11-5e66 cuda/12.9.0-cinr
export PATH=~/envs/clamp3/bin:$PATH
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1
python -c "import torch; assert torch.cuda.is_available(); print('GPU', torch.cuda.get_device_name(0))"

# embed RUN_DIR NAME...  ->  RUN_DIR/feat/<NAME>/*.npy from RUN_DIR/<NAME>/ (skips a NAME already done)
embed() {
  local run=$1; shift
  mkdir -p "$run/feat"
  for name in "$@"; do
    if [ -d "$run/feat/$name" ] && [ -n "$(ls -A "$run/feat/$name")" ]; then
      echo "== $name: already embedded ($(ls "$run/feat/$name" | wc -l) files)"; continue
    fi
    rm -rf "$run/feat/$name"
    echo "== $name: $(ls "$run/$name" | wc -l) files  $(date +%T)"
    (cd ~/clamp3 && python clamp3_embd.py "$run/$name" "$run/feat/$name" --get_global > "$run/feat/log_$name.txt" 2>&1) \
      || { echo "FAILED $name, see $run/feat/log_$name.txt"; tail -20 "$run/feat/log_$name.txt"; return 1; }
    echo "   -> $(ls "$run/feat/$name" | wc -l) embeddings  $(date +%T)"
  done
}
