# Environment for the MIDI-LLM fine-tuning jobs. Sourced by train/jobs/*.sbatch; by hand, from the repository root:
#   source train/jobs/env.sh
# Edit the lines marked EDIT for your cluster (module name, conda env name, model cache, checkpoint folder).

type module >/dev/null 2>&1 || source /etc/profile >/dev/null 2>&1
module purge
module load miniforge3                      # EDIT: module name
eval "$(conda shell.bash hook)"
conda activate midi-train                   # EDIT: env name

export HF_HOME="/oscar/scratch/$USER/hf"    # EDIT: model cache (MIDI-LLM is 3.45 GB)
export CKPT_ROOT="/oscar/scratch/$USER/csci2470/ckpt"   # EDIT: checkpoints go to $CKPT_ROOT/<run>/checkpoint-<step>
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p "$HF_HOME" "$CKPT_ROOT" logs
