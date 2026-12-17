#!/bin/bash
#SBATCH -J midillm-fidbg
#SBATCH -p gpu-debug
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0:20:00
#SBATCH -o %x-%j.out
# Full log of one FlashInfer-sampler start, to see why the engine fails to initialize.
module load python/3.11.11-5e66 cuda/12.9.0-cinr
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export PYTHONPATH=~/envs/fi_overlay VLLM_USE_FLASHINFER_SAMPLER=1 TORCH_CUDA_ARCH_LIST=8.9
export PATH=~/envs/midillm-vllm/bin:$PATH
which nvcc; nvcc --version | tail -2
cd ~/midi_rl_oscar
~/envs/midillm-vllm/bin/python gen_vllm.py --input speed_prompts.jsonl --output ~/scratch/midi_rl_oscar/speed/fidbg.jsonl --limit 24 --fast_stop 2>&1 | grep -v -E "it/s\]"
