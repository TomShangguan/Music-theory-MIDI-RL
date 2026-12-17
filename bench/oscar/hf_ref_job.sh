#!/bin/bash
#SBATCH -J midillm-hfref
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40s
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 0:50:00
#SBATCH -o %x-%j.out
# HF-transformers reference samples (bench/generate.py code path) for the vLLM sanity check.
module load python/3.11.11-5e66
export HF_HOME=~/scratch/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
cd ~/midi_rl_oscar
~/envs/midillm-vllm/bin/python hf_ref.py ref ~/scratch/midi_rl_oscar/speed/hf_ref.jsonl 64 2046 32
~/envs/midillm-vllm/bin/python sanity.py --vllm ~/scratch/midi_rl_oscar/speed/hf_ref.jsonl --local structure_outputs
