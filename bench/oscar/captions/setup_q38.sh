#!/bin/bash
# Login-node setup for the Qwen3.8-27B caption run (2026-11-16). Leaves ~/envs/midillm-vllm untouched.
#   setsid nohup bash setup_q38.sh > ~/setup_q38.log 2>&1 < /dev/null & disown
# 1. Separate env: vLLM 0.32.0 cu129 wheel (GitHub release) + torch 2.13.0+cu129, which run on driver 575.
#    vLLM's PyPI wheel is built for CUDA 13 and would need a newer driver.
# 2. Model snapshot Qwen/Qwen3.8-27B-FP8 at a pinned revision into HF_HOME=~/scratch/hf.
set -uo pipefail
module load python/3.11.11-5e66
export HF_HOME=~/scratch/hf
REV=c3a462cc3d38cf351f3b26cbd763469eeb74ef81
WHL=https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0%2Bcu129-cp38-abi3-manylinux_2_28_x86_64.whl

(
  ~/envs/midillm-vllm/bin/python -c "
from huggingface_hub import snapshot_download
p = snapshot_download('Qwen/Qwen3.8-27B-FP8', revision='$REV', max_workers=8)
print('MODEL_PATH', p)"
  echo MODEL_DONE $?
) > ~/setup_q38_model.log 2>&1 &
MPID=$!

python -m venv ~/envs/vllm032-cu129
~/envs/vllm032-cu129/bin/pip install -q --upgrade pip
~/envs/vllm032-cu129/bin/pip install "vllm @ $WHL" --extra-index-url https://download.pytorch.org/whl/cu129
echo PIP_DONE $?
~/envs/vllm032-cu129/bin/python -c "
import torch, vllm, transformers
print('torch', torch.__version__, torch.version.cuda, 'vllm', vllm.__version__, 'transformers', transformers.__version__)"
wait $MPID
cat ~/setup_q38_model.log | tail -3
du -sh ~/envs/vllm032-cu129 ~/scratch/hf/hub/models--Qwen--Qwen3.8-27B-FP8
echo SETUP_DONE
