#!/bin/bash
# Login-node setup (has internet). Run detached:
#   setsid nohup bash ~/midi_rl_oscar/setup_env.sh > ~/midi_rl_oscar/setup_env.log 2>&1 < /dev/null & disown
# vLLM 0.11.0 + torch 2.8.0 (cu128 wheels), as pinned in MIDI-LLM/requirements.txt;
# CUDA 12.8 runs on the GPU nodes' driver 575 (CUDA <= 12.9).
set -euo pipefail
module load python/3.11.11-5e66
ENV=~/envs/midillm-vllm
export HF_HOME=~/scratch/hf
mkdir -p "$HF_HOME"

if [ ! -x "$ENV/bin/python" ]; then
  python -m venv "$ENV"
fi
"$ENV/bin/pip" install -q --upgrade pip
"$ENV/bin/pip" install vllm==0.11.0 transformers==4.57.1 datasets mido
# anticipation: decoding only. --no-deps keeps its old pins away from torch/transformers.
"$ENV/bin/pip" install --no-deps "git+https://github.com/jthickstun/anticipation.git@af37397922665a0fb8d474d7988b0f3755a38d45"
"$ENV/bin/python" -c "import vllm, torch, transformers, anticipation.convert; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.version.cuda, 'transformers', transformers.__version__)"

"$ENV/bin/python" -c "
from huggingface_hub import snapshot_download
p = snapshot_download('slseanwu/MIDI-LLM_Llama-3.2-1B')
print('model at', p)
"
echo SETUP_DONE
