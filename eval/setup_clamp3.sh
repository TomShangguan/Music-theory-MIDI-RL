#!/bin/bash
# Login-node setup for the evaluation side (has internet). Run detached:
#   setsid nohup bash ~/vmtr/eval/setup_clamp3.sh > ~/envs/setup_clamp3.log 2>&1 < /dev/null &
# 1. CLaMP 3 at the same commit as the local Mac copy (9016d2b), venv ~/envs/clamp3, versions from its
#    requirements.txt; torch 2.8.0 cu128 (runs on the GPU nodes' driver 575, as in midillm-vllm).
# 2. C2 weights, xlm-roberta-base (text encoder) and MERT-v1-95M (audio features) into ~/scratch/hf.
# 3. FluidSynth from conda-forge in its own env ~/envs/fluidsynth + the FluidR3_GM soundfont,
#    as MIDI-LLM's README sets up synthesis.
set -euo pipefail
export HF_HOME=~/scratch/hf
mkdir -p "$HF_HOME" ~/envs

echo "== clamp3 repo"
if [ ! -d ~/clamp3 ]; then git clone -q https://github.com/sanderwood/clamp3.git ~/clamp3; fi
git -C ~/clamp3 checkout -q 9016d2b0c8d12d1aa79c2e0ab201e6822bdc83a8
git -C ~/clamp3 log --oneline -1

echo "== venv"
module load python/3.11.11-5e66
ENV=~/envs/clamp3
[ -x "$ENV/bin/python" ] || python -m venv "$ENV"
"$ENV/bin/pip" install -q --upgrade pip
"$ENV/bin/pip" install -q torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
"$ENV/bin/pip" install -q -r ~/clamp3/requirements.txt pretty_midi huggingface_hub pandas
"$ENV/bin/python" -c "import torch, transformers, accelerate, nnAudio; print('torch', torch.__version__, torch.version.cuda, 'transformers', transformers.__version__, 'accelerate', accelerate.__version__)"

echo "== weights and models"
"$ENV/bin/python" - <<'EOF'
import os, shutil
from huggingface_hub import hf_hub_download, snapshot_download
name = ("weights_clamp3_c2_h_size_768_t_model_FacebookAI_xlm-roberta-base_t_length_128_a_size_768_a_layers_12"
        "_a_length_128_s_size_768_s_layers_12_p_size_64_p_length_512.pth")
dst = os.path.expanduser(f"~/clamp3/code/{name}")
if not os.path.exists(dst):
    p = hf_hub_download("sander-wood/clamp3", name)
    os.symlink(p, dst)
print("C2 weights at", os.path.realpath(dst), os.path.getsize(dst))
print("xlm-roberta at", snapshot_download("FacebookAI/xlm-roberta-base", allow_patterns=["*.json", "*.model", "*.safetensors"]))
print("MERT at", snapshot_download("m-a-p/MERT-v1-95M"))
EOF

echo "== fluidsynth + soundfont"
module load anaconda3/2023.09-0-aqbc
[ -x ~/envs/fluidsynth/bin/fluidsynth ] || conda create -q -y -p ~/envs/fluidsynth -c conda-forge --override-channels fluidsynth
~/envs/fluidsynth/bin/fluidsynth --version | head -1
mkdir -p ~/soundfonts
if [ ! -f ~/soundfonts/FluidR3_GM/FluidR3_GM.sf2 ]; then
  wget -q -O ~/soundfonts/FluidR3_GM.zip https://keymusician01.s3.amazonaws.com/FluidR3_GM.zip
  unzip -q -o ~/soundfonts/FluidR3_GM.zip -d ~/soundfonts/FluidR3_GM && rm ~/soundfonts/FluidR3_GM.zip
fi
ls -l ~/soundfonts/FluidR3_GM/*.sf2
echo SETUP_CLAMP3_DONE
