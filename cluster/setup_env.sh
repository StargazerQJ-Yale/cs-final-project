#!/bin/bash
# README steps 1-3 in one go: conda env "openvla" + model download. Run from the bundle folder, on a node with internet:
#   HF_HOME=/path/with/20GB bash -l cluster/setup_env.sh
set -eo pipefail
: "${HF_HOME:?set HF_HOME to a folder with about 20 GB free}"
export HF_HOME

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda env list | grep -qE "^openvla\s" || conda create -y -n openvla python=3.10
conda activate openvla
pip install -r cluster/requirements.txt

huggingface-cli download openvla/openvla-7b-finetuned-libero-goal
huggingface-cli download openvla/openvla-7b --include "*.py" "*.json"   # code files the checkpoint loads

python -c "import torch, transformers, timm; print('torch', torch.__version__, '| transformers', transformers.__version__, '| timm', timm.__version__)"
echo SETUP_DONE
