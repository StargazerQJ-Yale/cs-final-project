#!/bin/bash
# Option C: conda env "openvla-ft" with the official OpenVLA repo (for LoRA fine-tuning). Run on a node with internet:
#   bash -l cluster/setup_ft_env.sh <work dir>
set -eo pipefail
W=${1:?usage: setup_ft_env.sh <work dir to clone openvla into>}

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda env list | grep -qE "^openvla-ft\s" || conda create -y -n openvla-ft python=3.10
conda activate openvla-ft

cd "$W"
[ -d openvla ] || git clone https://github.com/openvla/openvla.git
cd openvla
echo "openvla commit: $(git rev-parse HEAD)"
pip install -e .
# tensorflow-metadata>=1.15 needs protobuf>=5.26 (google.protobuf.runtime_version), which tensorflow 2.15 does not allow;
# the newest wandb then needs protobuf>=4, so pin one that works with protobuf 3.20 (it is only imported: WANDB_MODE=disabled)
pip install "tensorflow-metadata==1.14.0" "wandb==0.16.6"
pip check

# Co-training mixture: train-only LIBERO-Goal (weight 3 => about 1/3 of each batch, since weights are scaled by dataset
# size) plus the three other LIBERO suites (same robot, action space and human teleoperation; none of our test demos)
python - <<'PY'
p = "prismatic/vla/datasets/rlds/oxe/mixtures.py"
src = open(p).read()
if "libero_goal_cotrain" not in src:
    entry = ('    "libero_goal_cotrain": [\n        ("libero_goal_no_noops", 3.0),\n        ("libero_spatial_no_noops", 1.0),\n'
             '        ("libero_object_no_noops", 1.0),\n        ("libero_10_no_noops", 1.0),\n    ],\n')
    head, tail = src.rsplit("}\n# fmt: on", 1)
    open(p, "w").write(head + entry + "}\n# fmt: on" + tail)
print("mixture ok:", "libero_goal_cotrain" in open(p).read())
PY

python -c "import torch, transformers, peft, tensorflow as tf, tensorflow_datasets as tfds, dlimp; print('torch', torch.__version__, '| transformers', transformers.__version__, '| peft', peft.__version__, '| tf', tf.__version__, '| tfds', tfds.__version__)"
echo FT_SETUP_DONE
