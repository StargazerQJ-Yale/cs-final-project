#!/bin/bash
# Assistance experiment: the LIBERO simulator inside the openvla-ft env, as in OpenVLA's LIBERO instructions.
#   bash -l cluster/setup_sim_env.sh <work dir holding openvla/>
# Jobs that use it need:  export LIBERO_CONFIG_PATH=<work dir>/libero_config MUJOCO_GL=egl
set -eo pipefail
W=${1:?usage: setup_sim_env.sh <work dir holding openvla/>}

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate openvla-ft

cd "$W"
[ -d LIBERO ] || git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
echo "LIBERO commit: $(git -C LIBERO rev-parse HEAD)"
pip install -e LIBERO
pip install -r openvla/experiments/robot/libero/libero_requirements.txt
# the newest mujoco/opencv/numba pull in numpy 2, which tensorflow 2.15 cannot use; mujoco 2.3 is what LIBERO was built on
pip install "numpy==1.26.4" "mujoco==2.3.7" "opencv-python==4.10.0.84" "numba==0.60.0"
pip check
# LIBERO/libero has no __init__.py, so the editable install cannot map `libero`; put the repo on the path instead
echo "$W/LIBERO" > "$(python -c 'import site; print(site.getsitepackages()[0])')/libero_repo.pth"

# LIBERO asks for its paths interactively on first import unless this config exists
export LIBERO_CONFIG_PATH="$W/libero_config"
mkdir -p "$LIBERO_CONFIG_PATH"
R="$W/LIBERO/libero/libero"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<YAML
benchmark_root: $R
bddl_files: $R/bddl_files
init_states: $R/init_files
datasets: $W/LIBERO/libero/datasets
assets: $R/assets
YAML

python - <<'PY'
from libero.libero import benchmark
suite = benchmark.get_benchmark_dict()["libero_goal"]()
print(suite.n_tasks, "LIBERO-Goal tasks:", [suite.get_task(i).language for i in range(suite.n_tasks)])
import robosuite, mujoco
print("robosuite", robosuite.__version__, "| mujoco", mujoco.__version__)
PY
echo SIM_SETUP_DONE
