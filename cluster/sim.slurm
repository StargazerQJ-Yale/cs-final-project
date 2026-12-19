#!/bin/bash
# Run one Python script in the LIBERO simulator environment (env openvla-ft, EGL rendering on the job's GPU).
# Run from cs_final_project/ (which holds openvla/, LIBERO/, libero_config/ and openvla_bundle/):
#   sbatch --export=ALL,HF_HOME=... openvla_bundle/cluster/sim.slurm openvla_bundle/src/regen_libero90.py --scene ...
#SBATCH --job-name=libero-sim
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=openvla_bundle/logs/%x_%j.out
set -eo pipefail

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate openvla-ft

export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$SLURM_SUBMIT_DIR/libero_config"
cd "$SLURM_SUBMIT_DIR"
echo "host $(hostname)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
python "$@"
