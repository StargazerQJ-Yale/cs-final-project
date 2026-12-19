#!/bin/bash
# LIBERO-90 second test bed, one scene: build the data files from the re-rendered demos (src/regen_libero90.py),
# check the premise, score every episode with base OpenVLA (option B, zero-shot), and fit the planner.
# Usage, from the bundle folder:  sbatch --export=ALL,HF_HOME=... cluster/libero90.slurm <regen npz>
# Writes data/processed/libero90_<scene>{,_frames}.npz, results/libero90_<scene>_base/, results/planner_libero90_<scene>.npz
#SBATCH --job-name=libero90
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
RAW=${1:?usage: libero90.slurm <regen npz>}
SC=$(basename "$RAW" .npz)

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate openvla
export HF_HUB_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
PY_FT=~/.conda/envs/openvla-ft/bin/python   # the openvla env has no scipy

$PY_FT src/prepare_libero90.py "$RAW"
$PY_FT src/check_premise.py "data/processed/libero90_$SC.npz" || echo "premise check failed"
python src/openvla_score.py --frames "data/processed/libero90_${SC}_frames.npz" --checkpoint openvla/openvla-7b \
  --no-center-crop --split all --out "results/libero90_${SC}_base"
$PY_FT src/planner.py --data "data/processed/libero90_$SC.npz" --scene "$SC" --out "results/planner_libero90_$SC.npz" \
  || echo "planner failed"
