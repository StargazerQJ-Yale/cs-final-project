#!/bin/bash
# Usage, from the bundle folder:  mkdir -p logs && sbatch cluster/score.slurm --sanity 20
#                                  sbatch cluster/score.slurm --split test
# Arguments after the script name are passed to src/openvla_score.py.
#SBATCH --job-name=openvla-score
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail                 # no -u: conda's activate scripts reference unset variables

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate openvla

export HF_HUB_OFFLINE=1          # compute nodes may have no internet: download the model beforehand (README step 3)
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
python src/openvla_score.py "$@"
