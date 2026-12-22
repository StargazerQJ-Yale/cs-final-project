#!/bin/bash
# LIBERO-90, one scene: score its test demos with our fine-tunes C1 (Goal only, step 1000) and C2 (co-trained, step 3000).
# Usage, from the bundle folder, after cluster/libero90.slurm has built data/processed/libero90_<scene>_frames.npz:
#   sbatch --export=ALL,HF_HOME=... cluster/libero90_c.slurm <scene>
# Writes results/libero90_<scene>_cgoal/ and results/libero90_<scene>_ccot/; scored episodes are skipped on resubmit.
#SBATCH --job-name=libero90-c
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
SC=${1:?usage: libero90_c.slurm <scene>}
R=/gpfs/radev/scratch/rakita/$USER/openvla_runs

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate openvla
export HF_HUB_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
for spec in cgoal:goal:1000 ccot:cotrain:3000; do
  name=${spec%%:*}; rest=${spec#*:}; run=${rest%%:*}; step=${rest#*:}
  python src/openvla_score.py --checkpoint "$(ls -d "$R/$run"/*--"${step}"_chkpt)" \
    --frames "data/processed/libero90_${SC}_frames.npz" --split test --out "results/libero90_${SC}_$name"
done
