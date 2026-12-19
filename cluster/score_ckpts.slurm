#!/bin/bash
# Score the validation episodes with every merged checkpoint of one fine-tune run (one GPU, one checkpoint at a time).
# Usage, from the bundle folder:
#   sbatch --export=ALL,HF_HOME=... cluster/score_ckpts.slurm <runs dir> <comma-separated episode ids>
# Writes <runs dir>/val_scores/<step>/ep_*.npz; finished episodes are skipped, so it can be resubmitted.
#SBATCH --job-name=score-ckpts
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
R=${1:?usage: score_ckpts.slurm <runs dir> <episode ids>}
EPS=${2:?usage: score_ckpts.slurm <runs dir> <episode ids>}

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate openvla

export HF_HUB_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
for ck in "$R"/*--*_chkpt; do
  step=${ck##*--}
  step=${step%_chkpt}
  echo "== checkpoint step $step"
  python src/openvla_score.py --checkpoint "$ck" --out "$R/val_scores/$step" --episodes "$EPS"
done
