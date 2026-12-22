#!/bin/bash
# LIBERO-90, one scene: train BC on the scene's non-test demos, then the metrics of every model on its test demos.
# C1/C2 use the temperatures fitted on LIBERO-Goal validation; B and BC are fitted on the scene's non-test demos.
# Usage, from the bundle folder, after cluster/libero90.slurm and cluster/libero90_c.slurm:
#   sbatch cluster/libero90_post.slurm <scene>
# Writes results/libero90_<scene>_bc{,_val}/ and results/metrics_libero90_<scene>_bc.json
#SBATCH --job-name=libero90-post
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
SC=${1:?usage: libero90_post.slurm <scene>}
PY=~/.conda/envs/openvla-ft/bin/python
cd "$SLURM_SUBMIT_DIR"
$PY src/bc.py --data "data/processed/libero90_$SC.npz" --stats "results/libero90_${SC}_cgoal/meta.json" \
  --out "results/libero90_${SC}_bc"
$PY src/evaluate.py --data "data/processed/libero90_$SC.npz" --planner "results/planner_libero90_$SC.npz" \
  --vla base="results/libero90_${SC}_base" cgoal="results/libero90_${SC}_cgoal" ccot="results/libero90_${SC}_ccot" \
        bc="results/libero90_${SC}_bc" \
  --tau-from base="results/libero90_${SC}_base" bc="results/libero90_${SC}_bc_val" --tau cgoal=1.752 ccot=1.641 \
  --out "results/metrics_libero90_${SC}_bc.json"
