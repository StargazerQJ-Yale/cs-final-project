#!/bin/bash
#SBATCH --job-name=eval-fine
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
# Metrics for the finer checkpoint sweep (C1 step 200, C2 step 500): LIBERO-Goal test, then LIBERO-90 with the
# temperatures fitted on LIBERO-Goal validation. Run from the bundle folder.
set -eo pipefail
PY=~/.conda/envs/openvla-ft/bin/python
S=/gpfs/radev/scratch/rakita/$USER/openvla_runs
cd "$SLURM_SUBMIT_DIR"
$PY src/evaluate.py --vla ft=results/openvla_ft base=results/openvla_base cgoal=results/cgoal_fine ccot=results/ccot_fine \
  --tau-from base=results/openvla_base_val cgoal=$S/goal_fine/val_scores/200 ccot=$S/cotrain_fine/val_scores/500 \
  --out results/metrics_test_fine.json
tau() { $PY -c "import json; print(json.load(open('results/metrics_test_fine.json'))['models']['$1_taufit']['tau'])"; }
TG=$(tau cgoal); TC=$(tau ccot)
echo "tau: cgoal $TG, ccot $TC"
for sc in KITCHEN_SCENE4 KITCHEN_SCENE10 LIVING_ROOM_SCENE2; do
  echo "=================== $sc"
  $PY src/evaluate.py --data data/processed/libero90_$sc.npz --planner results/planner_libero90_$sc.npz \
    --vla base=results/libero90_${sc}_base cgoal=results/libero90_${sc}_cgoal_fine ccot=results/libero90_${sc}_ccot_fine \
    --tau-from base=results/libero90_${sc}_base --tau cgoal=$TG ccot=$TC --out results/metrics_libero90_${sc}_fine.json
done
