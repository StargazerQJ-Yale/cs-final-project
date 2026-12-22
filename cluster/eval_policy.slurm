#!/bin/bash
#SBATCH --job-name=eval-policy
#SBATCH --partition=devel
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# Goal-inference metrics on the 100 LIBERO-Goal test demos for the 8 checkpoints whose task success is measured as
# policies (results/policy_eval/), each with the temperature fitted on its own validation scores. Run from the bundle
# folder, after the test splits of cgoal_s3000, cgoal_s6000, cgoal_s10000 and ccot_s9000 are scored.
set -eo pipefail
PY=~/.conda/envs/openvla-ft/bin/python
R=/gpfs/radev/scratch/rakita/$USER/openvla_runs
cd "$SLURM_SUBMIT_DIR"
$PY src/evaluate.py \
  --vla c1_200=results/cgoal_fine c1_1000=results/cgoal c1_3000=results/cgoal_s3000 c1_6000=results/cgoal_s6000 \
        c1_10000=results/cgoal_s10000 c2_500=results/ccot_fine c2_3000=results/ccot c2_9000=results/ccot_s9000 \
  --tau-from c1_200=$R/goal_fine/val_scores/200 c1_1000=$R/goal/val_scores/1000 c1_3000=$R/goal/val_scores/3000 \
        c1_6000=$R/goal/val_scores/6000 c1_10000=$R/goal/val_scores/10000 c2_500=$R/cotrain_fine/val_scores/500 \
        c2_3000=$R/cotrain/val_scores/3000 c2_9000=$R/cotrain/val_scores/9000 \
  --out results/metrics_policy.json
