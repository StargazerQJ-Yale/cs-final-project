#!/bin/bash
# After an option-C fine-tune: score the 20 validation episodes with every saved checkpoint, pick the best step
# (src/select_ckpt.py), then score the test split with it. Submit with --dependency=afterok:<fine-tune job>.
# Usage, from the bundle folder:
#   sbatch --export=ALL,HF_HOME=... cluster/after_finetune.slurm <runs dir> <out name>
# Writes <runs dir>/val_scores/<step>/, <runs dir>/best_step.txt and results/<out name>/.
# Optional environment:
#   L90="SCENE ..."    also score the LIBERO-90 test episodes of these scenes: results/libero90_<scene>_<out name>/
#   FOLDS="1 2 3 4"    then retrain on each cross-validation fold (DATASET, the best step) and score its held-out
#                      episodes: results/<out name>_fold<k>/
#   BEST_STEP, EPISODES  skip validation: score these comma-separated episodes with the checkpoint of this step
# Scored episodes are skipped, so it can be resubmitted.
#SBATCH --job-name=after-ft
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
set -eo pipefail
R=${1:?usage: after_finetune.slurm <runs dir> <out name>}
NAME=${2:?usage: after_finetune.slurm <runs dir> <out name>}

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate openvla
export HF_HUB_OFFLINE=1
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
PY_FT=~/.conda/envs/openvla-ft/bin/python   # the openvla env has no scipy

if [ -n "$BEST_STEP" ]; then
  ck=$(ls -d "$R"/*--"$BEST_STEP"_chkpt)
  python src/openvla_score.py --checkpoint "$ck" --out "results/$NAME" --episodes "${EPISODES:?EPISODES is required with BEST_STEP}"
  exit 0
fi

VAL=$(python -c "import json; print(','.join(map(str, json.load(open('data/processed/ft_split.json'))['val'])))")
for ck in "$R"/*--*_chkpt; do
  step=${ck##*--}
  step=${step%_chkpt}
  echo "== validation episodes, checkpoint step $step"
  python src/openvla_score.py --checkpoint "$ck" --out "$R/val_scores/$step" --episodes "$VAL"
done
$PY_FT src/select_ckpt.py "$R/val_scores" | tee "$R/select.txt"
best=$(sed -n 's/^best checkpoint: step \([0-9]*\).*/\1/p' "$R/select.txt")
echo "$best" > "$R/best_step.txt"
ck=$(ls -d "$R"/*--"$best"_chkpt)

for k in $FOLDS; do   # same recipe and number of steps, trained without fold k
  ids=$($PY_FT -c "import sys, numpy as np; sys.path.insert(0, 'src'); from folds import fold_split
print(','.join(map(str, np.flatnonzero(fold_split(np.load('data/processed/libero_goal.npz'), $k)))))")
  tid=$(cd .. && RUNS="$R"_fold$k DATA_ROOT=rlds_ft_fold$k MAX_STEPS=$best SAVE_STEPS=$best \
        sbatch --parsable -A "$SLURM_JOB_ACCOUNT" --job-name=openvla-ft-"$NAME"-fold$k --export=ALL openvla_bundle/cluster/finetune.slurm)
  FOLDS= L90= BEST_STEP=$best EPISODES=$ids sbatch -A "$SLURM_JOB_ACCOUNT" --dependency=afterok:"$tid" \
    --job-name=score-"$NAME"-fold$k --export=ALL cluster/after_finetune.slurm "$R"_fold$k "${NAME}_fold$k"
done

python src/openvla_score.py --checkpoint "$ck" --out "results/$NAME" --split test
for sc in $L90; do
  f=data/processed/libero90_${sc}_frames.npz
  if [ -f "$f" ]; then
    python src/openvla_score.py --checkpoint "$ck" --frames "$f" --split test --out "results/libero90_${sc}_$NAME"
  else
    echo "skipping LIBERO-90 $sc: $f not found"
  fi
done
