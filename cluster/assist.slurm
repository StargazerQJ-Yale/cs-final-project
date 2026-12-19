#!/bin/bash
# Assistance experiment rollouts in the LIBERO simulator, one GPU per array task (each runs every n-th job).
# Run from cs_final_project/ (which holds openvla/, LIBERO/, libero_config/ and openvla_bundle/):
#   sbatch --array=0-7 --export=ALL,HF_HOME=... openvla_bundle/cluster/assist.slurm --jobs <jobs.json> --out <dir>/rollouts
# Each array task appends to <out>_<task id>.jsonl; resubmitting skips finished rollouts.
# A crashed task resubmits itself on another node (env TRY, EXCLUDE: retries so far and nodes to avoid).
#SBATCH --job-name=assist-sim
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=openvla_bundle/logs/%x_%A_%a.out
set -eo pipefail

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate openvla-ft

export HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$SLURM_SUBMIT_DIR/libero_config" PYTHONFAULTHANDLER=1
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "host $(hostname)  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
I=${SLURM_ARRAY_TASK_ID:-0}
N=${NUM_SHARDS:-${SLURM_ARRAY_TASK_COUNT:-1}}   # NUM_SHARDS: when re-running a subset of the array
args=("$@")
for k in "${!args[@]}"; do   # --out PREFIX -> PREFIX_<task id>.jsonl
  if [ "${args[$k]}" = "--out" ]; then args[$((k + 1))]="${args[$((k + 1))]}_$I.jsonl"; fi
done
python openvla_bundle/src/assist_sim.py --shard "$I" --num-shards "$N" "${args[@]}" || {
  rc=$?
  # MuJoCo's EGL rendering aborts on some nodes: resubmit this shard elsewhere (finished rollouts are skipped), at most 3 times.
  export TRY=$((${TRY:-0} + 1)) EXCLUDE="${EXCLUDE:+$EXCLUDE,}$(hostname -s)" NUM_SHARDS="$N"
  if [ "$TRY" -le 3 ]; then
    echo "exit $rc on $(hostname -s): resubmitting shard $I (retry $TRY), excluding $EXCLUDE"
    sbatch -A "$SLURM_JOB_ACCOUNT" --array="$I" --exclude="$EXCLUDE" --export=ALL openvla_bundle/cluster/assist.slurm "$@"
  fi
  exit "$rc"
}
