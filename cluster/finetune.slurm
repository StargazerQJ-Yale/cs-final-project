#!/bin/bash
# Option C: LoRA fine-tune of base OpenVLA on train-only LIBERO-Goal (308 episodes; no test or validation episodes),
# alone (DATASET=libero_goal_no_noops) or co-trained with LIBERO Spatial/Object/10 (DATASET=libero_goal_cotrain,
# a mixture added to openvla/prismatic/vla/datasets/rlds/oxe/mixtures.py).
# Official OpenVLA recipe: LoRA r=32, batch 16 per GPU, lr 5e-4, image augmentation.
# A full merged checkpoint (~15 GB) is saved every SAVE_STEPS steps under RUNS, so the best one can be picked on the
# validation episodes.
# Run from cs_final_project/ (which holds openvla/, rlds_ft/ and openvla_bundle/):
#   sbatch --export=ALL,HF_HOME=...,RUNS=...,DATASET=libero_goal_no_noops,MAX_STEPS=10000,SAVE_STEPS=1000 openvla_bundle/cluster/finetune.slurm
# DATA_ROOT (default rlds_ft): e.g. rlds_ft_fold<k>, the same datasets without cross-validation fold k (src/make_ft_split.py).
#SBATCH --job-name=openvla-ft-train
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gpus=4
#SBATCH --constraint=h100|a100-80g|h200
#SBATCH --cpus-per-task=16
#SBATCH --mem=240G
#SBATCH --time=2-00:00:00
#SBATCH --output=openvla_bundle/logs/%x_%j.out
set -eo pipefail

module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate openvla-ft

export HF_HUB_OFFLINE=1 WANDB_MODE=disabled
cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv
NGPU=$(nvidia-smi -L | wc -l)
RUNS=${RUNS:-runs}

torchrun --standalone --nnodes 1 --nproc-per-node "$NGPU" openvla/vla-scripts/finetune.py \
  --vla_path openvla/openvla-7b \
  --data_root_dir "${DATA_ROOT:-rlds_ft}" \
  --dataset_name "${DATASET:-libero_goal_no_noops}" \
  --run_root_dir "$RUNS" \
  --adapter_tmp_dir "$RUNS/adapter-tmp" \
  --batch_size 16 \
  --learning_rate 5e-4 \
  --image_aug True \
  --lora_rank 32 \
  --shuffle_buffer_size 20000 \
  --max_steps "${MAX_STEPS:-10000}" \
  --save_steps "${SAVE_STEPS:-1000}" \
  --save_latest_checkpoint_only False \
  "$@"
