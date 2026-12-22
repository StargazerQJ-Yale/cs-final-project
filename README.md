# Inferring a teleoperator's intent: a goal-directed planner vs. OpenVLA

Govind Velamoor, Zikun Jin, Grant Sutherland

A robot watches a person teleoperate an arm and, after every action, updates a posterior over which of the 10
LIBERO-Goal tasks the person intends (Bayesian inverse planning). The only model-specific part is the action likelihood
P(action | state, task). We compare:

- the noisy goal-directed planner from class;
- OpenVLA's action-token probabilities: A = released LIBERO-Goal checkpoint (trained on our test demos, a ceiling),
  B = base OpenVLA-7B, C1 = our LoRA fine-tune on the training demos, C2 = C1 co-trained with LIBERO-Spatial/Object/10;
- a behaviour-cloning (BC) baseline: a 2-layer MLP on the scene state, trained only on the demos.

The write-up is [report/report.tex](report/report.tex). To compile it, upload the `report/` folder to Overleaf.

## Main results (100 held-out LIBERO-Goal demos)

- Off-the-shelf OpenVLA (B) explains human actions no better than uniform; its final guess is right 19% of the time.
- Fine-tuned OpenVLA (C) is sure of the task (P >= 0.9) after 4-5% of a demo; the planner needs 41%. C explains each
  action 3.5 nats better than the planner, in every test demo.
- BC is sure after 6% of a demo and comes within 0.3-0.4 nats of C: the gain comes from the demos, not the VLA.
- On three LIBERO-90 scenes with no fine-tuning data, C identifies the task 20-37% of the time; the planner 93-100%;
  BC trained on each scene's demos 85-100%.
- In the simulator, a robot that takes over once the calibrated posterior reaches 0.9 does so after 12% of a demo with
  C2 (task success 79%), and after 59% with the planner (success 49%).

## Layout

```
src/        all code (one script per step; each file's docstring says what it does and how to run it)
cluster/    Slurm jobs and environment setup for the GPU steps (Yale Misha)
results/    metrics_*.json from src/evaluate.py, checkpoint choices (*_select.txt),
            assist/ simulator rollouts (rollouts_*.jsonl), their plan and summary
figures/    figures from src/figures.py
report/     LaTeX report and the figures it uses
data/processed/ft_split*.json   which demos each fine-tune trained and validated on
PLAN.md     working notes and decisions, in the order they were made
```

Names used in results files: `planner`; `ft` = A, `base` = B, `cgoal` = C1, `ccot` = C2, `bc` = BC. The suffix `_tau1`
is the raw model, `_taufit` the model with a temperature fitted on validation demos.

## Not in this repo

Too large or regenerable: raw and processed data (16 GB), per-demo OpenVLA and BC scores (10 GB), fine-tuned
checkpoints and planner log-likelihoods (`*.npz`). To rebuild them, download:

- LIBERO-Goal HDF5 demos: Hugging Face `yifengzhu-hf/LIBERO-datasets` (`libero_goal`) to `data/libero_goal_hdf5/libero_goal`
- OpenVLA's re-rendered RLDS: Hugging Face `openvla/modified_libero_rlds` (`libero_goal_no_noops`) to
  `data/libero_goal_rlds/libero_goal_no_noops/1.0.0`

## Setup

Local steps (data, planner, BC, metrics, figures): Python 3.11, `pip install -r requirements.txt`. TensorFlow 2.15
needs numpy < 2.

GPU steps (OpenVLA scoring, fine-tuning, LIBERO-90 rendering, simulator): see [cluster/README.md](cluster/README.md) and
`cluster/setup_env.sh`, `setup_ft_env.sh`, `setup_sim_env.sh`. On the cluster the repo was checked out as
`openvla_bundle/`, and some job scripts assume that path.

## Pipeline

```bash
# 1. Data
python src/prepare_data.py          # join RLDS and HDF5 -> data/processed/libero_goal.npz (test split: seed 0)
python src/check_premise.py         # is the task readable from the first frame? (no)
python src/export_frames.py         # images for OpenVLA -> data/processed/openvla_frames.npz
python src/export_sim_states.py     # MuJoCo states for the simulator -> data/processed/sim_states.npz

# 2. Planner (fit on training demos; --fold k for cross-validation)
python src/planner.py               # -> results/planner_loglik.npz

# 3. OpenVLA scores (GPU)
python src/openvla_score.py --split test                                                      # A
python src/openvla_score.py --checkpoint openvla/openvla-7b --no-center-crop --out results/openvla_base --split test   # B
#    C1/C2: src/make_ft_split.py, then cluster/finetune.slurm and cluster/after_finetune.slurm
#    (checkpoint picked on validation demos by src/select_ckpt.py, then the test split is scored)

# 4. BC baseline (CPU, under a minute)
python src/bc.py --data data/processed/libero_goal.npz --stats results/cgoal/meta.json \
    --val-from results/cgoal_val --out results/bc

# 5. Inference and metrics
python src/evaluate.py --vla ft=results/openvla_ft base=results/openvla_base cgoal=results/cgoal ccot=results/ccot \
    bc=results/bc --tau-from base=results/openvla_base_val cgoal=results/cgoal_val ccot=results/ccot_val \
    bc=results/bc_val --out results/metrics_test_bc.json
python src/evaluate.py --planner results/planner_loglik_fold?.npz --vla base=results/openvla_base_all \
    --out results/metrics_cv.json

# 6. LIBERO-90 transfer: src/regen_libero90.py (cluster), src/prepare_libero90.py, src/planner.py --scene,
#    cluster/libero90.slurm, cluster/libero90_c.slurm (C1/C2 scores), cluster/libero90_post.slurm (BC + metrics)

# 7. Assistance in the simulator
python src/assist.py plan ...       # which rollouts to run (see the docstring)
#    cluster/assist.slurm runs src/assist_sim.py
python src/assist.py analyze        # -> results/assist/summary.json

# 8. Policy vs inference: eight C1/C2 checkpoints as the policy (cluster/eval_policy.slurm, src/assist_sim.py)
python src/policy_corr.py --metrics results/metrics_policy.json --rollouts results/policy_eval --out figures

# 9. Figures (PDF + PNG, drawn at the printed size in the report's font)
python src/figures.py --metrics results/metrics_test_bc.json --assist results/assist/summary.json --out figures \
    --l90 "results/metrics_libero90_*_bc.json"
```
