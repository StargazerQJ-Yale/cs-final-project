# Bayesian inverse planning for assistive teleoperation — plan

**Question.** While a person teleoperates a robot arm, how fast can an observer infer which of the
10 LIBERO-Goal tasks they intend, and which action model better explains how people actually move:
a noisy goal-directed planner, or a pretrained vision-language-action model (OpenVLA)?

## Core model (shared by both conditions)

- Hypotheses: task g in {1..10} (the 10 LIBERO-Goal instructions), uniform prior.
- Data per episode: states s_1..T (images / end-effector pose + scene), actions a_1..T (7-D: dxyz, drot, gripper).
- Posterior after step t: `P(g | a_1:t, s_1:t) ∝ P(g) · Π_τ≤t P(a_τ | s_τ, g, M)`.
- Each model M only has to supply one thing: a `T x 10` matrix of `log P(a_t | s_t, g)` per episode.
  Inference, metrics and plots are model-agnostic and consume that matrix.

### M1: noisy goal-directed planner (from class)
- Each task = ordered subgoals in end-effector space (for example, reach bowl, then move to stove).
  Object positions come from the simulator state at t=0; the active subgoal is chosen by phase (gripper closed or object reached).
- Boltzmann-rational choice of the translation direction: `P(a | s, g) ∝ exp(β · cos(a_xyz, subgoal − ee_pos))`
  (a von Mises–Fisher on the unit sphere). Speed, rotation and gripper get task-independent models fitted on training data.
- β (and a small lapse / "stop" mixture) are fitted by maximum likelihood on the training demos only.

### M2: OpenVLA action likelihood
- OpenVLA emits 7 action tokens (256 bins per dimension) autoregressively. With teacher forcing on the
  observed action, `log P(a | image, instr_g) = Σ_d log P(tok_d | image, instr_g, tok_<d)`.
- 10 forward passes per frame (one per instruction); the image prefix can be shared or batched.
- The observed action is tokenized exactly as OpenVLA does: q01/q99 normalization from the checkpoint's
  `norm_stats`, gripper convention flip, 256 bins. The image is rotated 180°, as in OpenVLA's LIBERO preprocessing.

### Making log evidence comparable
Both models must assign probability to the same events. Use OpenVLA's 256-bin action tokens as the
shared discrete action space: planner mass for a bin is its density × bin volume (with the Jacobian from polar to Cartesian).
- Primary comparison: translation tokens (dims 1–3), which both models model directly.
- Secondary comparison: the full 7-D action.

## Metrics
- **Steps to identify**: the first t at which `P(g_true | ·) ≥ θ` (θ = 0.9, also swept 0.5–0.99), in raw steps and
  as a fraction of episode length. Also accuracy-vs-time curves (argmax = g_true at step t) and confusion over time
  (the four bowl tasks should stay confusable until the bowl is lifted).
- **Log evidence** on held-out episodes: `log Σ_g P(g) Π_t P(a_t | s_t, g, M)`, summed over episodes, giving a Bayes factor between M2 and M1.
  Also report per-step log-likelihood under the true task (bits per action).

## Data
- Source: LIBERO-Goal human teleoperation demos (SpaceMouse), 50 per task.
  - Original HDF5 (`yifengzhu-hf/LIBERO-datasets`): all demos, sim states (object poses), 128x128 images.
  - OpenVLA RLDS (`openvla/modified_libero_rlds/libero_goal_no_noops`): 256x256 re-rendered images, no-ops removed, failed replays dropped.
  - These two are joined on the action sequence (the RLDS actions are the HDF5 actions with no-ops removed).
- No-op steps are dropped for both models, following OpenVLA's convention.
- Split: per task, 40 train (planner fitting) / 10 test (all reported numbers). Fixed seed.
- **Caveat**: `openvla-7b-finetuned-libero-goal` was trained on all of these demos, so its test numbers are in-sample.

## Findings so far
- RLDS: 428 episodes (33–50 per task; 72 failed replays were dropped by OpenVLA), 52,042 steps,
  mean length per task 89–199 steps.
- Action xyz is aligned with world-frame end-effector displacement (corr ≈ 0.91 per axis, ≈ 1 cm per step per unit action).
  So the planner can compare action direction with goal direction in world coordinates.
- Robot start pose is the same in every episode (end-effector std < 1 cm).
- Gripper toggle keyframes are tight across demos (1–3 cm std), so waypoints can be the training-set means of the keyframe positions.
  - The 4 bowl tasks (plate / stove / cabinet top / top drawer) share the bowl-grasp point, and the 2 wine-bottle tasks share theirs.
    They should only separate once the object is carried.
  - "Open the top drawer and put the bowl inside" opens the drawer without closing the gripper, so it starts toward the drawer and not the bowl.
  - Middle drawer and push plate have 0 toggles; turn on stove has 1. These need a contact waypoint that is not defined by the gripper.
  - A few demos re-grasp (4 toggles instead of 2), so phase tracking must not just count toggles.
- All 428 RLDS episodes match exactly one HDF5 demo by action sequence. The output is `data/processed/libero_goal.npz` (`src/prepare_data.py`).
  Split per task: 10 test, 23–40 train (seed 0).
- The RLDS replay drifts from the original run (largest end-effector deviation per episode: median 1.7 cm, 95th percentile 3.9 cm, max 11.6 cm).
  The planner uses the original-run states (`ee_pos`, `obj_pos`), since those are what the operator saw.
  OpenVLA uses the replay images, since those are what it was trained on.
- **Premise holds** (`src/check_premise.py`): classifying the task from the first-step scene state (object positions,
  drawers and knob, end-effector) is at chance with leave-one-out validation (1-NN 0.10, nearest centroid 0.13, majority class 0.12).
  From the last step it is 1.00. Each object's initial position has the same distribution in every task (std ≈ 1 cm).

### Step 2: planner (`src/planner.py`, output `results/planner_loglik.npz`)
- Plans: each task is 2–4 phases. A phase ends when its object starts to move (1 cm, or 0.05 rad for the knob,
  or the drawer is ≥ 12 cm open). Waypoint = mean end-effector position at that event over the training demos,
  relative to the anchor object's initial position. Phase tracking uses the scene, so re-grasps are harmless.
- Direction: `eps/4π + (1−eps)·vMF(κ(d))`, `κ(d) = β·d/(d+d0)`. Fitted on the train split: β = 3.40, d0 = 7.7 cm, lapse ≈ 0.
  That is 0.41 nats per step better than a uniform direction.
- Gripper: the plan says open / closed / grasp-within-r / release-within-r. Fitted: r = 3 cm, mismatch rate 0.11.
  Adding it fixed late-episode flips (bowl-on-plate vs push-plate) and raised test final accuracy from 0.97 to 0.99. Identification speed did not change.
- Test split (direction + gripper): P(true) first reaches 0.9 at a median of step 46 (0.41 of the episode).
  - Fast: stove 7, top drawer 8 (stable from 44), cream cheese 22, push plate 26.
  - Slow: bowl tasks 45–66 and wine tasks 60–73 (they separate only when the object is carried), and the middle drawer at 70 (confused with the top drawer while reaching).
  - 1/100 test episodes ends wrong: middle drawer → push plate in the last 15 steps.
- Known limitation: straight-line waypoints. People lift, arc and slow down near targets. Speed is not used yet.

## Steps
- [x] 0. Environment (project `.venv`: numpy 1.26, TF 2.15, tfds 4.9.4). Open decisions are still pending (see below).
- [x] 1. Data: download, inspect, check the premise that the first frame does not reveal the task, join HDF5 and RLDS, write the aligned dataset
- [x] 2. M1 planner: subgoal definitions, likelihood, fit β on the train split, sanity checks
- [x] 3. Inference and metrics engine (`src/evaluate.py`; figures `src/figures.py` → `figures/`)
  - Posterior, identification time (P(true) stays ≥ θ), decision curve (commit when max P ≥ θ), mean P(true) vs fraction
    of the demo, confusion, log evidence in OpenVLA's translation bins (+ gripper), Bayes factor per episode.
  - Evidence: planner density = direction vMF × task-independent speed KDE / r², times the bin volume. Steps with a clipped
    or near-zero translation (8%) are left out for both models.
  - **Finding: raw posteriors are overconfident.** Consecutive actions are strongly correlated, so the product of
    per-step likelihoods over-counts the evidence: the raw planner commits at 0.9 after 11% of the demo but is right only 30%.
    Calibrated posterior P ∝ exp(λ·Σ ll), λ fitted on non-test episodes (planner: λ = 0.09, i.e. one action ≈ 1/11 of an
    independent observation): commit at 0.9 → 99% right after 59% of the demo. Argmax is unchanged by λ.
- [x] 4. M2 OpenVLA (test split, 100 episodes, scored on Misha)
  - [x] Pipeline checked against OpenVLA's source; sanity job PASSED (teacher forcing = greedy on 100% of tokens).
  - **Finding: the LIBERO-Goal fine-tuned checkpoint memorized all 428 demos** (greedy = human action token for token,
    true instruction ranked 1st on every frame). It is only a labeled ceiling.
  - **Decided (user): A + B + C.**
    - [x] A. Fine-tuned checkpoint (memorized ceiling): identifies the task at 1% of the demo; −0.06 nats/step.
    - [x] B. Base `openvla-7b` zero-shot: final accuracy 0.19–0.28; translation evidence −41.5 nats/step at τ = 1;
      fitted τ = 6.9 makes it −16.64, exactly uniform over the bins, and λ → 0. **Without fine-tuning, OpenVLA carries
      no information about which LIBERO task a human is doing.** (Planner: −15.98, better than uniform.)
    - [ ] C. Our own LoRA fine-tunes of base OpenVLA, never on test demos (`cluster/finetune.slurm`, 4×H100/A100 on one node):
      - C1 Goal only: 308 train episodes, 10k steps (batch 64, ≈17 epochs), a checkpoint every 1k steps.
      - C2 co-trained (decided: more data against over-fitting): Goal-train (weight 3 ≈ 1/3 of each batch) + LIBERO
        Spatial/Object/10 (1,265 more human demos, same robot and action space), 30k steps, a checkpoint every 3k steps,
        so its Goal exposure matches C1 checkpoint for checkpoint. Mixture `libero_goal_cotrain` (added in `setup_ft_env.sh`).
      - Smoke test passed (1 GPU, 20 steps, merged checkpoints load and score). Checkpoints on scratch
        (`/gpfs/radev/scratch/rakita/$USER/openvla_runs`).
      - [ ] Pick each run's checkpoint on the 20 validation episodes (τ-fitted true-task log-likelihood), score test.
- [ ] 5. Robustness and "real runs" (decided by the user: do all)
  - [ ] a. 5-fold cross-validation (`src/folds.py`: fold 0 = the test split; the other episodes dealt into folds 1–4 per task).
    - [x] Planner: β 3.30–3.43, d0 7.5–8.0 cm across folds; final accuracy 1.00, P ≥ 0.9 at 0.44 of the demo (all 428 episodes).
    - [ ] B on all 428 episodes (zero-shot, no fold needed). C: re-train folds 1–4 with the chosen recipe and step count.
  - [ ] b. Assistance in the LIBERO simulator (`src/assist.py` plans/analyzes, `src/assist_sim.py` + `cluster/assist.slurm` run).
    The sim restarts at the exact MuJoCo state of the human demo after a handover step (`data/processed/sim_states.npz`);
    the OpenVLA Goal policy finishes using the inferred instruction; success = the human's TRUE task is done.
    Conditions: handover at 10–90% of the demo; commit when max P ≥ 0.9/0.99 (raw and calibrated); oracle instruction.
    - [x] Sim env (LIBERO + robosuite 1.4.1 + mujoco 2.3.7 in `openvla-ft`, `cluster/setup_sim_env.sh`); smoke test OK.
    - [ ] 2,539 rollouts for planner/A/B/oracle (array jobs); C's rollouts are added once its checkpoint is chosen.
  - [ ] c. Second test bed: LIBERO-90 multi-task scenes (re-render at 256 px with OpenVLA's regenerate script; planner
    plans per scene).
- [ ] 6. Write-up

## Results of the overnight run (pulled 2026-12-14)
Metrics: `results/metrics_test_ABC.json` (test split), `results/metrics_cv.json` (all 428 episodes, 5 folds),
`results/metrics_libero90_<scene>.json`, `results/assist/summary.json`. Figures: `figures/`.
- **C checkpoints** (`results/{cgoal,ccot}_select.txt`): the validation criterion (τ-fitted true-task log-likelihood)
  is best at the *earliest* saved checkpoint and falls steadily after it: C1 step 1000 of 10k, C2 step 3000 of 30k.
  Validation final accuracy is 1.00 at every step. C2 was preempted at about step 9.4k, which does not change the pick.
  The CV folds re-train C2 for 3000 steps.
- **LIBERO-Goal test (100 episodes)**, with τ and λ fitted on validation episodes:

  | model | final acc | P(true) ≥ 0.9 from | calibrated commit @0.9: acc / when | translation evidence (nats/step) |
  |---|---|---|---|---|
  | planner | 0.99 | 0.41 | 0.99 / 0.59 | −15.99 |
  | B zero-shot | 0.19 | — | never confident | −16.64 (= uniform) |
  | C1 Goal only | 1.00 | 0.05 | 0.96 / 0.19 | −12.51 |
  | C2 co-trained | 1.00 | 0.04 | 0.93 / 0.12 | −12.45 |
  | A memorized | 1.00 | 0.01 | — | −0.06 |

  C beats the planner on evidence in 100% of the test episodes.
- **5-fold CV (428 episodes)**:
  - planner 1.00, ≥ 0.9 from 0.44;
  - B 0.18;
  - C2 recipe 1.00, ≥ 0.9 from 0.06, evidence −12.42 vs planner −15.97.
  
  The test result is not an artifact of one split.
- **LIBERO-90 (new scenes, new instructions)**. Identification and evidence come apart:

  | scene | goals | planner final acc / ≥ 0.9 from | C2 final acc | evidence: planner vs C2 |
  |---|---|---|---|---|
  | KITCHEN_SCENE4 | 6 | 0.93 / 0.59 | 0.35 | −15.19 vs −14.48 |
  | KITCHEN_SCENE10 | 6 | 1.00 / 0.36 | 0.28 | −16.12 vs −15.40 |
  | LIVING_ROOM_SCENE2 | 4 | 1.00 / 0.20 | 0.33 | −15.71 vs −13.71 |

  - C still explains *how* people move better than the planner (higher evidence, 77–100% of episodes).
  - But C cannot tell *which* new instruction is meant: about chance, and often confidently wrong.
  - B is at uniform. The planner, given a plan per task, transfers.
  - In LIVING_ROOM_SCENE2 every replay of the butter task failed, so that goal is left out for every model.
    Tall boxes there settle by more than 1 cm in the first steps, so its plans end the grasp phase on a 2 cm lift.
- **Assistance (all 3,327 rollouts)**:
  - The oracle (told the true task) succeeds 0.82 from the initial state, against OpenVLA's published 79%.
  - Oracle success is U-shaped in the handover point: 0.75 at 10% of the demo, 0.40 at 70%, 0.95 at 90%.
    Mid-task states are hard for the policy.
  - A's inferences are always right, so A = oracle.
  - The planner reaches the oracle only from about 60% of the demo.
  - B is at chance until the human has done most of the work.
  - Calibrated commit at 0.99: planner 0.67 success with the human doing 74% of the demo (19% never confident).
  - Batch 4 (688 rollouts, job 4259573) added C1/C2. Calibrated commit at 0.9:
    - C2: 0.79 success with the human doing 12% of the demo (task right in 93%);
    - C1: 0.77 at 19% (96%);
    - planner: 0.49 at 59%.
  - C is close to the oracle at the same point (0.75–0.77 at 10–20%).
  - Raw commit at 0.9: C2 0.59, planner 0.24.
  - At fixed handovers, C2 is within 0.06 of the oracle from 40% of the demo on.

## Write-up (2026-12-14)
Report: Claude Docs "Inferring a teleoperator's intent: a goal-directed planner vs. OpenVLA"
(https://claude.ai/artifact/T5fXyvbeGqLrKJKyq1B1Eg).
- All sections are filled, with three charts: posterior, transfer and assistance.
- Finer checkpoint sweeps (`4259651`/`4259652`, scored by `4259653`/`4259654`, metrics by `cluster/eval_fine.slurm`
  job `4277550`):
  - Validation picks the earliest step again: C1 step 200, C2 step 500 (`results/{cgoal,ccot}_fine_select.txt`).
  - Test barely moves: P ≥ 0.9 from 0.043 / 0.061, evidence −12.24 / −12.34 (`results/metrics_test_fine.json`).
  - LIBERO-90 final accuracy: C1 0.43 / 0.18 / 0.05, C2 0.58 / 0.28 / 0.25 (K4 / K10 / LR2). Evidence still beats the
    planner everywhere (`results/metrics_libero90_*_fine.json`).
  - The report keeps the original checkpoints, which the assistance rollouts used. These numbers are in its
    Limitations.
- BC baseline (`src/bc.py`, 2026-12-17): a 2×256 MLP from scene state + one-hot task to OpenVLA's 256 bins, trained on
  the demos only (TensorFlow, CPU, under a minute).
  - LIBERO-Goal (`results/metrics_test_bc.json`): final 1.00, P ≥ 0.9 from 0.06, evidence −12.79, calibrated commit
    0.95 / 0.20. Seeds 1 and 2 agree.
  - LIBERO-90, trained per scene on that scene's demos (`results/metrics_libero90_*_bc.json`): final 1.00 / 1.00 / 0.85,
    sure from 0.05–0.07, evidence −12.6 to −12.8 (planner −15.2 to −16.1).
  - Takeaway: the learned models' lead over the planner comes from the demos, not the VLA. Identifying new tasks needs
    demos of them (or a plan).
  - BC was not run in the simulator or in cross-validation.
- The report is now LaTeX: `report/report.tex` + `report/figures/`, compiled elsewhere (Overleaf). It was not compiled
  here: there is no TeX installed. The Claude Doc is out of date (no BC).
  Figures: `src/figures.py --metrics results/metrics_test_bc.json --l90 "results/metrics_libero90_*_bc.json" ...`

## Overnight run, submitted 2026-12-13 ~17:00 (all on Misha; nothing needs the laptop)
Logs: `openvla_bundle/logs/<job name>_<id>.out` (fine-tunes and sims: `cs_final_project/openvla_bundle/logs/`).
- Assistance rollouts (5b): batch 1 shards 0–9 (`4238887`, `4239538_0`, shard 5 = `4239929`), batch 2 `4238950`/`4239539`,
  batch 3 (step-0 oracle) `4239460`. About 50 s per rollout. A crashed shard resubmits itself on another node (up to 3
  times; `cluster/assist.slurm`). A rollout that crashes its process is skipped on resubmission (`rollouts_<i>.jsonl.started`).
  Sweepers `4239973`–`4239975` re-run each batch after it ends and finish anything left over.
- C fine-tunes `4238819` (C1 goal) and `4238820` (C2 cotrain), then `cluster/after_finetune.slurm`: `4239971` (cgoal) and
  `4239972` (ccot). Each scores the 20 validation episodes per checkpoint → `<runs>/val_scores/`, picks the step
  (`<runs>/select.txt`, `best_step.txt`), scores test → `results/cgoal`, `results/ccot`, and the LIBERO-90 test episodes →
  `results/libero90_<scene>_{cgoal,ccot}`. `4239972` then submits the C2 recipe on CV folds 1–4 (that step count,
  `rlds_ft_fold<k>`) and scores each fold's held-out episodes → `results/ccot_fold<k>`.
- LIBERO-90 (5c), `cluster/libero90.slurm` per scene: `4239968` KITCHEN_SCENE4, `4239969` KITCHEN_SCENE10, `4239970`
  LIVING_ROOM_SCENE2: data files, premise check (in the log), B on every episode → `results/libero90_<scene>_base`,
  planner → `results/planner_libero90_<scene>.npz`.
- B on the training episodes (for CV) `4238889` → `results/openvla_base_train`.
- Next (with the user): pull results; evaluate C1/C2 (τ and λ from `val_scores/<best>`), assistance analysis + figures,
  CV evaluation, LIBERO-90 evaluation.

## Open decisions
1. ~~OpenVLA checkpoint~~ **Decided:** A + B + C (see step 4).
2. ~~Compute~~ **Decided:** the user's Yale Misha account (`gpu` partition, bf16). The local 8 GB GPU with 4-bit is the fallback.
3. The exact form of the class planner (continuous Boltzmann over directions vs. gridworld value iteration).
4. ~~Deadline~~ about 2 weeks from 2026-12-13.
