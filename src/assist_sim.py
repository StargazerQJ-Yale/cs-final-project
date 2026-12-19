"""Assistance experiment, simulator side (runs on the cluster, env openvla-ft with LIBERO installed).

A job is (episode, step, instruction): restart the LIBERO simulator at the exact MuJoCo state the human's demo reached
after `step` actions, then let the OpenVLA policy finish the episode following `instruction` (the task the observer
inferred). The environment is built from the demo's TRUE task, so `success` means the human's intended task got done.
Image and action handling are OpenVLA's own LIBERO evaluation code (experiments/robot/), so the policy sees exactly
what it saw in its published evaluation: 180-degree-rotated agentview, JPEG round trip + lanczos resize to 224,
90% center crop, greedy decoding, binarized and inverted gripper.

Jobs come from src/assist.py (a JSON list). Results go to one JSON line per job; jobs finished in any .jsonl file next to --out are skipped, so a
killed run can simply be resubmitted. Shard across GPUs with --shard i --num-shards n (e.g. a Slurm array).

  python openvla_bundle/src/assist_sim.py --jobs assist_jobs.json --out results/assist/rollouts_0.jsonl --shard 0 --num-shards 8
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

MAX_STEPS = 300   # OpenVLA's LIBERO-Goal budget (longest training demo: 270 steps); counted from the handover


def load_policy(checkpoint, device):
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor
    processor = AutoProcessor.from_pretrained(checkpoint, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                                   trust_remote_code=True, attn_implementation="sdpa").to(device)
    stats = os.path.join(checkpoint, "dataset_statistics.json")
    if os.path.isfile(stats):  # our own fine-tunes keep their statistics next to the weights
        model.norm_stats = json.load(open(stats))
    key = next(k for k in ("libero_goal", "libero_goal_no_noops") if k in model.norm_stats)
    return model.eval(), processor, key


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--states", default="openvla_bundle/data/processed/sim_states.npz")
    ap.add_argument("--checkpoint", default="openvla/openvla-7b-finetuned-libero-goal")
    ap.add_argument("--openvla-root", default="openvla", help="clone of github.com/openvla/openvla")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")  # OpenVLA's image code uses TF; keep it off the GPU the policy needs
    sys.path.insert(0, os.path.abspath(args.openvla_root))
    from experiments.robot.libero.libero_utils import (get_libero_dummy_action, get_libero_env, get_libero_image,
                                                        quat2axisangle)
    from experiments.robot.openvla_utils import get_vla_action
    from experiments.robot.robot_utils import invert_gripper_action, normalize_gripper_action
    from libero.libero import benchmark
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import egl_pin

    sim = np.load(args.states)
    tasks = [str(t) for t in sim["tasks"]]
    jobs = json.load(open(args.jobs))[args.shard::args.num_shards]
    done = set()  # finished in any shard's file, so a regenerated (larger) job list can be resubmitted as is
    for path in glob.glob(os.path.join(os.path.dirname(os.path.abspath(args.out)), "*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            done.add((r["episode"], r["step"], r["instruction"]))
    started = args.out + ".started"  # a rollout begun but never written crashed the process: skip it when resubmitted
    crashed = set(tuple(json.loads(line)) for line in open(started)) - done if os.path.exists(started) else set()
    jobs = [j for j in jobs if (j["episode"], j["step"], j["instruction"]) not in done | crashed]
    jobs.sort(key=lambda j: sim["ep_task"][j["episode"]])  # one environment per true task
    print(f"shard {args.shard}/{args.num_shards}: {len(jobs)} rollouts to run, {len(done)} already done, "
          f"skipping {len(crashed)} that crashed: {sorted(crashed)}", flush=True)
    if not jobs:
        return

    egl_pin.pin()
    model, processor, unnorm_key = load_policy(args.checkpoint, args.device)
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    by_language = {suite.get_task(i).language: suite.get_task(i) for i in range(suite.n_tasks)}
    assert set(by_language) == set(tasks), "LIBERO-Goal task names differ from the dataset's"

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    env, env_task, t0 = None, None, time.time()
    with open(args.out, "a") as out:
        for n, job in enumerate(jobs):
            ep, step, instr = job["episode"], job["step"], job["instruction"]
            with open(started, "a") as f:
                f.write(json.dumps([ep, step, instr]) + "\n")
            true_task = tasks[sim["ep_task"][ep]]
            if true_task != env_task:
                if env is not None:
                    env.close()
                env, _ = get_libero_env(by_language[true_task], "openvla", resolution=256)
                env_task = true_task
            assert 0 <= step < sim["ep_len"][ep]
            env.reset()
            obs = env.set_init_state(sim["states"][sim["ep_offset"][ep] + step])
            if step == 0:  # from the initial state, let objects settle first, as OpenVLA's LIBERO evaluation does
                for _ in range(10):
                    obs, _, _, _ = env.step(get_libero_dummy_action("openvla"))
            success_at_start = bool(env.check_success())
            success, t = success_at_start, 0
            while not success and t < MAX_STEPS:
                img = get_libero_image(obs, 224)
                observation = {"full_image": img,
                               "state": np.concatenate((obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]),
                                                        obs["robot0_gripper_qpos"]))}
                action = get_vla_action(model, processor, args.checkpoint, observation, instr, unnorm_key,
                                        center_crop=True)
                action = invert_gripper_action(normalize_gripper_action(action, binarize=True))
                obs, _, success, _ = env.step(action.tolist())
                t += 1
            rec = dict(episode=int(ep), step=int(step), instruction=instr, true_task=true_task, success=bool(success),
                       success_at_start=success_at_start, robot_steps=t)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"[{n + 1}/{len(jobs)}] ep {ep} step {step} '{instr}' (true '{true_task}'): "
                  f"{'success' if success else 'fail'} after {t} steps; {(time.time() - t0) / (n + 1):.0f} s/rollout",
                  flush=True)
    env.close()


if __name__ == "__main__":
    main()
