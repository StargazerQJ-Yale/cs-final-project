"""Second test bed: re-render chosen LIBERO-90 scenes the way OpenVLA made its LIBERO training data.

Same replay as OpenVLA's experiments/robot/libero/regenerate_libero_dataset.py: start from the demo's first state,
10 settling steps, drop no-op actions (their rule), keep only replays that succeed, 256 px agentview images. Images are
rotated 180 degrees and JPEG-encoded, as in OpenVLA's RLDS conversion, so src/openvla_score.py can read them like the
LIBERO-Goal frames. The original run's MuJoCo states, object positions (free joints) and articulated joints at the
kept steps are saved too (for the planner), as in data/processed/libero_goal.npz.

Runs on the cluster (LIBERO simulator, EGL rendering):
  python openvla_bundle/src/regen_libero90.py --raw <dir of libero_90 *_demo.hdf5> --scene KITCHEN_SCENE4 --out <npz>
"""
import argparse
import glob
import io
import os
import sys
import xml.etree.ElementTree as ET

import h5py
import numpy as np
from PIL import Image


def is_noop(action, prev_action=None, threshold=1e-4):  # OpenVLA's rule
    if prev_action is None:
        return np.linalg.norm(action[:-1]) < threshold
    return np.linalg.norm(action[:-1]) < threshold and action[-1] == prev_action[-1]


def scene_joints(model_xml):
    """Free-joint objects and the scene's articulated joints (drawers, knobs...), excluding the robot's own."""
    objs, artic = [], []
    for j in ET.fromstring(model_xml).find("worldbody").iter():
        if j.tag not in ("joint", "freejoint"):
            continue
        name, kind = j.get("name"), "free" if j.tag == "freejoint" else j.get("type", "hinge")
        if kind == "free":
            objs.append(name)
        elif not name.startswith(("robot0_", "gripper0_", "mount0_")):
            artic.append(name)
    return sorted(objs), sorted(artic)


def jpeg(img):
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(img[::-1, ::-1])).save(buf, format="JPEG", quality=95)
    return np.frombuffer(buf.getvalue(), np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--scene", required=True, help="e.g. KITCHEN_SCENE4 (all LIBERO-90 tasks of that scene)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--openvla-root", default="openvla")
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.openvla_root))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from prepare_data import qpos_index
    import egl_pin
    egl_pin.pin()
    from experiments.robot.libero.libero_utils import get_libero_dummy_action, get_libero_env
    from libero.libero import benchmark

    suite = benchmark.get_benchmark_dict()["libero_90"]()
    tasks = sorted((suite.get_task(i) for i in range(suite.n_tasks) if suite.get_task(i).name.startswith(args.scene + "_")),
                   key=lambda t: t.language)
    files = {os.path.basename(p)[:-len("_demo.hdf5")]: p for p in glob.glob(os.path.join(args.raw, "*_demo.hdf5"))}
    assert tasks and all(t.name in files for t in tasks), f"missing raw files for {args.scene}"
    print(args.scene, [t.language for t in tasks], flush=True)

    ep = dict(task=[], demo=[], len=[])
    steps = dict(action=[], hdf5_t=[], orig_state=[], orig_ee_pos=[], obj_pos=[], artic=[], jpeg=[])
    names = None
    n_fail = 0
    for k, task in enumerate(tasks):
        env, _ = get_libero_env(task, "openvla", resolution=256)
        with h5py.File(files[task.name], "r") as f:
            for name in sorted(f["data"], key=lambda s: int(s.split("_")[1])):
                g = f["data"][name]
                acts, states, ee = g["actions"][()], g["states"][()], g["obs/ee_pos"][()]
                idx, nq, nv = qpos_index(g.attrs["model_file"])
                assert states.shape[1] == 1 + nq + nv, f"{task.name} {name}: states are not [time, qpos, qvel]"
                objs, arts = scene_joints(g.attrs["model_file"])
                if names is None:
                    names = (objs, arts)
                assert names == (objs, arts), "scene joints differ between demos"
                qpos = states[:, 1:1 + nq]
                env.reset()
                obs = env.set_init_state(states[0])
                for _ in range(10):
                    obs, _, done, _ = env.step(get_libero_dummy_action("openvla"))
                kept, imgs, prev, done = [], [], None, False
                for t, a in enumerate(acts):
                    if is_noop(a, prev):
                        continue
                    kept.append(t)
                    imgs.append(jpeg(obs["agentview_image"]))
                    prev = a
                    obs, _, done, _ = env.step(a.tolist())
                if not done:
                    n_fail += 1
                    continue
                kept = np.array(kept)
                ep["task"].append(k)
                ep["demo"].append(int(name.split("_")[1]))
                ep["len"].append(len(kept))
                steps["action"].append(acts[kept].astype(np.float32))
                steps["hdf5_t"].append(kept)
                steps["orig_state"].append(states[kept])
                steps["orig_ee_pos"].append(ee[kept].astype(np.float32))
                steps["obj_pos"].append(np.stack([qpos[kept, idx[o]:idx[o] + 3] for o in objs], 1).astype(np.float32))
                steps["artic"].append(qpos[kept][:, [idx[j] for j in arts]].astype(np.float32))  # (T, 0) if none
                steps["jpeg"] += imgs
        env.close()
        print(f"task {k} '{task.language}': {sum(np.array(ep['task']) == k)} demos kept so far {len(ep['task'])}, "
              f"failed replays {n_fail}", flush=True)

    lens = np.array(ep["len"])
    sizes = np.array([len(j) for j in steps["jpeg"]])
    np.savez(args.out, tasks=np.array([t.language for t in tasks]), task_names=np.array([t.name for t in tasks]),
             ep_task=np.array(ep["task"]), ep_demo=np.array(ep["demo"]), ep_len=lens,
             ep_offset=np.concatenate([[0], np.cumsum(lens)[:-1]]),
             action=np.concatenate(steps["action"]), hdf5_t=np.concatenate(steps["hdf5_t"]),
             orig_state=np.concatenate(steps["orig_state"]), orig_ee_pos=np.concatenate(steps["orig_ee_pos"]),
             object_names=np.array(names[0]), artic_names=np.array(names[1]),
             obj_pos=np.concatenate(steps["obj_pos"]), artic=np.concatenate(steps["artic"]),
             jpeg=np.concatenate(steps["jpeg"]), jpeg_offset=np.concatenate([[0], np.cumsum(sizes)]))
    print(f"wrote {args.out}: {len(lens)} demos, {lens.sum()} steps, {n_fail} failed replays dropped")


if __name__ == "__main__":
    main()
