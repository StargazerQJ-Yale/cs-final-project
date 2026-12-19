"""Step 1: build one aligned dataset from LIBERO-Goal.

Joins the OpenVLA RLDS release (256px images, no-ops removed, failed replays dropped) with the
original HDF5 demos (MuJoCo sim states), matching each RLDS episode to its HDF5 demo by action sequence.

Output: data/processed/libero_goal.npz
  per episode: ep_task, ep_demo, ep_rlds_index, ep_offset, ep_len, ep_split (0 train / 1 test)
  per step:    action (7), state (8: eef pos, axis-angle, finger qpos; from the RLDS replay, matches its images),
               hdf5_t, ee_pos (3; original teleop run, what the operator actually saw),
               obj_pos (4 objects x 3), artic (3 drawers + stove knob); obj_pos/artic are from the original run
"""
import argparse
import collections
import glob
import os
import xml.etree.ElementTree as ET

import h5py
import numpy as np

OBJECTS = ["akita_black_bowl_1", "cream_cheese_1", "wine_bottle_1", "plate_1"]
ARTICS = ["wooden_cabinet_1_top_level", "wooden_cabinet_1_middle_level",
          "wooden_cabinet_1_bottom_level", "flat_stove_1_button"]
TEST_PER_TASK = 10


def qpos_index(model_xml):
    """Joint name -> start index in qpos, in MuJoCo's depth-first body order; also returns nq, nv."""
    nq_of = {"free": 7, "ball": 4, "slide": 1, "hinge": 1}
    nv_of = {"free": 6, "ball": 3, "slide": 1, "hinge": 1}
    idx, nq, nv = {}, 0, 0

    def walk(body):
        nonlocal nq, nv
        for ch in body:
            if ch.tag in ("joint", "freejoint"):
                jt = "free" if ch.tag == "freejoint" else ch.get("type", "hinge")
                idx[ch.get("name")] = nq
                nq += nq_of[jt]
                nv += nv_of[jt]
        for ch in body:
            if ch.tag == "body":
                walk(ch)

    walk(ET.fromstring(model_xml).find("worldbody"))
    return idx, nq, nv


def keep_mask(actions, thr=1e-4):
    """OpenVLA's no-op rule: drop a step if it neither moves nor changes the gripper vs. the last kept step."""
    keep, prev = np.zeros(len(actions), bool), None
    for t, a in enumerate(actions):
        noop = np.linalg.norm(a[:-1]) < thr and (prev is None or a[-1] == prev[-1])
        keep[t] = not noop
        if not noop:
            prev = a
    return keep


def load_hdf5(hdf5_dir):
    """task file stem -> list of (demo id, kept step indices, kept actions, obj_pos, artic, ee_pos)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(hdf5_dir, "*_demo.hdf5"))):
        demos = []
        with h5py.File(path, "r") as f:
            for name in sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1])):
                g = f["data"][name]
                idx, nq, nv = qpos_index(g.attrs["model_file"])
                states = g["states"][()]
                assert states.shape[1] == 1 + nq + nv, f"{path} {name}: states are not [time, qpos, qvel]"
                qpos = states[:, 1:1 + nq]
                acts = g["actions"][()]
                kept = np.flatnonzero(keep_mask(acts))
                obj = np.stack([qpos[:, idx[o + "_joint0"]:idx[o + "_joint0"] + 3] for o in OBJECTS], 1)
                art = np.stack([qpos[:, idx[j]] for j in ARTICS], 1)
                demos.append((int(name.split("_")[1]), kept, acts[kept], obj[kept], art[kept], g["obs/ee_pos"][()][kept]))
        out[os.path.basename(path)[:-len(".hdf5")]] = demos
    return out


def load_rlds(rlds_dir):
    import tensorflow as tf
    import tensorflow_datasets as tfds
    tf.config.set_visible_devices([], "GPU")
    skip = {"steps": {"observation": {"image": tfds.decode.SkipDecoding(), "wrist_image": tfds.decode.SkipDecoding()}}}
    ds = tfds.builder_from_directory(rlds_dir).as_dataset(split="train", shuffle_files=False, decoders=skip)
    for i, ep in enumerate(tfds.as_numpy(ds)):
        st = list(ep["steps"])
        yield dict(index=i,
                   instr=st[0]["language_instruction"].decode(),
                   stem=os.path.basename(ep["episode_metadata"]["file_path"].decode())[:-len(".hdf5")],
                   action=np.stack([x["action"] for x in st]),
                   state=np.stack([x["observation"]["state"] for x in st]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlds", default="data/libero_goal_rlds/libero_goal_no_noops/1.0.0")
    ap.add_argument("--hdf5", default="data/libero_goal_hdf5/libero_goal")
    ap.add_argument("--out", default="data/processed/libero_goal.npz")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    hdf5 = load_hdf5(args.hdf5)
    eps, used, drift = [], set(), []
    for r in load_rlds(args.rlds):
        cands = [d for d in hdf5[r["stem"]]
                 if len(d[2]) == len(r["action"]) and np.allclose(d[2], r["action"], atol=1e-5)]
        if len(cands) != 1:
            raise RuntimeError(f"RLDS episode {r['index']} ({r['stem']}) matched {len(cands)} HDF5 demos")
        demo, kept, _, obj, art, ee = cands[0]
        assert (r["stem"], demo) not in used, "two RLDS episodes matched the same demo"
        used.add((r["stem"], demo))
        drift.append(np.linalg.norm(r["state"][:, :3] - ee, axis=1).max())
        eps.append(dict(r, demo=demo, hdf5_t=kept, obj_pos=obj, artic=art, ee_pos=ee))

    tasks = sorted({e["instr"] for e in eps})
    rng = np.random.default_rng(args.seed)
    split = np.zeros(len(eps), np.int8)
    for k in range(len(tasks)):
        ids = [i for i, e in enumerate(eps) if e["instr"] == tasks[k]]
        split[rng.choice(ids, TEST_PER_TASK, replace=False)] = 1

    lens = np.array([len(e["action"]) for e in eps])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(
        args.out,
        tasks=np.array(tasks), object_names=np.array(OBJECTS), artic_names=np.array(ARTICS),
        ep_task=np.array([tasks.index(e["instr"]) for e in eps]), ep_demo=np.array([e["demo"] for e in eps]),
        ep_rlds_index=np.array([e["index"] for e in eps]), ep_len=lens,
        ep_offset=np.concatenate([[0], np.cumsum(lens)[:-1]]), ep_split=split,
        action=np.concatenate([e["action"] for e in eps]), state=np.concatenate([e["state"] for e in eps]),
        hdf5_t=np.concatenate([e["hdf5_t"] for e in eps]),
        ee_pos=np.concatenate([e["ee_pos"] for e in eps]).astype(np.float32),
        obj_pos=np.concatenate([e["obj_pos"] for e in eps]).astype(np.float32),
        artic=np.concatenate([e["artic"] for e in eps]).astype(np.float32))

    drift = np.array(drift) * 100
    print(f"matched {len(eps)} RLDS episodes 1:1 to HDF5 demos; {lens.sum()} steps")
    print(f"replay drift of EEF (RLDS vs HDF5), max per episode in cm: median {np.median(drift):.2f}, 95% {np.percentile(drift, 95):.2f}, max {drift.max():.2f}")
    c = collections.Counter((tasks[t], s) for t, s in zip([tasks.index(e["instr"]) for e in eps], split))
    for k, name in enumerate(tasks):
        print(f"  task {k}: train {c[(name, 0)]:2d} test {c[(name, 1)]:2d}  {name}")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
