"""Second test bed: turn a re-rendered LIBERO-90 scene (src/regen_libero90.py) into the two files the pipeline uses.

  data/processed/libero90_<scene>.npz         like libero_goal.npz (planner, evaluation, premise check)
  data/processed/libero90_<scene>_frames.npz  like openvla_frames.npz (src/openvla_score.py --frames ...)
Split: 10 test demos per task (seed 0), as for LIBERO-Goal; ee_pos/obj_pos/artic come from the original teleop run.

  python src/prepare_libero90.py data/libero90/KITCHEN_SCENE4.npz
"""
import argparse
import os

import numpy as np

TEST_PER_TASK = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("regen", help="output of src/regen_libero90.py")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    r = dict(np.load(args.regen))
    scene = os.path.basename(args.regen)[:-len(".npz")]
    rng = np.random.default_rng(args.seed)
    split = np.zeros(len(r["ep_len"]), np.int8)
    for k in range(len(r["tasks"])):
        ids = np.flatnonzero(r["ep_task"] == k)
        split[rng.choice(ids, min(TEST_PER_TASK, len(ids) // 2), replace=False)] = 1
    common = dict(tasks=r["tasks"], ep_task=r["ep_task"], ep_demo=r["ep_demo"], ep_len=r["ep_len"],
                  ep_offset=r["ep_offset"], ep_split=split, action=r["action"])
    data = os.path.join(args.out_dir, f"libero90_{scene}.npz")
    np.savez_compressed(data, **common, object_names=r["object_names"], artic_names=r["artic_names"],
                        hdf5_t=r["hdf5_t"], ee_pos=r["orig_ee_pos"], obj_pos=r["obj_pos"], artic=r["artic"])
    frames = os.path.join(args.out_dir, f"libero90_{scene}_frames.npz")
    np.savez(frames, **common, jpeg=r["jpeg"], jpeg_offset=r["jpeg_offset"])
    print(f"{scene}: {len(r['ep_len'])} demos ({np.bincount(r['ep_task']).tolist()} per task), "
          f"{int(split.sum())} test; objects {list(r['object_names'])}; joints {list(r['artic_names'])}")
    print("wrote", data, "and", frames)


if __name__ == "__main__":
    main()
