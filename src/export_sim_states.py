"""MuJoCo states of the original teleoperation runs at every kept step, for restarting the LIBERO simulator there.

Output data/processed/sim_states.npz: `states` (N x 79, [time, qpos, qvel]) aligned with the steps of
libero_goal.npz, plus the episode table needed on the cluster (no images, about 30 MB).
"""
import argparse
import os

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/libero_goal.npz")
    ap.add_argument("--hdf5", default="data/libero_goal_hdf5/libero_goal")
    ap.add_argument("--out", default="data/processed/sim_states.npz")
    args = ap.parse_args()

    d = np.load(args.data)
    tasks = [str(t) for t in d["tasks"]]
    states, files = [], {}
    for i, (o, n) in enumerate(zip(d["ep_offset"], d["ep_len"])):
        path = os.path.join(args.hdf5, tasks[d["ep_task"][i]].replace(" ", "_") + "_demo.hdf5")
        f = files.setdefault(path, h5py.File(path, "r"))
        g = f["data"][f"demo_{d['ep_demo'][i]}"]
        t = d["hdf5_t"][o:o + n]
        assert np.allclose(g["actions"][()][t], d["action"][o:o + n], atol=1e-5), f"episode {i}: actions differ"
        states.append(g["states"][()][t])
    for f in files.values():
        f.close()
    states = np.concatenate(states)
    assert states.shape == (len(d["action"]), 79), states.shape
    np.savez_compressed(args.out, states=states, tasks=d["tasks"], ep_task=d["ep_task"], ep_demo=d["ep_demo"],
                        ep_len=d["ep_len"], ep_offset=d["ep_offset"], ep_split=d["ep_split"], action=d["action"])
    print("wrote", args.out, states.shape, f"{os.path.getsize(args.out) / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
