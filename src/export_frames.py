"""Step 4 prep: pack what OpenVLA scoring needs into one portable file (no TensorFlow needed to read it).

Output: data/processed/openvla_frames.npz, in the same episode order as libero_goal.npz:
  tasks, ep_task, ep_split, ep_len, ep_offset, action (raw LIBERO actions, steps x 7),
  jpeg (all main-camera 256x256 JPEGs from the RLDS release, byte-for-byte, concatenated), jpeg_offset (steps + 1)
"""
import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlds", default="data/libero_goal_rlds/libero_goal_no_noops/1.0.0")
    ap.add_argument("--data", default="data/processed/libero_goal.npz")
    ap.add_argument("--out", default="data/processed/openvla_frames.npz")
    args = ap.parse_args()

    import tensorflow as tf
    import tensorflow_datasets as tfds
    tf.config.set_visible_devices([], "GPU")

    d = np.load(args.data)
    skip = {"steps": {"observation": {"image": tfds.decode.SkipDecoding(), "wrist_image": tfds.decode.SkipDecoding()}}}
    ds = tfds.builder_from_directory(args.rlds).as_dataset(split="train", shuffle_files=False, decoders=skip)
    by_index = {}
    for i, ep in enumerate(tfds.as_numpy(ds)):
        st = list(ep["steps"])
        by_index[i] = ([x["observation"]["image"] for x in st], np.stack([x["action"] for x in st]))

    jpegs, actions = [], []
    for i, n in zip(d["ep_rlds_index"], d["ep_len"]):
        imgs, act = by_index[int(i)]
        assert len(imgs) == n == len(act), f"RLDS episode {i}: length mismatch"
        jpegs += imgs
        actions.append(act)
    actions = np.concatenate(actions)
    assert np.array_equal(actions, d["action"]), "episode order differs from libero_goal.npz"

    lens = np.array([len(j) for j in jpegs])
    np.savez(args.out, tasks=d["tasks"], ep_task=d["ep_task"], ep_split=d["ep_split"], ep_len=d["ep_len"],
             ep_offset=d["ep_offset"], action=actions,
             jpeg=np.frombuffer(b"".join(jpegs), np.uint8), jpeg_offset=np.concatenate([[0], np.cumsum(lens)]))
    print(f"wrote {args.out}: {len(jpegs)} frames, {lens.sum() / 1e6:.0f} MB of JPEG")


if __name__ == "__main__":
    main()
