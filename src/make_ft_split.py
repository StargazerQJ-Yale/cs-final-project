"""Option C prep: a train-only copy of OpenVLA's LIBERO-Goal RLDS, for fine-tuning OpenVLA ourselves.

From the 328 training episodes, 2 per task are held out as a validation set (used only to pick the checkpoint);
the other 308 go into the fine-tuning set. The 100 test episodes are never seen. Records are copied byte-for-byte
from the original TFRecord shards; only the shard bookkeeping in dataset_info.json changes.

Output: data/rlds_ft/libero_goal_no_noops/1.0.0/  and  data/processed/ft_split.json

With --fold k (cross-validation, src/folds.py): every episode outside fold k, and no validation set (the checkpoint
step is fixed from the fold-0 run), e.g.
  python src/make_ft_split.py --fold 1 --out data/rlds_ft_fold1/libero_goal_no_noops/1.0.0 --split-out data/processed/ft_split_fold1.json
"""
import argparse
import glob
import json
import os
import shutil

import numpy as np

VAL_PER_TASK = 2
N_SHARDS = 8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rlds", default="data/libero_goal_rlds/libero_goal_no_noops/1.0.0")
    ap.add_argument("--data", default="data/processed/libero_goal.npz")
    ap.add_argument("--out", default="data/rlds_ft/libero_goal_no_noops/1.0.0")
    ap.add_argument("--split-out", default="data/processed/ft_split.json")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--fold", type=int, help="cross-validation fold to leave out (src/folds.py); no validation set")
    args = ap.parse_args()

    import tensorflow as tf
    import tensorflow_datasets as tfds
    tf.config.set_visible_devices([], "GPU")

    d = dict(np.load(args.data))
    val = []
    if args.fold is not None:
        from folds import fold_split
        d["ep_split"] = fold_split(d, args.fold)
    else:
        rng = np.random.default_rng(args.seed)
        for k in range(len(d["tasks"])):
            ids = np.flatnonzero((d["ep_task"] == k) & (d["ep_split"] == 0))
            val += sorted(int(i) for i in rng.choice(ids, VAL_PER_TASK, replace=False))
    train_ft = [int(i) for i in np.flatnonzero(d["ep_split"] == 0) if i not in val]

    # Raw shard order differs from tfds' (interleaved) episode order, so match records to episodes by their
    # action sequence, which is unique per episode (checked in prepare_data.py)
    ep_by_actions = {d["action"][o:o + n].astype(np.float32).tobytes(): i
                     for i, (o, n) in enumerate(zip(d["ep_offset"], d["ep_len"]))}
    assert len(ep_by_actions) == len(d["ep_len"])
    info = json.load(open(os.path.join(args.rlds, "dataset_info.json")))
    shards = sorted(glob.glob(os.path.join(args.rlds, "*.tfrecord-*")))
    assert len(shards) == len(info["splits"][0]["shardLengths"])
    keep, records, seen = set(train_ft), [], set()
    for path in shards:
        for rec in tf.data.TFRecordDataset(path):
            raw = rec.numpy()
            act = np.array(tf.train.Example.FromString(raw).features.feature["steps/action"].float_list.value,
                           np.float32).reshape(-1, 7)
            i = ep_by_actions[act.tobytes()]
            seen.add(i)
            if i in keep:
                records.append((i, raw))
    assert seen == set(range(len(d["ep_len"]))), "some episodes were not found in the raw shards"
    assert sorted(i for i, _ in records) == sorted(train_ft)

    os.makedirs(args.out, exist_ok=True)
    lengths, nbytes = [], 0
    for s, idx in enumerate(np.array_split(np.arange(len(records)), N_SHARDS)):
        name = f"libero_goal-train.tfrecord-{s:05d}-of-{N_SHARDS:05d}"
        with tf.io.TFRecordWriter(os.path.join(args.out, name)) as w:
            for j in idx:
                w.write(records[j][1])
                nbytes += len(records[j][1])
        lengths.append(str(len(idx)))
    info["splits"][0]["shardLengths"], info["splits"][0]["numBytes"] = lengths, str(nbytes)
    with open(os.path.join(args.out, "dataset_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    shutil.copy(os.path.join(args.rlds, "features.json"), args.out)

    n = sum(1 for _ in tfds.builder_from_directory(args.out).as_dataset(split="train"))
    assert n == len(train_ft), (n, len(train_ft))
    with open(args.split_out, "w") as f:
        json.dump({"seed": args.seed, "fold": args.fold, "val": val, "train_ft": train_ft}, f)
    print(f"wrote {args.out}: {n} episodes ({nbytes / 1e6:.0f} MB); validation episodes: {len(val)}; "
          f"test episodes excluded: {int((d['ep_split'] == 1).sum())}")


if __name__ == "__main__":
    main()
