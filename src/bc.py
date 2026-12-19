"""Baseline: goal-conditioned behaviour cloning (BC) trained only on the human demos.

A small MLP maps the scene state and a one-hot task id to a distribution over each of the 7 action dimensions, in
OpenVLA's 256 bins (same tokenization as src/openvla_score.py), trained with cross-entropy on the training demos.
It sees what the planner sees (end-effector, object and joint positions), no images and no past actions.

Its outputs are written in openvla_score.py's format (ep_XXX.npz with act_logits (T, G, 7, 256) and tokens), so
src/evaluate.py scores it like an OpenVLA checkpoint:
    python src/bc.py --data data/processed/libero_goal.npz --stats results/cgoal/meta.json \
        --val-from results/cgoal_val --out results/bc                       # writes results/bc and results/bc_val
    python src/evaluate.py --vla bc=results/bc --tau-from bc=results/bc_val ...
Validation episodes (early stopping, temperature) are taken from --val-from, else 2 per task from the training split.
"""
import argparse
import glob
import json
import os

import numpy as np

from openvla_score import ACT_LO, N_BINS, action_tokens


def features(d):
    ee, obj = d["ee_pos"], d["obj_pos"]
    n = len(ee)
    return np.concatenate([ee, obj.reshape(n, -1), (obj - ee[:, None]).reshape(n, -1), d["artic"].reshape(n, -1)],
                          1).astype(np.float32)


def episode_ids(dirname):
    return sorted(int(os.path.basename(p)[3:6]) for p in glob.glob(os.path.join(dirname, "ep_*.npz")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/processed/libero_goal.npz")
    ap.add_argument("--stats", required=True, help="meta.json of an OpenVLA score dir: its norm_stats tokenize actions")
    ap.add_argument("--val-from", help="score dir whose episodes are the validation set")
    ap.add_argument("--out", required=True, help="test-split scores; validation scores go to <out>_val")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = dict(np.load(args.data))
    stats = json.load(open(args.stats))["norm_stats"]
    G, offs, lens = len(d["tasks"]), d["ep_offset"], d["ep_len"]
    labels = action_tokens(d["action"], stats) - ACT_LO                      # (N, 7) bin index 0..255
    ref = glob.glob(os.path.join(os.path.dirname(args.stats), "ep_*.npz"))
    if ref:  # same tokens as the OpenVLA scores
        i = int(os.path.basename(ref[0])[3:6])
        assert (np.load(ref[0])["tokens"] == labels[offs[i]:offs[i] + lens[i]] + ACT_LO).all(), "tokenization differs"

    nontest = np.flatnonzero(d["ep_split"] == 0)
    if args.val_from:
        val = episode_ids(args.val_from)
    else:
        rng = np.random.default_rng(args.seed)
        val = sorted(int(e) for k in np.unique(d["ep_task"][nontest])
                     for e in rng.choice(nontest[d["ep_task"][nontest] == k], 2, replace=False))
    train = np.setdiff1d(nontest, val)
    ep_of_step = np.repeat(np.arange(len(lens)), lens)
    goal = np.repeat(d["ep_task"], lens)
    X = features(d)
    tr, va = np.isin(ep_of_step, train), np.isin(ep_of_step, val)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6

    def inp(x, g):
        return np.concatenate([(x - mu) / sd, np.eye(G, dtype=np.float32)[g]], 1)

    import tensorflow as tf
    tf.keras.utils.set_random_seed(args.seed)
    L = tf.keras.layers
    model = tf.keras.Sequential([L.Input((X.shape[1] + G,)), L.Dense(args.hidden, activation="relu"),
                                 L.Dense(args.hidden, activation="relu"), L.Dense(7 * N_BINS), L.Reshape((7, N_BINS))])
    model.compile(tf.keras.optimizers.Adam(1e-3), tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    hist = model.fit(inp(X[tr], goal[tr]), labels[tr], validation_data=(inp(X[va], goal[va]), labels[va]),
                     epochs=args.epochs, batch_size=256, verbose=2,
                     callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])
    best = int(np.argmin(hist.history["val_loss"]))
    print(f"{len(train)} training / {len(val)} validation episodes; best epoch {best + 1}: "
          f"validation {7 * hist.history['val_loss'][best]:.3f} nats per action (true task)")

    for out, eps in ((args.out, np.flatnonzero(d["ep_split"] == 1)), (args.out + "_val", val)):
        os.makedirs(out, exist_ok=True)
        for i in eps:
            s, T = slice(offs[i], offs[i] + lens[i]), int(lens[i])
            x = inp(np.repeat(X[s], G, 0), np.tile(np.arange(G), T))
            logits = model(x, training=False).numpy().reshape(T, G, 7, N_BINS)
            np.savez(os.path.join(out, f"ep_{i:03d}.npz"), act_logits=logits.astype(np.float16),
                     tokens=labels[s] + ACT_LO, task=np.int32(d["ep_task"][i]))
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(dict(model="bc", data=args.data, stats_from=args.stats, tasks=list(map(str, d["tasks"])),
                           norm_stats=stats, train_episodes=len(train), val_episodes=[int(v) for v in val],
                           best_epoch=best + 1, hidden=args.hidden, seed=args.seed), f, indent=1)
        print(f"wrote {len(eps)} episodes -> {out}")


if __name__ == "__main__":
    main()
