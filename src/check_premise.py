"""Step 1 check: is the task readable from the first frame's scene state?

Leave-one-out nearest-centroid and 1-NN classifiers on standardized scene features
(object positions, drawer/knob joints, end-effector position). Chance is about 1/10.
Positive control: the same classifiers on the last step, where the task is done and should be obvious.
"""
import sys

import numpy as np


def features(d, which):
    i = d["ep_offset"] + (0 if which == "first" else d["ep_len"] - 1)
    return np.concatenate([d["obj_pos"][i].reshape(len(i), -1), d["artic"][i], d["ee_pos"][i]], 1)


def loo_accuracy(X, y):
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    D = ((X[:, None] - X[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    nn = (y[D.argmin(1)] == y).mean()
    hits = 0
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        cents = np.stack([X[m & (y == k)].mean(0) for k in range(y.max() + 1)])
        hits += ((cents - X[i]) ** 2).sum(1).argmin() == y[i]
    return nn, hits / len(y)


def main(path):
    d = np.load(path)
    y = d["ep_task"]
    print(f"chance (majority class): {np.bincount(y).max() / len(y):.3f}")
    for which in ("first", "last"):
        nn, nc = loo_accuracy(features(d, which), y)
        print(f"{which:5s} step: 1-NN acc {nn:.3f}   nearest-centroid acc {nc:.3f}")

    i0 = d["ep_offset"]
    print("\nfirst-step object positions, mean (std) in cm, per task:")
    for k, name in enumerate(d["tasks"]):
        P = d["obj_pos"][i0[y == k]] * 100
        cells = "  ".join(f"{o.split('_')[0][:5]:5s}" + " ".join(f"{m:6.1f}({s:.1f})" for m, s in zip(P[:, j].mean(0), P[:, j].std(0)))
                          for j, o in enumerate(d["object_names"]))
        print(f"  {k}: {cells}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/processed/libero_goal.npz")
