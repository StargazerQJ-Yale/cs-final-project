"""5-fold cross-validation over the 428 LIBERO-Goal episodes, stratified by task.

Fold 0 is the fixed test split (ep_split == 1, 10 episodes per task), so every result on that split is fold 0.
The other episodes of each task are dealt round-robin, in a seeded random order, into folds 1..4.
"""
import numpy as np

N_FOLDS = 5


def cv_folds(d, seed=2):
    fold = np.zeros(len(d["ep_len"]), int)
    rng = np.random.default_rng(seed)
    for k in np.unique(d["ep_task"]):
        rest = rng.permutation(np.flatnonzero((d["ep_task"] == k) & (d["ep_split"] == 0)))
        fold[rest] = 1 + np.arange(len(rest)) % (N_FOLDS - 1)
    return fold


def fold_split(d, k):
    """ep_split for fold k: 1 = held out (test), 0 = train."""
    return (cv_folds(d) == k).astype(np.int8)
