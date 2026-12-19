"""Pick a fine-tune checkpoint on the validation episodes (never the test split).

Criterion: mean log-likelihood per step of the human's actions under the true instruction, after fitting the
temperature tau on the same episodes (an over-fitted checkpoint is over-confident; tau makes the comparison about
how well the model ranks actions rather than how sharp it is). Also reports the task posterior's final accuracy.

  python src/select_ckpt.py results/cgoal_val      # holds one sub-folder of openvla_score.py outputs per step
"""
import argparse
import os

import numpy as np

from evaluate import fit_tau, posterior, vla_files, vla_logp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("val_dir", help="folder with one scored sub-folder per checkpoint step")
    ap.add_argument("--data", default="data/processed/libero_goal.npz")
    args = ap.parse_args()
    d = np.load(args.data)
    task = d["ep_task"]
    rows = []
    for step in sorted(os.listdir(args.val_dir), key=lambda s: int(s) if s.isdigit() else -1):
        sub = os.path.join(args.val_dir, step)
        files = vla_files(sub)
        eps = [i for i in files if d["ep_split"][i] != 1]
        if not step.isdigit() or not eps:
            continue
        tau, n, ll1, llt = fit_tau(sub, eps, task)
        acc = np.mean([posterior(vla_logp(files[i], tau).sum(-1))[-1].argmax() == task[i] for i in eps])
        rows.append((int(step), n, tau, ll1, llt, acc))
    print(f"{'step':>6s} {'eps':>4s} {'tau':>6s} {'ll@tau=1':>9s} {'ll@tau':>8s} {'final acc':>9s}")
    for r in rows:
        print(f"{r[0]:6d} {r[1]:4d} {r[2]:6.2f} {r[3]:9.3f} {r[4]:8.3f} {r[5]:9.2f}")
    best = max(rows, key=lambda r: r[4])
    print(f"best checkpoint: step {best[0]} (tau-fitted true-task log-lik {best[4]:.3f} nats/step)")


if __name__ == "__main__":
    main()
