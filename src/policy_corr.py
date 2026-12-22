"""Does a fine-tuned OpenVLA that infers goals well also execute tasks well?

Task success: each checkpoint runs as the policy (src/assist_sim.py) from the initial state of each of the 100 test
demos, with the true instruction: OpenVLA's standard LIBERO evaluation. Goal inference: the same checkpoint's
temperature-fitted scores of those demos (src/evaluate.py -> results/metrics_policy.json). Compared across checkpoints
(C1 and C2 at several training steps) and across the 10 tasks (pooled over checkpoints).

  python src/policy_corr.py --metrics results/metrics_policy.json --rollouts results/policy_eval --out figures
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

from figures import INK, MODELS, MUTED, WIDTH, save, setup, title

import matplotlib.pyplot as plt  # noqa: E402  (figures sets the Agg backend)

CKPTS = ["c1_200", "c1_1000", "c1_3000", "c1_6000", "c1_10000", "c2_500", "c2_3000", "c2_9000"]
SHORT = {"open the middle drawer of the cabinet": "open drawer", "open the top drawer and put the bowl inside":
         "bowl in drawer", "push the plate to the front of the stove": "push plate", "put the bowl on the plate":
         "bowl on plate", "put the bowl on the stove": "bowl on stove", "put the bowl on top of the cabinet":
         "bowl on cabinet", "put the cream cheese in the bowl": "cheese in bowl", "put the wine bottle on the rack":
         "wine on rack", "put the wine bottle on top of the cabinet": "wine on cabinet", "turn on the stove": "stove on"}


# label offsets (points, horizontal alignment) that keep the point labels apart; default: up and to the right
NUDGE = {"id_cal": {"c1_200": (-5, -3, "right"), "c1_3000": (3, -10, "left"), "c1_6000": (0, 5, "center"),
                    "c2_9000": (4, -3, "left")},
         "loglik": {"c1_1000": (3, -9, "left"), "c2_500": (0, 5, "center"), "c1_3000": (0, 5, "center"),
                    "c2_9000": (4, -3, "left")},
         "task": {"bowl on plate": (0, 5, "center"), "bowl on stove": (4, -9, "left"),
                  "bowl in drawer": (4, -9, "left")}}
LEADER = {"wine on cabinet": (0.235, 0.345)}  # no room next to the point: label in data coordinates, with a line


def step_label(name):
    s = int(name.split("_")[1])
    return f"{s // 1000}k" if s >= 1000 else str(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/metrics_policy.json")
    ap.add_argument("--rollouts", default="results/policy_eval", help="one sub-folder of rollouts_*.jsonl per checkpoint")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    met = json.load(open(args.metrics))
    eps, tasks = met["episodes"], met["tasks"]
    rows, per_task = [], {t: {"succ": [], "id": []} for t in tasks}
    for name in CKPTS:
        res = {}
        for f in glob.glob(os.path.join(args.rollouts, name, "rollouts_*.jsonl")):
            for line in open(f):
                r = json.loads(line)
                res[r["episode"]] = r
        m = met["models"][f"{name}_taufit"]
        cal = np.nan_to_num(np.array(m["calibrated"]["id0.9"]["per_episode_frac"], float), nan=1.0)
        done = [i for i, e in enumerate(eps) if e in res]
        succ = np.array([res[eps[i]]["success"] for i in done], float)
        for i, s in zip(done, succ):
            per_task[res[eps[i]]["true_task"]]["succ"].append(s)
            per_task[res[eps[i]]["true_task"]]["id"].append(cal[i])
        rows.append(dict(name=name, n=len(done), success=succ.mean(), id_cal=cal.mean(),
                         id_raw=m["id0.9"]["mean_frac_never1"], final_acc=m["final_acc"],
                         loglik=m["evidence"]["translation"]["vla_true_task_per_step"], tau=m["tau"]))

    print(f"{'checkpoint':<10} {'n':>4} {'success':>8} {'id@0.9 cal':>11} {'id@0.9 raw':>11} {'final acc':>10} "
          f"{'ll/step':>8} {'tau':>6}")
    for r in rows:
        print(f"{r['name']:<10} {r['n']:>4} {r['success']:>8.2f} {r['id_cal']:>11.3f} {r['id_raw']:>11.3f} "
              f"{r['final_acc']:>10.2f} {r['loglik']:>8.2f} {r['tau']:>6.2f}")
    succ = [r["success"] for r in rows]
    corr = {}
    for k in ["id_cal", "id_raw", "loglik"]:
        rho, p = spearmanr(succ, [r[k] for r in rows])
        corr[k] = dict(rho=float(rho), p=float(p))
        print(f"across checkpoints: Spearman(success, {k}) = {rho:+.2f} (p = {p:.2f}, n = {len(rows)})")
    ts = {t: (np.mean(v["succ"]), np.mean(v["id"])) for t, v in per_task.items() if v["succ"]}
    rho, p = spearmanr([s for s, _ in ts.values()], [i for _, i in ts.values()])
    corr["per_task_id_cal"] = dict(rho=float(rho), p=float(p))
    print(f"across tasks (pooled over checkpoints): Spearman(success, id_cal) = {rho:+.2f} (p = {p:.2f}, n = {len(ts)})")
    for t, (s, i) in sorted(ts.items(), key=lambda kv: kv[1][0]):
        print(f"  {SHORT.get(t, t):<16} success {s:.2f}  id@0.9 cal {i:.3f}")
    with open(os.path.join(os.path.dirname(args.metrics), "policy_corr.json"), "w") as f:
        json.dump(dict(checkpoints=rows, correlations=corr, per_task={t: dict(success=s, id_cal=i)
                                                                         for t, (s, i) in ts.items()}), f, indent=1)

    setup()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.55), gridspec_kw={"width_ratios": [1, 1, 1.3]})
    fig.subplots_adjust(left=.07, right=.99, bottom=.26, top=.9, wspace=.3)
    rho = lambda c, n: f"Spearman $\\rho = {c['rho']:+.2f}$ ($n = {n}$)"
    for ax, key, xlabel, head, (cx, cy, cha) in [
            (axes[0], "id_cal", "Fraction of demo to identify\n(calibrated; lower is better)", "(a) Goal inference",
             (0.98, 0.03, "right")),
            (axes[1], "loglik", "True-task log-likelihood\n(nats/step; higher is better)", "(b) Motion prediction",
             (0.02, 0.03, "left"))]:
        for fam in ["c1", "c2"]:
            label, c, _ = MODELS["cgoal_taufit" if fam == "c1" else "ccot_taufit"]
            pts = [r for r in rows if r["name"].startswith(fam)]
            ax.plot([r[key] for r in pts], [r["success"] for r in pts], color=c, lw=1, marker="o", ms=4,
                    label=label.replace("OpenVLA-", ""))
            for r in pts:
                dx, dy, ha = NUDGE[key].get(r["name"], (4, 2, "left"))
                ax.annotate(step_label(r["name"]), (r[key], r["success"]), xytext=(dx, dy), textcoords="offset points",
                            fontsize=7, color=INK, ha=ha)
        title(ax, head)
        ax.set_xlabel(xlabel)
        ax.text(cx, cy, rho(corr[key], len(rows)), transform=ax.transAxes, fontsize=7.5, color=MUTED, ha=cha)
    axes[0].set_ylabel("Task success")
    axes[0].legend(loc="upper left", fontsize=7.5, handlelength=1.4)
    ax = axes[2]
    for t, (s, i) in ts.items():
        ax.plot(i, s, "o", color=INK, ms=3.5)
        name = SHORT.get(t, t)
        if name in LEADER:
            ax.annotate(name, (i, s), xytext=LEADER[name], fontsize=7, color=INK, va="center",
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=.5, shrinkA=1, shrinkB=3))
            continue
        dx, dy, ha = NUDGE["task"].get(name, (4, 2, "left"))
        ax.annotate(name, (i, s), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK, ha=ha)
    title(ax, "(c) Per task, all checkpoints")
    ax.set_xlabel("Fraction of demo to identify\n(calibrated; lower is better)")
    ax.text(0.98, 0.03, rho(corr["per_task_id_cal"], len(ts)), transform=ax.transAxes, fontsize=7.5, color=MUTED,
            ha="right")
    axes[0].set_xlim(0.15, 0.31)
    axes[1].set_xlim(-13.32, -12.08)
    axes[2].set_xlim(0.03, 0.72)
    for ax in axes:
        ax.set_ylim(0, 0.85)
    save(fig, args.out, "policy_vs_inference")


if __name__ == "__main__":
    main()
