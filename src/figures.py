"""Figures for the report, from results/metrics*.json (src/evaluate.py) and results/assist/summary.json.

  python src/figures.py --metrics results/metrics_test.json --assist results/assist/summary.json --out figures \
      --l90 "results/metrics_libero90_*_bc.json"
"""
import argparse
import glob
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Fixed color per model (validated categorical order, adjacent pairs), never re-assigned when a model is absent
MODELS = {  # metrics key -> (label, color)
    "planner": ("Planner", "#257de0"),
    "ft_tau1": ("OpenVLA-A (memorized)", "#f47230"),
    "base_taufit": ("OpenVLA-B (zero-shot)", "#00b894"),
    "cgoal_taufit": ("OpenVLA-C1 (Goal only)", "#f2a600"),
    "ccot_taufit": ("OpenVLA-C2 (co-trained)", "#ee7fac"),
    "bc_taufit": ("BC baseline (demos only)", "#6e56cf"),
}
SHORT = {"planner": "planner", "ft": "A", "base": "B", "cgoal": "C1", "ccot": "C2", "bc": "BC"}
ASSIST = {"planner": "planner", "ft": "ft_tau1", "base": "base_taufit", "cgoal": "cgoal_taufit", "ccot": "ccot_taufit"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, loc="left", fontsize=10, color=TEXT)
    ax.set_xlabel(xlabel, fontsize=9, color=TEXT2)
    ax.set_ylabel(ylabel, fontsize=9, color=TEXT2)
    ax.tick_params(colors=TEXT2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.6)
    for s in ax.spines.values():
        s.set_visible(False)


def end_labels(ax, ends, xpad=0.01, min_gap=0.06):
    """Direct labels at line ends, nudged apart vertically so they do not collide."""
    ends = sorted(ends, key=lambda e: e[1])
    ys = []
    for _, y, _ in ends:
        ys.append(max(y, ys[-1] + min_gap) if ys else y)
    for (x, _, label), y in zip(ends, ys):
        ax.text(x + xpad, y, label, fontsize=7.5, color=TEXT, va="center")


def save(fig, out, name):
    path = os.path.join(out, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/metrics_test.json")
    ap.add_argument("--assist", default="results/assist/summary.json")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--l90", help="glob of LIBERO-90 metrics files for the transfer figure (one per scene)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    m = json.load(open(args.metrics))["models"]
    shown = [k for k in MODELS if k in m]
    n_eps = m["planner"]["n_episodes"]

    # 1. how fast the posterior finds the true task
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    fr = np.linspace(0, 1, 101)
    ends = []
    for k in shown:
        label, c = MODELS[k]
        y = np.array(m[k]["p_true_vs_frac"])
        ax.plot(fr, y, color=c, linewidth=1.5, label=label)
    ax.axhline(0.1, color=TEXT2, linewidth=0.8, linestyle=":")
    ax.text(0.01, 0.085, "uniform prior (1/10)", fontsize=7, color=TEXT2, va="top")
    ax.legend(fontsize=7, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.45))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    style(ax, f"Mean posterior on the true task ({n_eps} held-out demos)", "fraction of the demo observed",
          "P(true task | actions so far)")
    save(fig, args.out, "posterior_true_task.png")

    # 2. speed vs accuracy of committing to a task
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ends = []
    for k in shown:
        label, c = MODELS[k]
        dec = m[k].get("calibrated", m[k])["decision"]
        x, y = [e["mean_frac"] for e in dec], [e["acc"] for e in dec]
        ax.plot(x, y, color=c, linewidth=1.5, marker="o", markersize=4, label=label)
    ax.legend(fontsize=7, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.45))
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.02)
    style(ax, "Committing once the calibrated posterior's max >= threshold (0.5 to 0.999)",
          "mean fraction of the demo watched (never confident: the whole demo)",
          "accuracy of the committed task")
    save(fig, args.out, "decision_speed_accuracy.png")

    # 3. log evidence per step in OpenVLA's binned translation space
    rows = [(MODELS["planner"][0], None, MODELS["planner"][1])]
    for k in shown[1:]:
        e = m[k]["evidence"]["translation"]
        rows.append((MODELS[k][0], e["vla_per_step"], MODELS[k][1]))
        planner_ev, uniform = e["planner_per_step"], e["uniform_bins_per_step"]
    if len(rows) > 1:
        rows[0] = (rows[0][0], planner_ev, rows[0][2])
        fig, ax = plt.subplots(figsize=(5.2, 0.5 + 0.45 * len(rows)))
        for j, (label, v, c) in enumerate(rows):
            ax.plot([uniform, v], [j, j], color=GRID, linewidth=1.5, zorder=1)
            ax.scatter([v], [j], color=c, s=40, zorder=2, edgecolor="white", linewidth=1)
            ax.text(v + 0.35, j, f"{v:.2f}", fontsize=7.5, color=TEXT, va="center")
        ax.axvline(uniform, color=TEXT2, linewidth=0.8, linestyle=":")
        ax.text(uniform + 0.15, -0.45, "uniform over bins", fontsize=7, color=TEXT2)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_ylim(-0.6, len(rows) - 0.2)
        style(ax, "Log evidence of the human translations (nats per step, higher is better)",
              "log P(translation bin) per step, same steps for every model", "")
        save(fig, args.out, "log_evidence.png")

    # 4. assistance in simulation: handover at fixed points (left) and when the calibrated posterior is confident (right)
    if os.path.exists(args.assist):
        s = {(r["model"], r["cond"]): r for r in json.load(open(args.assist))}

        def fixed(name):
            return sorted((float(c[5:]), r["success"]) for (n, c), r in s.items() if n == name and c.startswith("fixed"))

        oracle = fixed("oracle")
        models = [(a, *MODELS[k]) for a, k in ASSIST.items() if k in MODELS and fixed(a)]
        # a model that always infers the true task reproduces the oracle's rollouts exactly: one line for all of them
        same = [a for a, *_ in models if [y for _, y in fixed(a)] == [y for x, y in oracle if x > 0]]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
        for ax in (a1, a2):
            ax.plot(*zip(*oracle), color=TEXT2, linewidth=1.5, linestyle="--", marker="o", markersize=3,
                    label="Oracle (told the task)" + (" = " + ", ".join(SHORT[a] for a in same) if same else ""))
        for a, label, c in models:
            if a not in same:
                a1.plot(*zip(*fixed(a)), color=c, linewidth=1.5, marker="o", markersize=4, label=label)
            pts = [s[(a, f"commitcal{th}")] for th in (0.9, 0.99) if (a, f"commitcal{th}") in s]
            if pts:
                a2.plot([r["human_frac"] for r in pts], [r["success"] for r in pts], color=c, linewidth=1.5,
                        marker="o", markersize=5, label=label)
                if pts[-1]["never_confident"] == 1:
                    a2.annotate("never confident:\nthe human does it all", (pts[-1]["human_frac"], pts[-1]["success"]),
                                xytext=(1.0, 0.22), fontsize=7, color=TEXT2, ha="right",
                                arrowprops=dict(arrowstyle="-", color=TEXT2, linewidth=0.6))
        style(a1, "Handover at a fixed point of the demo", "fraction of the demo done by the human",
              "success rate of the human's task")
        style(a2, "Handover once calibrated max P >= 0.9, then 0.99", "mean fraction of the demo done by the human", "")
        for ax in (a1, a2):
            ax.set_xlim(-0.02, 1.03)
            ax.set_ylim(0, 1.04)
        handles = {h.get_label(): h for ax in (a1, a2) for h in ax.get_lines()}
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, frameon=False, fontsize=7.5,
                   bbox_to_anchor=(0.5, -0.17))
        save(fig, args.out, "assist_success.png")

    # 5. transfer: the trained LIBERO-Goal tasks vs new LIBERO-90 scenes and instructions
    beds = [("LIBERO-Goal", args.metrics)] + [
        (re.search(r"[A-Z][A-Z_]*_SCENE\d+", os.path.basename(f)).group(0).replace("_SCENE", "\nSCENE"), f)
        for f in sorted(glob.glob(args.l90 or ""), key=lambda f: (len(f), f))]
    if len(beds) > 1:
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.3))
        keys = [k for k in ["planner", "base_taufit", "cgoal_taufit", "ccot_taufit", "bc_taufit"]
                if all(k in json.load(open(f))["models"] for _, f in beds)]
        for j, (_, f) in enumerate(beds):
            r = json.load(open(f))
            mm, G = r["models"], len(r["tasks"])
            a1.plot([j - 0.3, j + 0.3], [1 / G] * 2, color=TEXT2, linewidth=1, linestyle=":")
            ref = mm["ccot_taufit"]["evidence"]["translation"]
            for q, k in enumerate(keys):
                x = j + (q - (len(keys) - 1) / 2) * 0.12
                ev = ref["planner_per_step"] if k == "planner" else mm[k]["evidence"]["translation"]["vla_per_step"]
                for ax, y in ((a1, mm[k]["final_acc"]), (a2, ev - ref["uniform_bins_per_step"])):
                    ax.scatter([x], [y], color=MODELS[k][1], s=36, edgecolor="white", linewidth=1, zorder=3,
                               label=MODELS[k][0] if j == 0 else None)
        g0 = len(json.load(open(beds[0][1]))["tasks"])
        a1.text(0, 1 / g0 - 0.025, "chance", fontsize=7, color=TEXT2, ha="center", va="top")
        a2.axhline(0, color=TEXT2, linewidth=0.8, linestyle=":")
        for ax in (a1, a2):
            ax.set_xticks(range(len(beds)), [b[0] for b in beds], fontsize=7.5)
            ax.axvline(0.5, color=GRID, linewidth=1)
        a1.set_ylim(0, 1.05)
        style(a1, "Which task? (final accuracy, test demos)", "", "accuracy after the whole demo")
        style(a2, "How do people move? (log evidence vs uniform)", "", "nats per step above uniform bins")
        fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=len(keys), frameon=False, fontsize=7.5,
                   bbox_to_anchor=(0.5, -0.08))
        save(fig, args.out, "transfer_libero90.png")


if __name__ == "__main__":
    main()
