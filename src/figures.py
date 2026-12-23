"""Figures for the report, from results/metrics*.json (src/evaluate.py) and results/assist/summary.json.

Drawn at the size they are printed (6.5 in text width) in the report's font (Computer Modern), saved as PDF and PNG.
cmr10 maps | < > _ " to other glyphs: keep them out of figure text, or write them in $math$.

  python src/figures.py --metrics results/metrics_test_bc.json --assist results/assist/summary.json --out figures \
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

WIDTH = 6.5  # report text width, inches
INK, MUTED = "#111417", "#6B7278"
# One color per model in every figure. Checked for color-blind separation (OKLab dE >= 10.6 for every pair, Machado
# protan/deutan/tritan); the closest pair (A vs C2) is also told apart by A's dashed line.
MODELS = {  # metrics key -> (label, color, line style)
    "planner": ("Planner", "#C0504D", "-"),
    "ft_tau1": ("OpenVLA-A (memorized)", "#2F5597", "--"),
    "base_taufit": ("OpenVLA-B (zero-shot)", "#9AA2A9", "-"),
    "cgoal_taufit": ("OpenVLA-C1 (Goal only)", "#E07B39", "-"),
    "ccot_taufit": ("OpenVLA-C2 (co-trained)", "#3978B8", "-"),
    "bc_taufit": ("BC (demos only)", INK, "-"),
}
SHORT = {"planner": "planner", "ft": "A", "base": "B", "cgoal": "C1", "ccot": "C2", "bc": "BC"}
ASSIST = {"planner": "planner", "ft": "ft_tau1", "base": "base_taufit", "cgoal": "cgoal_taufit", "ccot": "ccot_taufit"}
SCENE = {"KITCHEN": "Kitchen", "LIVING_ROOM": "Living room", "STUDY": "Study"}


def setup():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .7,
        "xtick.major.width": .7, "ytick.major.width": .7, "xtick.major.size": 3, "ytick.major.size": 3,
        "legend.frameon": False, "legend.handlelength": 1.6, "lines.linewidth": 1.4, "lines.markersize": 4,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white"})


def title(ax, text, size=9):
    ax.set_title(text, loc="left", fontsize=size, pad=7)


def save(fig, out, name):
    for ext, kw in (("pdf", {}), ("png", {"dpi": 220})):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), **kw)
    plt.close(fig)
    print("wrote", os.path.join(out, name) + ".{pdf,png}")


def scene_label(path):
    s = re.search(r"([A-Z][A-Z_]*)_SCENE(\d+)", os.path.basename(path))
    return f"{SCENE.get(s.group(1), s.group(1).title())} {s.group(2)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="results/metrics_test.json")
    ap.add_argument("--assist", default="results/assist/summary.json")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--l90", help="glob of LIBERO-90 metrics files for the transfer figure (one per scene)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    setup()
    m = json.load(open(args.metrics))["models"]
    shown = [k for k in MODELS if k in m]

    # 1. how fast the posterior finds the true task
    fig, ax = plt.subplots(figsize=(4.3, 2.45))
    fig.subplots_adjust(left=.12, right=.98, bottom=.17, top=.97)
    fr = np.linspace(0, 1, 101)
    for k in shown:
        label, c, ls = MODELS[k]
        ax.plot(fr, m[k]["p_true_vs_frac"], color=c, ls=ls, label=label)
    ax.axhline(0.1, color=MUTED, lw=.7, ls=":")
    ax.text(0.995, 0.085, "uniform prior", fontsize=7.5, color=MUTED, ha="right", va="top")
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.17))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Fraction of the demo observed")
    ax.set_ylabel("Posterior on the true task")
    save(fig, args.out, "posterior_true_task")

    # 2. speed vs accuracy of committing to a task (not in the report)
    fig, ax = plt.subplots(figsize=(4.3, 2.45))
    fig.subplots_adjust(left=.12, right=.98, bottom=.17, top=.97)
    for k in shown:
        label, c, ls = MODELS[k]
        dec = m[k].get("calibrated", m[k])["decision"]
        ax.plot([e["mean_frac"] for e in dec], [e["acc"] for e in dec], color=c, ls=ls, marker="o", label=label)
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1.03)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("Mean fraction of the demo watched before committing")
    ax.set_ylabel("Accuracy of the committed task")
    save(fig, args.out, "decision_speed_accuracy")

    # 3. log evidence per step in OpenVLA's binned translation space (not in the report)
    rows = []
    for k in shown[1:]:
        e = m[k]["evidence"]["translation"]
        rows.append((MODELS[k][0], e["vla_per_step"], MODELS[k][1]))
        planner_ev, uniform = e["planner_per_step"], e["uniform_bins_per_step"]
    if rows:
        rows.insert(0, (MODELS["planner"][0], planner_ev, MODELS["planner"][1]))
        fig, ax = plt.subplots(figsize=(4.3, 0.45 + 0.3 * len(rows)))
        fig.subplots_adjust(left=.36, right=.97, bottom=.62 / (0.45 + 0.3 * len(rows)), top=.97)
        for j, (label, v, c) in enumerate(rows):
            ax.barh(j, v - uniform, left=uniform, height=.55, color=c)
            ax.text(v + 0.1, j, f"{v:.2f}", fontsize=8, color=INK, va="center")
        ax.axvline(uniform, color=MUTED, lw=.7, ls=":")
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.invert_yaxis()
        ax.set_xlabel("Log evidence of the human translations (nats/step)")
        save(fig, args.out, "log_evidence")

    # 4. assistance in simulation: handover at fixed points (a) and when the calibrated posterior is confident (b)
    if os.path.exists(args.assist):
        s = {(r["model"], r["cond"]): r for r in json.load(open(args.assist))}

        def fixed(name):
            return sorted((float(c[5:]), r["success"]) for (n, c), r in s.items() if n == name and c.startswith("fixed"))

        oracle = fixed("oracle")
        models = [(a, *MODELS[k]) for a, k in ASSIST.items() if fixed(a)]
        # a model that always infers the true task reproduces the oracle's rollouts exactly: one line for all of them
        same = [a for a, *_ in models if [y for _, y in fixed(a)] == [y for x, y in oracle if x > 0]]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), sharey=True)
        fig.subplots_adjust(left=.085, right=.985, bottom=.28, top=.9, wspace=.12)
        for ax in (a1, a2):
            ax.plot(*zip(*oracle), color=INK, lw=1, ls=(0, (4, 2)), marker="o", ms=2.5,
                    label="Oracle (told the task)" + (" = " + ", ".join(SHORT[a] for a in same) if same else ""))
        for a, label, c, ls in models:
            if a not in same:
                a1.plot(*zip(*fixed(a)), color=c, ls=ls, marker="o", label=label)
            pts = [s[(a, f"commitcal{th}")] for th in (0.9, 0.99) if (a, f"commitcal{th}") in s]
            if pts:
                a2.plot([r["human_frac"] for r in pts], [r["success"] for r in pts], color=c, ls=ls, marker="o",
                        ms=4.5, label=label)
                if pts[-1]["never_confident"] == 1:
                    a2.annotate("never confident:\nthe human does it all", (pts[-1]["human_frac"], pts[-1]["success"]),
                                xytext=(0.985, 0.30), fontsize=7.5, color=MUTED, ha="right",
                                arrowprops=dict(arrowstyle="-", color=MUTED, lw=.6, shrinkB=4))
        title(a1, "(a) Handover at a fixed point")
        title(a2, "(b) Handover once the posterior is confident")
        a1.set_xlabel("Fraction of the demo done by the human")
        a2.set_xlabel("Mean fraction of the demo done by the human")
        a1.set_ylabel("Task success")
        for ax in (a1, a2):
            ax.set_xlim(-0.03, 1.03)
            ax.set_ylim(0, 1.04)
        handles = {h.get_label(): h for ax in (a1, a2) for h in ax.get_lines()}
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=3, bbox_to_anchor=(0.53, 0.0),
                   columnspacing=2.0)
        save(fig, args.out, "assist_success")

    # 5. transfer: the trained LIBERO-Goal tasks vs new LIBERO-90 scenes and instructions
    beds = [("LIBERO-Goal", args.metrics)] + [
        (scene_label(f), f) for f in sorted(glob.glob(args.l90 or ""),
                                            key=lambda f: (scene_label(f).split()[0], int(scene_label(f).split()[-1])))]
    if len(beds) > 1:
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(WIDTH, 3.5), sharex=True)
        fig.subplots_adjust(left=.085, right=.985, bottom=.07, top=.83, hspace=.32)
        keys = [k for k in ["planner", "base_taufit", "cgoal_taufit", "ccot_taufit", "bc_taufit"]
                if all(k in json.load(open(f))["models"] for _, f in beds)]
        for j, (_, f) in enumerate(beds):
            r = json.load(open(f))
            mm, G = r["models"], len(r["tasks"])
            a1.plot([j - 0.32, j + 0.32], [1 / G] * 2, color=MUTED, lw=.8, ls=":")
            ref = mm["ccot_taufit"]["evidence"]["translation"]
            for q, k in enumerate(keys):
                x = j + (q - (len(keys) - 1) / 2) * 0.13
                ev = ref["planner_per_step"] if k == "planner" else mm[k]["evidence"]["translation"]["vla_per_step"]
                for ax, y in ((a1, mm[k]["final_acc"]), (a2, ev - ref["uniform_bins_per_step"])):
                    ax.plot([x], [y], "o", color=MODELS[k][1], ms=4.5, label=MODELS[k][0] if j == 0 else None)
        a1.text(1.32, 1 / len(json.load(open(beds[1][1]))["tasks"]) - 0.03, "chance", fontsize=7.5, color=MUTED,
                ha="right", va="top")
        a2.axhline(0, color=MUTED, lw=.7, ls=":")
        for ax in (a1, a2):
            ax.axvline(0.5, color=MUTED, lw=.6)
            ax.set_xlim(-0.5, len(beds) - 0.5)
        a2.set_xticks(range(len(beds)), [b[0] for b in beds], fontsize=7.5 if len(beds) > 6 else 8)
        a2.tick_params(axis="x", length=0)
        a1.set_ylim(0, 1.05)
        title(a1, "(a) Which task? Accuracy after the whole demo")
        title(a2, "(b) How do people move? Log evidence above uniform bins")
        a1.set_ylabel("Accuracy")
        a2.set_ylabel("Nats/step")
        fig.legend(*a1.get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.53, 1.0),
                   handletextpad=.2, columnspacing=2.0)
        save(fig, args.out, "transfer_libero90")

        # 6. one row for the two-page report: (a) posterior on LIBERO-Goal, (b) accuracy and (c) evidence on LIBERO-90,
        # one dot per scene, LIBERO-Goal as an open circle
        l90 = [json.load(open(f)) for _, f in beds[1:]]
        names = {"planner": "Planner", "base_taufit": "B", "cgoal_taufit": "C1", "ccot_taufit": "C2", "bc_taufit": "BC"}

        def evid(mm, k):
            ref = mm["ccot_taufit"]["evidence"]["translation"]
            v = ref["planner_per_step"] if k == "planner" else mm[k]["evidence"]["translation"]["vla_per_step"]
            return v - ref["uniform_bins_per_step"]

        plt.rcParams.update({"axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})
        fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.25), gridspec_kw={"width_ratios": [1.3, 1, 1]})
        fig.subplots_adjust(left=.06, right=.99, bottom=.19, top=.89, wspace=.33)
        ax = axes[0]
        for k in shown:
            label, c, ls = MODELS[k]
            ax.plot(fr, m[k]["p_true_vs_frac"], color=c, ls=ls, lw=1.2, label=label.replace("OpenVLA-", ""))
        ax.axhline(0.1, color=MUTED, lw=.7, ls=":")
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.13), fontsize=7, handlelength=1.5, labelspacing=.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("Fraction of the demo observed")
        ax.set_ylabel("Posterior on the true task")
        title(ax, "(a) LIBERO-Goal: posterior", 8.5)
        jit = np.linspace(-0.06, 0.3, len(l90))  # scene dots right of the LIBERO-Goal circle at q - 0.25
        for ax, val, head, ylab in [
                (axes[1], lambda mm, k: mm[k]["final_acc"], "(b) LIBERO-90: accuracy", "Final accuracy"),
                (axes[2], evid, "(c) LIBERO-90: log evidence", "Nats/step above uniform")]:
            for q, k in enumerate(names):
                c = MODELS[k][1]
                ax.plot(q + jit, [val(r["models"], k) for r in l90], "o", color=c, ms=3.2)
                ax.plot([q - 0.25], [val(m, k)], "o", mfc="white", mec=c, mew=1.1, ms=5)
            ax.set_xticks(range(len(names)), names.values())
            ax.tick_params(axis="x", length=0)
            ax.set_xlim(-0.55, len(names) - 0.45)
            ax.set_ylabel(ylab)
            title(ax, head, 8.5)
        chance = [1 / len(r["tasks"]) for r in l90]
        axes[1].axhspan(min(chance), max(chance), color="#E6E8EA", lw=0, zorder=0)
        axes[1].text(len(names) - 0.45, max(chance) + 0.015, "chance", fontsize=7, color=MUTED, ha="right", va="bottom")
        axes[1].set_ylim(0, 1.05)
        axes[2].axhline(0, color=MUTED, lw=.7, ls=":")
        from matplotlib.lines import Line2D
        axes[1].legend([Line2D([], [], ls="", marker="o", mfc="white", mec=MUTED, mew=1.1, ms=5),
                        Line2D([], [], ls="", marker="o", color=MUTED, ms=3.2)],
                       ["LIBERO-Goal", f"{len(l90)} LIBERO-90 scenes"], loc="center", bbox_to_anchor=(0.5, 0.7),
                       fontsize=7, handletextpad=.3)
        save(fig, args.out, "summary_compact")
        setup()


if __name__ == "__main__":
    main()
