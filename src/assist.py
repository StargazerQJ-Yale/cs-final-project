r"""Assistance experiment, local side: which rollouts to run, and what they say.

The robot watches the human's demo, then takes over and finishes the task it inferred (src/assist_sim.py runs this
in the LIBERO simulator; success = the human's intended task gets done). Handover rules, per observer model:
  * fixed: after a fixed fraction f of the demo's steps, follow the posterior's argmax
  * commit: as soon as the posterior's max reaches theta, follow its argmax (never confident: the human finishes alone)
  * commitcal: the same with the calibrated posterior, P ∝ exp(lambda * sum ll) (evaluate.fit_lambda; lambda is fitted
    on non-test episodes: the planner's training episodes, OpenVLA's temperature-fitting episodes)
The oracle (told the true task) at the same handover steps measures what the policy itself can do from there; the
oracle at step 0 (initial state, 10 settling steps) is OpenVLA's standard LIBERO evaluation, as a check of the setup.

  python src/assist.py plan --vla ft=results/openvla_ft base=results/openvla_base --tau-from base=results/openvla_base_val
  (run the jobs on the cluster: cluster/assist.slurm)
  python src/assist.py analyze --rollouts results/assist/rollouts
"""
import argparse
import glob
import json
import os

import numpy as np

from evaluate import fit_lambda, fit_tau, posterior, vla_files, vla_logp

FIXED = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
COMMIT = (0.9, 0.99)


def plan(args):
    d = dict(np.load(args.data))
    pl = np.load(args.planner)
    tasks = [str(t) for t in d["tasks"]]
    offs, lens, task = d["ep_offset"], d["ep_len"], d["ep_task"]
    eps = [i for i in range(len(lens)) if d["ep_split"][i] == 1]
    vla_dirs = dict(kv.split("=", 1) for kv in args.vla)
    tau_dirs = dict(kv.split("=", 1) for kv in args.tau_from)
    for dd in vla_dirs.values():
        have = vla_files(dd)
        missing = [i for i in eps if i not in have]
        if missing:
            raise SystemExit(f"{dd} lacks {len(missing)} test episodes")

    ll_all = pl["ll_dir"] + pl["ll_grip"]
    models = {"planner": {i: ll_all[offs[i]:offs[i] + lens[i]] for i in eps}}
    train = np.flatnonzero(d["ep_split"] == 0)
    lams = {"planner": fit_lambda([ll_all[offs[i]:offs[i] + lens[i]] for i in train], task[train])}
    taus = {}
    for name, dd in vla_dirs.items():
        tau = 1.0
        if name in tau_dirs:
            tau = fit_tau(tau_dirs[name], [i for i in range(len(lens)) if d["ep_split"][i] != 1], task)[0]
        taus[name] = tau
        files = vla_files(dd)
        models[name] = {i: vla_logp(files[i], tau).sum(-1) for i in eps}
        lams[name] = 1.0
        if name in tau_dirs:
            fit = vla_files(tau_dirs[name])
            fit_eps = [i for i in fit if d["ep_split"][i] != 1]
            lams[name] = fit_lambda([vla_logp(fit[i], tau).sum(-1) for i in fit_eps], task[fit_eps])
        print(f"{name}: temperature {tau:.3f}, posterior temperature {lams[name]:.3f}")

    conds, jobs = [], {}

    def add(model, cond, ep, step):
        """Robot takes over after `step` human actions (None: never), following model's argmax at that point."""
        T = int(lens[ep])
        if step is None or step >= T:
            conds.append(dict(model=model, cond=cond, episode=ep, step=None, frac=1.0, instruction=None,
                              correct=None))
            return
        if model == "oracle":
            g = int(task[ep])
        else:
            g = int(posterior(models[model][ep])[step - 1].argmax())
        job = dict(episode=ep, step=int(step), instruction=tasks[g])
        jobs[(ep, int(step), tasks[g])] = job
        conds.append(dict(model=model, cond=cond, episode=ep, step=int(step), frac=step / T, instruction=tasks[g],
                          correct=bool(g == task[ep])))

    for ep in eps:
        T = int(lens[ep])
        add("oracle", "fixed0.0", ep, 0)  # control: OpenVLA's standard evaluation from the demo's initial state
        for f in FIXED:
            step = max(1, int(round(f * T)))
            for m in ["oracle"] + list(models):
                add(m, f"fixed{f}", ep, step)
        for m in models:
            for prefix, lam in (("commit", 1.0), ("commitcal", lams[m])):
                p = posterior(lam * models[m][ep])
                for th in COMMIT:
                    hit = np.flatnonzero(p.max(1) >= th)
                    add(m, f"{prefix}{th}", ep, int(hit[0]) + 1 if len(hit) else None)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "jobs.json"), "w") as f:
        json.dump(list(jobs.values()), f)
    with open(os.path.join(args.out, "plan.json"), "w") as f:
        json.dump(dict(taus=taus, lambdas=lams, models=list(models), conditions=conds), f)
    print(f"{len(conds)} (model, condition, episode) cases need {len(jobs)} distinct rollouts -> {args.out}/jobs.json")


def analyze(args):
    p = json.load(open(os.path.join(args.out, "plan.json")))
    res = {}
    for path in glob.glob(args.rollouts + "*.jsonl"):
        for line in open(path):
            r = json.loads(line)
            res[(r["episode"], r["step"], r["instruction"])] = r
    rows = {}
    for c in p["conditions"]:
        key = (c["model"], c["cond"])
        if c["step"] is None:
            ok = True                                  # the human finishes alone (every demo here succeeded)
        else:
            r = res.get((c["episode"], c["step"], c["instruction"]))
            if r is None:
                continue
            ok = r["success"]
        rows.setdefault(key, []).append((ok, c["frac"], c["correct"], c["step"] is None))
    summary = []
    for (m, cond), v in sorted(rows.items()):
        ok, frac, correct, never = map(np.array, zip(*v))
        summary.append(dict(model=m, cond=cond, n=len(v), success=float(ok.mean()), human_frac=float(frac.mean()),
                            inferred_correct=float(np.mean([c for c in correct if c is not None] or [np.nan])),
                            never_confident=float(never.mean())))
    n_jobs = len(json.load(open(os.path.join(args.out, "jobs.json"))))
    print(f"{len(res)} of {n_jobs} rollouts finished")
    print(f"{'model':12s} {'condition':12s} {'n':>4s} {'success':>8s} {'human did':>9s} {'inferred ok':>11s} {'never':>6s}")
    for s in summary:
        print(f"{s['model']:12s} {s['cond']:12s} {s['n']:4d} {s['success']:8.2f} {s['human_frac']:9.2f} "
              f"{s['inferred_correct']:11.2f} {s['never_confident']:6.2f}")
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--data", default="data/processed/libero_goal.npz")
    a.add_argument("--planner", default="results/planner_loglik.npz")
    a.add_argument("--vla", nargs="*", default=[], help="NAME=DIR of openvla_score.py outputs")
    a.add_argument("--tau-from", nargs="*", default=[], help="NAME=DIR of scored non-test episodes to fit NAME's temperature")
    a.add_argument("--out", default="results/assist")
    b = sub.add_parser("analyze")
    b.add_argument("--out", default="results/assist")
    b.add_argument("--rollouts", default="results/assist/rollouts", help="prefix of the simulator's .jsonl files")
    args = ap.parse_args()
    plan(args) if args.cmd == "plan" else analyze(args)


if __name__ == "__main__":
    main()
