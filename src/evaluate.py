r"""Step 3: Bayesian inverse planning with any action-likelihood model, and the metrics that compare models.

Every model supplies, for each episode, a T x 10 matrix ll[t, g] = log P(a_t | s_t, g). With a uniform prior,
    P(g | a_1:t) ∝ exp(sum_{s<=t} ll[s, g])
Metrics (test episodes):
  * final accuracy: argmax of the posterior after the whole episode
  * identification time: first step from which P(true task) stays >= theta to the end (fraction of the episode)
  * decision curve: a robot that commits once max_g P >= theta; accuracy of the commitment vs when it happens
  * log evidence: log P(actions | model) = log sum_g P(g) prod_t P(a_t | s_t, g), in an action space both models
    describe: OpenVLA's translation bins (x, y, z tokens: exact, they are decoded first) and the gripper token.
    The planner's translation density (direction model x a task-independent speed model) times the bin volume gives
    its probability of the bin. Steps whose translation is clipped to the edge bins or is (near) zero are left out
    of the evidence for both models.

OpenVLA logits can be temperature-scaled (tau: maximum likelihood of the actions under the true task), and every
model gets a "calibrated" posterior, P ∝ exp(lambda * sum ll) (see fit_lambda); both are fitted on episodes the
evaluation never uses. Log evidence always uses the untempered posterior's likelihoods (lambda = 1).

  python src/evaluate.py --vla ft=results/openvla_ft base=results/openvla_base --tau-from base=results/openvla_base_val
  python src/evaluate.py --planner results/planner_loglik_fold?.npz --vla base=results/openvla_base_all --out results/metrics_cv.json
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from scipy.stats import gaussian_kde

ACT_LO, N_BINS = 31744, 256          # action token ids are ACT_LO .. ACT_LO + 255 (see openvla_score.py)
THETAS = (0.5, 0.9, 0.99)
DECISION_THETAS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999)
FRACS = np.linspace(0, 1, 101)


def posterior(ll):
    """P(g | a_1:t) for every t, uniform prior. ll (T, G) -> (T, G)."""
    lp = np.cumsum(ll, 0)
    return np.exp(lp - logsumexp(lp, 1, keepdims=True))


def fit_lambda(lls, tasks):
    """Posterior temperature: P(g | a_1:t) ∝ exp(lambda * sum_s ll[s, g]).

    Consecutive actions are strongly correlated, so multiplying their likelihoods as if independent over-counts the
    evidence and makes the posterior overconfident. lambda maximizes the mean log P(true task | a_1:t) over every
    step of the fitting episodes (which the evaluation never uses)."""
    cum = [np.cumsum(ll, 0) for ll in lls]

    def nll(log_lam):
        lam = np.exp(log_lam)
        return -np.mean(np.concatenate([lam * c[:, k] - logsumexp(lam * c, 1) for c, k in zip(cum, tasks)]))

    return float(np.exp(minimize_scalar(nll, bounds=(np.log(1e-3), np.log(10)), method="bounded").x))


# ---------------------------------------------------------------- OpenVLA
def vla_files(d):
    return {int(os.path.basename(p)[3:6]): p for p in glob.glob(os.path.join(d, "ep_*.npz"))}


def vla_logp(path, tau=1.0):
    """log P(observed token) at each step, task and action dimension, over the 256 action tokens. -> (T, G, 7)"""
    z = np.load(path)
    x = z["act_logits"].astype(np.float32) / tau
    idx = np.broadcast_to((z["tokens"] - ACT_LO)[:, None, :, None], x.shape[:3] + (1,))
    return np.take_along_axis(x, idx, -1)[..., 0] - logsumexp(x, -1)


def fit_tau(d, eps, task):
    """Temperature maximizing the mean log-likelihood of the observed tokens under the true task, on episodes `eps`."""
    files = vla_files(d)
    eps = [i for i in eps if i in files]
    if not eps:
        raise SystemExit(f"no episodes to fit the temperature in {d}")
    xs, idx = [], []
    for i in eps:
        z = np.load(files[i])
        xs.append(z["act_logits"][:, task[i]].astype(np.float32))      # (T, 7, 256)
        idx.append(z["tokens"] - ACT_LO)
    x, idx = np.concatenate(xs), np.concatenate(idx)[..., None]
    picked = np.take_along_axis(x, idx, -1)[..., 0]

    def nll(log_tau):
        tau = np.exp(log_tau)
        return -(picked / tau - logsumexp(x / tau, -1)).sum(-1).mean()

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20)), method="bounded")
    return float(np.exp(res.x)), len(eps), float(-nll(0.0)), float(-res.fun)


# ---------------------------------------------------------------- planner in OpenVLA's binned action space
def norm_actions(action, stats):
    q01, q99 = np.array(stats["q01"][:3]), np.array(stats["q99"][:3])
    return 2 * (action[:, :3] - q01) / (q99 - q01 + 1e-8) - 1, np.log((q99 - q01 + 1e-8) / (N_BINS - 1)).sum()


def planner_translation_density(d, pl, seed=0):
    """log density of the 3D translation a_t[:3] under each task: direction model x speed model / r^2. -> (N, G)

    The speed model is task-independent: a Gaussian KDE of log speed on training steps (5000 sampled), so
    p(v) = p_dir(v / r) * p_logr(log r) / r^3."""
    r = np.linalg.norm(d["action"][:, :3], axis=1)
    valid = pl["valid"]
    train = np.repeat(d["ep_split"], d["ep_len"]) == 0
    pool = np.log(r[valid & train])
    kde = gaussian_kde(np.random.default_rng(seed).choice(pool, min(5000, len(pool)), replace=False))
    log_speed = np.full(len(r), -np.inf)
    log_speed[valid] = kde.logpdf(np.log(r[valid])) - 3 * np.log(r[valid])
    return pl["ll_dir"] + log_speed[:, None]


# ---------------------------------------------------------------- metrics
def id_metrics(lls, tasks):
    """lls: per-episode (T, G) log-likelihoods; tasks: true task per episode."""
    posts = [posterior(ll) for ll in lls]
    m = {"n_episodes": len(lls), "final_acc": float(np.mean([p[-1].argmax() == k for p, k in zip(posts, tasks)]))}
    for th in THETAS:
        frac, steps = [], []
        for p, k in zip(posts, tasks):
            below = np.flatnonzero(p[:, k] < th)
            t = 0 if len(below) == 0 else below[-1] + 1        # first step from which P(true) stays >= th
            steps.append(t + 1 if t < len(p) else np.nan)
            frac.append((t + 1) / len(p) if t < len(p) else np.nan)
        frac, steps = np.array(frac), np.array(steps)
        m[f"id{th}"] = dict(rate=float(np.mean(~np.isnan(frac))), median_frac=float(np.nanmedian(frac)),
                            mean_frac_never1=float(np.mean(np.nan_to_num(frac, nan=1.0))),
                            median_steps=float(np.nanmedian(steps)), per_episode_frac=frac.tolist())
    dec = []
    for th in DECISION_THETAS:
        ok, when = [], []
        for p, k in zip(posts, tasks):
            hit = np.flatnonzero(p.max(1) >= th)
            t = hit[0] if len(hit) else len(p) - 1            # never confident: decide at the end
            ok.append(p[t].argmax() == k)
            when.append((t + 1) / len(p))
        dec.append(dict(theta=th, acc=float(np.mean(ok)), mean_frac=float(np.mean(when))))
    m["decision"] = dec
    m["p_true_vs_frac"] = np.mean([np.interp(FRACS, (np.arange(len(p)) + 1) / len(p), p[:, k])
                                   for p, k in zip(posts, tasks)], 0).tolist()
    G = lls[0].shape[1]
    conf = np.zeros((G, G), int)
    for p, k in zip(posts, tasks):
        conf[k, p[-1].argmax()] += 1
    m["confusion_final"] = conf.tolist()
    return m


def log_evidence(lls, masks):
    """Per episode: log sum_g (1/G) prod_{t in mask} P(a_t | g), and its total per evaluated step."""
    ev = np.array([logsumexp(ll[m].sum(0)) - np.log(ll.shape[1]) for ll, m in zip(lls, masks)])
    n = np.array([m.sum() for m in masks])
    return ev, n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/processed/libero_goal.npz")
    ap.add_argument("--planner", nargs="+", default=["results/planner_loglik.npz"],
                    help="planner fits; each episode is evaluated with the fit that held it out (cross-validation)")
    ap.add_argument("--vla", nargs="*", default=[],
                    help="NAME=DIR[,DIR...] of openvla_score.py outputs (several dirs: one per cross-validation fold)")
    ap.add_argument("--tau-from", nargs="*", default=[],
                    help="NAME=DIR: fit NAME's temperature on the scored episodes in DIR outside the fixed test split")
    ap.add_argument("--tau", nargs="*", default=[],
                    help="NAME=VALUE: a temperature fitted elsewhere (e.g. on LIBERO-Goal validation, for LIBERO-90)")
    ap.add_argument("--out", default="results/metrics.json")
    args = ap.parse_args()

    d = dict(np.load(args.data))
    keep = np.unique(d["ep_task"])  # a goal without any episode (LIBERO-90: every replay failed) is dropped for all models
    if len(keep) < len(d["tasks"]):
        print("goals without episodes, left out:", [str(t) for k, t in enumerate(d["tasks"]) if k not in keep])
    tasks = [str(d["tasks"][k]) for k in keep]
    offs, lens, task = d["ep_offset"], d["ep_len"], np.searchsorted(keep, d["ep_task"])
    tau_dirs = dict(kv.split("=", 1) for kv in args.tau_from)
    fixed_tau = {k: float(v) for k, v in (kv.split("=", 1) for kv in args.tau)}

    # planner: each episode gets the likelihoods of the fit that held it out
    pls = [dict(np.load(p)) for p in args.planner]
    for p in pls:
        p["ll_dir"], p["ll_grip"] = p["ll_dir"][:, keep], p["ll_grip"][:, keep]
    held = {}
    for j, p in enumerate(pls):
        for i in np.flatnonzero(p.get("ep_split", d["ep_split"]) == 1):
            held.setdefault(int(i), j)
    # OpenVLA: every scored episode, with the action statistics its tokens were made with
    vla = {}
    for kv in args.vla:
        name, dirs = kv.split("=", 1)
        vla[name] = {}
        for dd in dirs.split(","):
            stats = json.load(open(os.path.join(dd, "meta.json")))["norm_stats"]
            for i, f in vla_files(dd).items():
                vla[name].setdefault(i, (f, stats))
    eps = [i for i in sorted(held) if all(i in v for v in vla.values())]  # OpenVLA scoring may still be running
    print(f"{len(eps)} held-out episodes scored by every model")
    sl = {i: slice(offs[i], offs[i] + lens[i]) for i in eps}
    ep_task = [int(task[i]) for i in eps]

    dens = [planner_translation_density({**d, "ep_split": p.get("ep_split", d["ep_split"])}, p) for p in pls]
    P = {i: pls[held[i]] for i in eps}
    plan_ll = [(P[i]["ll_dir"] + P[i]["ll_grip"])[sl[i]] for i in eps]
    plan_trans = [dens[held[i]][sl[i]] for i in eps]
    plan_grip = [P[i]["ll_grip"][sl[i]] for i in eps]
    results = {"episodes": eps, "tasks": tasks, "models": {"planner": id_metrics(plan_ll, ep_task)}}
    # calibrated posterior: lambda fitted per planner fit on that fit's own training episodes
    lams = []
    for p in pls:
        train = np.flatnonzero(p.get("ep_split", d["ep_split"]) == 0)
        full = p["ll_dir"] + p["ll_grip"]
        lams.append(fit_lambda([full[offs[i]:offs[i] + lens[i]] for i in train], task[train]))
    results["models"]["planner"]["calibrated"] = id_metrics([lams[held[i]] * ll for i, ll in zip(eps, plan_ll)],
                                                            ep_task)
    results["models"]["planner"]["lambda"] = lams
    print("planner posterior temperature lambda per fit:", np.round(lams, 3))

    for name, files in vla.items():
        taus = {"tau1": 1.0}
        if name in tau_dirs:
            tau, n_fit, ll1, llt = fit_tau(tau_dirs[name], [i for i in range(len(lens)) if d["ep_split"][i] != 1],
                                           d["ep_task"])  # logit columns: every goal of the scored file
            taus["taufit"] = tau
            print(f"{name}: temperature {tau:.3f} fitted on {n_fit} episodes "
                  f"(true-task log-lik/step {ll1:.3f} at tau=1 -> {llt:.3f})")
        elif name in fixed_tau:
            taus["taufit"] = fixed_tau[name]
        # evidence is compared on the steps both models describe in OpenVLA's bins: translation not clipped to an edge
        # bin and not (near) zero; bin volume from the statistics each episode was tokenized with
        masks, log_vol = [], []
        for i in eps:
            norm, lv = norm_actions(d["action"][sl[i]], files[i][1])
            masks.append(P[i]["valid"][sl[i]] & (np.abs(norm) < 1).all(1))
            log_vol.append(lv)
        for tname, tau in taus.items():
            lp = [vla_logp(files[i][0], tau)[:, keep] for i in eps]           # (T, G, 7)
            m = id_metrics([x.sum(-1) for x in lp], ep_task)                  # full 7-D action
            m["tau"] = tau
            m["trans_grip"] = id_metrics([x[..., [0, 1, 2, 6]].sum(-1) for x in lp], ep_task)
            if name in tau_dirs:  # calibrated posterior: lambda fitted on the same non-test episodes as tau
                fit_files = vla_files(tau_dirs[name])
                fit_eps = [i for i in fit_files if d["ep_split"][i] != 1]
                lam = fit_lambda([vla_logp(fit_files[i], tau)[:, keep].sum(-1) for i in fit_eps], task[fit_eps])
                m["calibrated"] = id_metrics([lam * x.sum(-1) for x in lp], ep_task)
                m["lambda"] = lam
                print(f"{name}_{tname}: posterior temperature lambda {lam:.3f}")
            ev = {}
            for part, vla_ll, pl_ll in (
                    ("translation", [x[..., :3].sum(-1) for x in lp], [t + v for t, v in zip(plan_trans, log_vol)]),
                    ("translation+gripper", [x[..., [0, 1, 2, 6]].sum(-1) for x in lp],
                     [t + v + g for t, v, g in zip(plan_trans, log_vol, plan_grip)])):
                e_v, n = log_evidence(vla_ll, masks)
                e_p, _ = log_evidence(pl_ll, masks)
                true_v = np.array([vla_ll[j][masks[j], k].sum() for j, k in enumerate(ep_task)])
                true_p = np.array([pl_ll[j][masks[j], k].sum() for j, k in enumerate(ep_task)])
                ev[part] = dict(steps=int(n.sum()), frac_steps=float(n.sum() / sum(lens[i] for i in eps)),
                                vla_per_step=float(e_v.sum() / n.sum()), planner_per_step=float(e_p.sum() / n.sum()),
                                log_bayes_factor_vla_vs_planner=float(e_v.sum() - e_p.sum()),
                                episodes_favoring_vla=float(np.mean(e_v > e_p)),
                                vla_true_task_per_step=float(true_v.sum() / n.sum()),
                                planner_true_task_per_step=float(true_p.sum() / n.sum()),
                                uniform_bins_per_step=float(-np.log(N_BINS) * (3 if part == "translation" else 4)),
                                per_episode_vla=e_v.tolist(), per_episode_planner=e_p.tolist(), per_episode_n=n.tolist())
            m["evidence"] = ev
            results["models"][f"{name}_{tname}"] = m

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f)
    print("wrote", args.out)

    print(f"\n{'model':26s} {'final':>6s} {'id@.9':>6s} {'t@.9':>6s} {'id@.99':>6s} {'t@.99':>6s}   commit@.9 acc/frac")
    for k, m in results["models"].items():
        rows = [(k, m)] + [(f"{k} ({v})", m[v]) for v in ("trans_grip", "calibrated") if v in m]
        for label, mm in rows:
            c9 = next(e for e in mm["decision"] if e["theta"] == 0.9)
            print(f"{label:26s} {mm['final_acc']:6.2f} {mm['id0.9']['rate']:6.2f} {mm['id0.9']['median_frac']:6.2f} "
                  f"{mm['id0.99']['rate']:6.2f} {mm['id0.99']['median_frac']:6.2f}   {c9['acc']:.2f} / {c9['mean_frac']:.2f}")
    for k, m in results["models"].items():
        for part, e in m.get("evidence", {}).items():
            print(f"{k:26s} evidence[{part}] per step: VLA {e['vla_per_step']:.3f}  planner {e['planner_per_step']:.3f}  "
                  f"(uniform {e['uniform_bins_per_step']:.2f}); log BF(VLA:planner) {e['log_bayes_factor_vla_vs_planner']:.0f}; "
                  f"{e['episodes_favoring_vla']:.2f} of episodes favor VLA; {e['frac_steps']:.2f} of steps")


if __name__ == "__main__":
    main()
