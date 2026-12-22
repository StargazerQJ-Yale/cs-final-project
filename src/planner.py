"""Step 2: noisy goal-directed planner (Boltzmann-rational choice of movement direction).

Each task is a plan: an ordered list of waypoints for the end effector. The operator heads for the current
waypoint w and picks a direction u with
    P(u | x, g) = eps / (4 pi) + (1 - eps) * vMF(u; mean = unit(w - x), kappa(d)),   kappa(d) = beta * d / (d + d0)
i.e. P(u) ∝ exp(kappa * cos(angle between u and the waypoint)), plus a lapse rate of random directions.
kappa falls off near the waypoint (distance d), where "toward the goal" stops being well defined.

The gripper command is goal-directed too: each phase says whether the gripper should be open, closed
(carrying), or "grasp" (open until within r of the waypoint, then closed). A command that disagrees with
the plan is a lapse with probability eps_g.

The observer tracks the phase under each hypothesis g from the scene: a phase ends when the object it is
about starts to move (or the drawer is mostly open). Waypoints are learned from training demos only: the mean
end-effector position at each phase-ending event, relative to the initial position of an anchor object.

Speed and rotation get task-independent models later (they cancel in the posterior over g and are only
needed for log evidence).

Fitted on training episodes only (ep_split == 0; with --fold k, every episode outside cross-validation fold k).
Output: results/planner_loglik.npz with, for every step and task g,
  ll_dir  = log P(direction_t | s_t, g)   (0 where the action has no translation; see `valid`)
  ll_grip = log P(gripper_t | s_t, g)
"""
import argparse
import os

import numpy as np
from scipy.optimize import minimize

BOWL, CHEESE, WINE, PLATE = range(4)          # data["object_names"] order
TOP, MID, BOTTOM, KNOB = range(4)             # data["artic_names"] order
MOVED = 0.01                                  # 1 cm for objects and drawers
KNOB_MOVED = 0.05                             # rad
LIFTED = 0.02                                 # m an object rises when picked up
DRAWER_OPEN = 0.12                            # m; drawers end about 0.155 m open in the demos

# Each phase: (phase-ending event, anchor object for the waypoint, gripper plan).
# Events: ("obj", i, thr) object moved, ("lift", i, thr) object raised, ("art", j, thr) joint moved, ("end",) end of episode.
# Gripper plans: "open", "closed", "grasp" (closed within r of the waypoint), "release" (open within r).
PICK_PLACE = lambda obj, target: [(("obj", obj, MOVED), obj, "grasp"), (("end",), target, "release")]
PLANS = {
    "open the middle drawer of the cabinet": [(("art", MID, MOVED), None, "open"), (("end",), None, "open")],
    "open the top drawer and put the bowl inside": [(("art", TOP, MOVED), None, "open"),
                                                    (("art", TOP, DRAWER_OPEN), None, "open"),
                                                    (("obj", BOWL, MOVED), BOWL, "grasp"), (("end",), None, "release")],
    "push the plate to the front of the stove": [(("obj", PLATE, MOVED), PLATE, "open"), (("end",), None, "open")],
    "put the bowl on the plate": PICK_PLACE(BOWL, PLATE),
    "put the bowl on the stove": PICK_PLACE(BOWL, None),
    "put the bowl on top of the cabinet": PICK_PLACE(BOWL, None),
    "put the cream cheese in the bowl": PICK_PLACE(CHEESE, BOWL),
    "put the wine bottle on the rack": PICK_PLACE(WINE, None),
    "put the wine bottle on top of the cabinet": PICK_PLACE(WINE, None),
    "turn on the stove": [(("art", KNOB, KNOB_MOVED), None, "grasp"), (("end",), None, "closed")],
}

# Second test bed (src/regen_libero90.py, src/prepare_libero90.py): plans written with object / joint names, resolved
# against each dataset's object_names / artic_names. A drawer that is already open has its contents placed, then (for
# "... and close it") the phase ends when the drawer starts to move and the last phase pushes it shut.
BOWL90, WINE90 = "akita_black_bowl_1", "wine_bottle_1"
WHITE = lambda lvl: f"white_cabinet_1_{lvl}_level"
WOOD_TOP = "wooden_cabinet_1_top_level"
PUT_IN_AND_CLOSE = lambda obj, drawer: [(("obj", obj, MOVED), obj, "grasp"), (("art", drawer, MOVED), None, "release"),
                                        (("end",), None, "open")]
PLANS_90 = {
    "KITCHEN_SCENE4": {
        "close the bottom drawer of the cabinet": [(("art", WHITE("bottom"), MOVED), None, "open"), (("end",), None, "open")],
        "close the bottom drawer of the cabinet and open the top drawer": [
            (("art", WHITE("bottom"), MOVED), None, "open"), (("art", WHITE("top"), MOVED), None, "open"),
            (("end",), None, "open")],
        "put the black bowl in the bottom drawer of the cabinet": PICK_PLACE(BOWL90, None),
        "put the black bowl on top of the cabinet": PICK_PLACE(BOWL90, None),
        "put the wine bottle in the bottom drawer of the cabinet": PICK_PLACE(WINE90, None),
        "put the wine bottle on the wine rack": PICK_PLACE(WINE90, None),
    },
    "KITCHEN_SCENE10": {
        "close the top drawer of the cabinet": [(("art", WOOD_TOP, MOVED), None, "open"), (("end",), None, "open")],
        "close the top drawer of the cabinet and put the black bowl on top of it": [
            (("art", WOOD_TOP, MOVED), None, "open"), (("obj", BOWL90, MOVED), BOWL90, "grasp"),
            (("end",), None, "release")],
        "put the black bowl in the top drawer of the cabinet": PICK_PLACE(BOWL90, None),
        "put the butter at the back in the top drawer of the cabinet and close it": PUT_IN_AND_CLOSE("butter_2", WOOD_TOP),
        "put the butter at the front in the top drawer of the cabinet and close it": PUT_IN_AND_CLOSE("butter_1", WOOD_TOP),
        "put the chocolate pudding in the top drawer of the cabinet and close it":
            PUT_IN_AND_CLOSE("chocolate_pudding_1", WOOD_TOP),
    },
    # tall boxes and bottles settle by more than 1 cm in the first steps, so the grasp phase ends when the object is lifted
    "LIVING_ROOM_SCENE2": {f"pick up the {o.replace('_', ' ')} and put it in the basket":
                           [(("lift", f"{o}_1", LIFTED), f"{o}_1", "grasp"), (("end",), "basket_1", "release")]
                           for o in ("alphabet_soup", "butter", "milk", "orange_juice", "tomato_sauce")},
    # bowls 1, 2, 3 are the front, middle and back bowl (LIBERO's bddl goals)
    "KITCHEN_SCENE2": {
        "open the top drawer of the cabinet": [(("art", WOOD_TOP, MOVED), None, "open"), (("end",), None, "open")],
        "put the black bowl at the back on the plate": PICK_PLACE("akita_black_bowl_3", "plate_1"),
        "put the black bowl at the front on the plate": PICK_PLACE("akita_black_bowl_1", "plate_1"),
        "put the middle black bowl on the plate": PICK_PLACE("akita_black_bowl_2", "plate_1"),
        "put the middle black bowl on top of the cabinet": PICK_PLACE("akita_black_bowl_2", None),
        "stack the black bowl at the front on the black bowl in the middle":
            PICK_PLACE("akita_black_bowl_1", "akita_black_bowl_2"),
        "stack the middle black bowl on the back black bowl": PICK_PLACE("akita_black_bowl_2", "akita_black_bowl_3"),
    },
    "KITCHEN_SCENE9": {
        "put the frying pan on the cabinet shelf": PICK_PLACE("chefmate_8_frypan_1", None),
        "put the frying pan on top of the cabinet": PICK_PLACE("chefmate_8_frypan_1", None),
        "put the frying pan under the cabinet shelf": PICK_PLACE("chefmate_8_frypan_1", None),
        "put the white bowl on top of the cabinet": PICK_PLACE("white_bowl_1", None),
        "turn on the stove": [(("art", "flat_stove_1_button", KNOB_MOVED), None, "grasp"), (("end",), None, "closed")],
        "turn on the stove and put the frying pan on it": [
            (("art", "flat_stove_1_button", KNOB_MOVED), None, "grasp"),
            (("obj", "chefmate_8_frypan_1", MOVED), "chefmate_8_frypan_1", "grasp"), (("end",), None, "release")],
    },
    "LIVING_ROOM_SCENE3": {f"pick up the {o.replace('_', ' ')} and put it in the tray":
                           [(("lift", f"{o}_1", LIFTED), f"{o}_1", "grasp"), (("end",), "wooden_tray_1", "release")]
                           for o in ("alphabet_soup", "butter", "cream_cheese", "ketchup", "tomato_sauce")},
    # the caddy is a fixture, so its compartments are world-frame targets
    "STUDY_SCENE3": {
        **{f"pick up the book and place it in the {side} compartment of the caddy":
           [(("lift", "black_book_1", LIFTED), "black_book_1", "grasp"), (("end",), None, "release")]
           for side in ("front", "left", "right")},
        **{f"pick up the {name} mug and place it to the right of the caddy":
           [(("lift", f"{obj}_1", LIFTED), f"{obj}_1", "grasp"), (("end",), None, "release")]
           for name, obj in (("red", "red_coffee_mug"), ("white", "porcelain_mug"))},
    },
}


def resolve(plan, object_names, artic_names):
    """A plan written with names -> the index form used below (plans already using indices pass through)."""
    obj = {str(n).removesuffix("_joint0"): i for i, n in enumerate(object_names)}
    art = {str(n): j for j, n in enumerate(artic_names)}
    out = []
    for ev, anchor, grip in plan:
        if ev[0] in ("obj", "lift", "art") and isinstance(ev[1], str):
            ev = (ev[0], (art if ev[0] == "art" else obj)[ev[1]], ev[2])
        if isinstance(anchor, str):
            anchor = obj[anchor]
        out.append((ev, anchor, grip))
    return out


def episodes(d):
    for i, (o, n) in enumerate(zip(d["ep_offset"], d["ep_len"])):
        yield i, slice(o, o + n)


def event_steps(obj, art, plan):
    """Step at which each non-final phase ends (len(plan) - 1 values; T if it never happens)."""
    T, t0, out = len(obj), 0, []
    for ev, *_ in plan[:-1]:
        if ev[0] == "obj":
            hit = np.linalg.norm(obj[:, ev[1]] - obj[0, ev[1]], axis=1) > ev[2]
        elif ev[0] == "lift":
            hit = obj[:, ev[1], 2] - obj[0, ev[1], 2] > ev[2]
        else:
            hit = np.abs(art[:, ev[1]] - art[0, ev[1]]) > ev[2]
        later = np.flatnonzero(hit[t0:])
        t0 = t0 + later[0] if len(later) else T
        out.append(t0)
    return np.array(out, int)


def fit_waypoints(d, plans):
    """Per task, per phase: mean end-effector offset from the anchor's initial position, over training demos."""
    wps = []
    for k, plan in enumerate(plans):
        offs = [[] for _ in plan]
        for i, s in episodes(d):
            if d["ep_task"][i] != k or d["ep_split"][i] != 0:
                continue
            ee, obj = d["ee_pos"][s], d["obj_pos"][s]
            ev = list(event_steps(obj, d["artic"][s], plan)) + [len(ee) - 1]
            for p, ((_, anchor, _), t) in enumerate(zip(plan, ev)):
                if t < len(ee):
                    offs[p].append(ee[t] - (obj[0, anchor] if anchor is not None else 0))
        # a task without training demos (LIBERO-90: every replay failed) gets NaN; evaluate.py drops such goals
        wps.append([np.mean(o, 0) if o else np.full(3, np.nan) for o in offs])
    return wps


def goal_geometry(ee, obj, art, plan, wp):
    """Unit direction to the active waypoint, its distance, and the active phase, for every step, under one plan."""
    ev = event_steps(obj, art, plan)
    phase = (np.arange(len(ee))[:, None] >= ev[None]).sum(1)
    W = np.stack([wp[p] + (obj[0, plan[p][1]] if plan[p][1] is not None else 0) for p in range(len(plan))])
    v = W[phase] - ee
    dist = np.linalg.norm(v, axis=1)
    return v / np.maximum(dist, 1e-9)[:, None], dist, phase


def planned_closed(spec, dist, r):
    """Whether the plan wants the gripper closed, given each step's gripper plan and distance to the waypoint."""
    near = dist < r
    return (spec == "closed") | ((spec == "grasp") & near) | ((spec == "release") & ~near)


def log_dir_lik(cos, dist, beta, d0, eps):
    """log[eps/4pi + (1-eps) vMF], vMF on S^2: kappa / (2 pi (1 - e^{-2 kappa})) * exp(kappa (cos - 1))."""
    kappa = np.maximum(beta * dist / (dist + d0), 1e-6)
    log_vmf = np.log(kappa) - np.log(2 * np.pi) - np.log(-np.expm1(-2 * kappa)) + kappa * (cos - 1)
    return np.logaddexp(np.log(eps / (4 * np.pi)), np.log1p(-eps) + log_vmf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/libero_goal.npz")
    ap.add_argument("--out", default="results/planner_loglik.npz")
    ap.add_argument("--fold", type=int, help="cross-validation fold to hold out (src/folds.py; fold 0 = the test split)")
    ap.add_argument("--scene", help="a LIBERO-90 scene in PLANS_90 (with --data from src/prepare_libero90.py)")
    args = ap.parse_args()

    d = dict(np.load(args.data))
    if args.fold is not None:
        from folds import fold_split
        d["ep_split"] = fold_split(d, args.fold)
    tasks = [str(t) for t in d["tasks"]]
    plans = [resolve((PLANS_90[args.scene] if args.scene else PLANS)[t], d["object_names"], d["artic_names"])
             for t in tasks]
    wps = fit_waypoints(d, plans)

    u = d["action"][:, :3].astype(np.float64)
    speed = np.linalg.norm(u, axis=1)
    valid = speed > 1e-3
    uhat = u / np.maximum(speed, 1e-9)[:, None]

    N, G = len(u), len(tasks)
    cos, dist = np.zeros((N, G)), np.zeros((N, G))
    spec = np.empty((N, G), dtype=object)
    for i, s in episodes(d):
        for g in range(G):
            mu, dd, ph = goal_geometry(d["ee_pos"][s], d["obj_pos"][s], d["artic"][s], plans[g], wps[g])
            cos[s, g], dist[s, g] = (mu * uhat[s]).sum(1), dd
            spec[s, g] = np.array([plans[g][p][2] for p in ph], dtype=object)

    rows = np.arange(N)
    step_task = np.repeat(d["ep_task"], d["ep_len"])
    train = np.repeat(d["ep_split"], d["ep_len"]) == 0
    fit = valid & train
    c_true, d_true = cos[rows, step_task][fit], dist[rows, step_task][fit]

    # Direction: maximum likelihood for (beta, d0, eps) on training steps under the true task
    def nll(th):
        return -log_dir_lik(c_true, d_true, np.exp(th[0]), np.exp(th[1]), 1 / (1 + np.exp(-th[2]))).mean()

    res = minimize(nll, x0=[np.log(5.0), np.log(0.03), -2.0], method="Nelder-Mead",
                   options=dict(xatol=1e-4, fatol=1e-6, maxiter=2000))
    beta, d0, eps = np.exp(res.x[0]), np.exp(res.x[1]), 1 / (1 + np.exp(-res.x[2]))
    print(f"direction fit on {fit.sum()} training steps: beta={beta:.2f}  d0={d0 * 100:.1f} cm  lapse={eps:.3f}  "
          f"mean log-lik/step={-res.fun:.3f} nats (uniform direction = {-np.log(4 * np.pi):.3f})")

    # Gripper: grid over r; eps_g is then the mismatch rate (its closed-form MLE)
    closed = d["action"][:, 6] > 0
    best = None
    for r in np.arange(0.01, 0.201, 0.005):
        miss = (planned_closed(spec[rows, step_task][train], dist[rows, step_task][train], r) != closed[train]).mean()
        miss = np.clip(miss, 1e-4, 0.5)
        ll = (1 - miss) * np.log1p(-miss) + miss * np.log(miss)
        if best is None or ll > best[0]:
            best = (ll, r, miss)
    _, r_grip, eps_g = best
    print(f"gripper fit on {train.sum()} training steps: r={r_grip * 100:.1f} cm  eps_g={eps_g:.3f}")

    ll_dir = np.where(valid[:, None], log_dir_lik(cos, dist, beta, d0, eps), 0.0)
    agree = planned_closed(spec, dist, r_grip) == closed[:, None]
    ll_grip = np.where(agree, np.log1p(-eps_g), np.log(eps_g))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, ll_dir=ll_dir.astype(np.float32), ll_grip=ll_grip.astype(np.float32), valid=valid,
                        ep_split=d["ep_split"],
                        cos=cos.astype(np.float32), dist=dist.astype(np.float32),
                        beta=beta, d0=d0, eps=eps, r_grip=r_grip, eps_g=eps_g,
                        waypoints=np.concatenate([np.stack(w) for w in wps]),
                        waypoint_task=np.concatenate([[k] * len(w) for k, w in enumerate(wps)]))
    print("wrote", args.out)

    # Quick sanity check; the full metrics come in step 3
    for label, ll in (("direction only", ll_dir), ("direction + gripper", ll_dir + ll_grip)):
        for split, name in ((0, "train"), (1, "test")):
            final_ok, t90 = [], []
            for i, s in episodes(d):
                if d["ep_split"][i] != split:
                    continue
                lp = np.cumsum(ll[s], 0)
                post = np.exp(lp - lp.max(1, keepdims=True))
                post /= post.sum(1, keepdims=True)
                k = d["ep_task"][i]
                final_ok.append(post[-1].argmax() == k)
                hit = np.flatnonzero(post[:, k] >= 0.9)
                t90.append(hit[0] + 1 if len(hit) else np.nan)
            t90 = np.array(t90)
            print(f"{label:20s} {name:5s}: final argmax correct {np.mean(final_ok):.3f}; reaches P(true) >= 0.9 in "
                  f"{np.mean(~np.isnan(t90)):.3f} of episodes, median step {np.nanmedian(t90):.0f}")


if __name__ == "__main__":
    main()
