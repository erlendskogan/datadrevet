"""Part 3 diagnostic, as pre-registered in predictions/diagnostic_plan.md.

1) Double Q-learning (tuned config otherwise), Setting B, seeds 0-9, same held-out episodes.
2) Value audit of the 10 main Q-learning B agents against the optimal Q* (value iteration).

Output: runs/diag/*.json.gz, results/diagnostic.json
Run: python3 09_diagnostic.py   (after 02_main.py; about 1 min)
"""
from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np

from analysis_lib import load_model, load_runs
from common import GAMMA, RESULTS, RUNS, TRAIN_SEEDS, dump, env_kwargs
from dp import value_iteration
from mazeenv import MazeEnv
from runlib import train_run


def job(seed):
    cfg = {**json.load(open(RESULTS / "tuning.json"))["chosen"]["qlearning"]["config"], "double": True}
    res, _ = train_run("qlearning", cfg, "B", seed, save_dir=RUNS / "diag", tag="double")
    return seed, res["final"]["greedy"]["success"], res["final"]["greedy"]["route_long"]


def main():
    with Pool(10) as p:
        p.map(job, TRAIN_SEEDS)
    dq = load_runs("diag", "qlearning", "B", "double")
    q = load_runs("main", "qlearning", "B")
    env = MazeEnv(**env_kwargs("B"))
    _, Qstar = value_iteration(env, GAMMA)
    audit = []
    for r in q:
        mdl = load_model("main", "qlearning", "B", r["seed"])
        dU, dR, nU, nR = [], [], [], []
        for ph in range(env.period):
            sid = env.state_id(env.start, ph)
            dU.append(mdl["Q"][sid, 1] - Qstar[(env.start, ph)][1])
            dR.append(mdl["Q"][sid, 2] - Qstar[(env.start, ph)][2])
        post = [e for e in r["episodes"] if e[0] > 10_000]
        long_post = float(np.mean([e[4] == "long" for e in post]))
        # updates of the long-route row-1 states vs the short-route corridor states
        N = mdl["N"].reshape(env.H, env.W, env.period, 5).sum(axis=(2, 3))
        audit.append({"seed": r["seed"], "heldout_long": r["final"]["greedy"]["route_long"],
                      "heldout_success": r["final"]["greedy"]["success"],
                      "dQ_start_UP": float(np.mean(dU)), "dQ_start_RIGHT": float(np.mean(dR)),
                      "post_decay_train_long_share": long_post,
                      "updates_row1_total": int(N[1].sum()), "updates_row3_total": int(N[3].sum())})
    q_long = float(np.mean([r["final"]["greedy"]["route_long"] for r in q]))
    dq_long = float(np.mean([r["final"]["greedy"]["route_long"] for r in dq]))
    short_seeds = [a for a in audit if a["heldout_long"] < 0.5]
    h1 = (dq_long - q_long >= 0.3) and (np.mean([a["dQ_start_RIGHT"] for a in audit]) > 0.02)
    h2 = (abs(dq_long - q_long) < 0.15 and len(short_seeds) > 0
          and np.mean([a["dQ_start_UP"] for a in short_seeds]) < -0.05
          and np.mean([a["post_decay_train_long_share"] for a in short_seeds]) < 0.05)
    out = {"q_long_mean": q_long, "doubleq_long_mean": dq_long,
           "q_success_mean": float(np.mean([r["final"]["greedy"]["success"] for r in q])),
           "doubleq_success_mean": float(np.mean([r["final"]["greedy"]["success"] for r in dq])),
           "doubleq_per_seed": [{"seed": r["seed"], "success": r["final"]["greedy"]["success"],
                                 "long": r["final"]["greedy"]["route_long"], "failure": r["final"]["greedy"]["failure"],
                                 "timeout": r["final"]["greedy"]["timeout"], "source": r["_path"]} for r in dq],
           "audit": audit,
           "mean_dQ_start_RIGHT_all": float(np.mean([a["dQ_start_RIGHT"] for a in audit])),
           "mean_dQ_start_UP_short_seeds": float(np.mean([a["dQ_start_UP"] for a in short_seeds])) if short_seeds else None,
           "mean_post_decay_long_short_seeds": float(np.mean([a["post_decay_train_long_share"] for a in short_seeds])) if short_seeds else None,
           "verdict": "H1 supported" if h1 and not h2 else "H2 supported" if h2 and not h1 else "inconclusive"}
    dump(out, RESULTS / "diagnostic.json")
    print(json.dumps({k: v for k, v in out.items() if k not in ("audit", "doubleq_per_seed")}, indent=1))
    for a in audit:
        print(a)
    for d in out["doubleq_per_seed"]:
        print(d)


if __name__ == "__main__":
    main()
