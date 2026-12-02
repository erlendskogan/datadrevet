"""Low-budget test of the "below about 70k interactions" branch (pre-registered in predictions/low_budget_plan.md).

PPO with entropy 0.1 and optimistic Q-learning (Q0 = 1, epsilon decay over the first 10k interactions), Setting B,
training budgets 25k and 50k, fresh seeds 500-519, fresh evaluation episodes 60000-60199.

Output: runs/low_budget/*.json.gz, results/low_budget.json
Run: python3 18_low_budget.py   (about 1-2 min on 12 threads)
"""
from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np
import torch

from analysis_lib import load_runs
from common import RESULTS, RUNS, dump
from runlib import train_run

GROUP = "low_budget"
SEEDS = list(range(500, 520))
EVAL = list(range(60_000, 60_200))
BUDGETS = [25_000, 50_000]


def cfg(arm, budget):
    ch = json.load(open(RESULTS / "tuning.json"))["chosen"]
    if arm == "ppo-ent0p1":
        return "ppo", {**ch["ppo"]["config"], "ent_coef": 0.1}
    return "qlearning", {**ch["qlearning"]["config"], "q_init": 1.0, "eps_frac": 10_000 / budget}


def job(args):
    arm, budget, seed = args
    algo, c = cfg(arm, budget)
    train_run(algo, c, "B", seed, budget=budget, final_seeds=EVAL, save_dir=RUNS / GROUP,
              tag=f"{arm}-{budget // 1000}k")
    return args


def summary(rs):
    g = [r["final"]["greedy"] for r in rs]
    s = np.array([x["success"] for x in g])
    return {"n": len(rs), "success": float(s.mean()), "failure": float(np.mean([x["failure"] for x in g])),
            "timeout": float(np.mean([x["timeout"] for x in g])), "worst_seed_success": float(s.min()),
            "seeds_success_below_0.9": int((s < 0.9).sum()),
            "per_seed": [{"seed": r["seed"], "success": x["success"], "failure": x["failure"],
                          "timeout": x["timeout"], "source": r["_path"]} for r, x in zip(rs, g)]}


def main():
    jobs = [(a, b, s) for a in ("ppo-ent0p1", "q-q0opt") for b in BUDGETS for s in SEEDS]
    with Pool(12) as p:
        p.map(job, jobs, chunksize=1)
    out = {"plan": "predictions/low_budget_plan.md", "train_seeds": [SEEDS[0], SEEDS[-1]],
           "eval_episodes": "60000-60199"}
    for a, algo in (("ppo-ent0p1", "ppo"), ("q-q0opt", "qlearning")):
        for b in BUDGETS:
            rs = sorted(load_runs(GROUP, algo, "B", f"{a}-{b // 1000}k"), key=lambda r: r["seed"])
            assert [r["seed"] for r in rs] == SEEDS
            out[f"{a}@{b // 1000}k"] = summary(rs)
    p25 = out["ppo-ent0p1@25k"]
    keep = p25["success"] >= 0.80 and p25["failure"] <= 0.05
    out["branch_kept"] = bool(keep)
    out["decision"] = ("keep: PPO with entropy 0.1 below about 70k" if keep else
                       "replace: below about 70k interactions, neither agent is adequately supported")
    dump(out, RESULTS / "low_budget.json")
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "per_seed"} if isinstance(v, dict) else v)
                      for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
