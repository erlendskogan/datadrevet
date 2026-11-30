"""Confirmatory run (post hoc, after Part 3): is the Part 3 winner real or selected on held-out noise?

Part 3 showed PPO with ent_coef=0.1 at 5/5 seeds with success 1.0 in B (and Q-learning's best Part 3 variant was a
constant epsilon of 0.3, 0.89). Choosing a recommendation from those held-out
results would break comparison rule 7, so the candidate is re-trained on FRESH training seeds (10-19) and evaluated
on FRESH evaluation episodes (40000-40199) that no earlier decision has seen, next to the tuned PPO, tuned
Q-learning and Q-learning with constant epsilon 0.3 (the best Q-learning variant of Part 3) on the same fresh seeds. B agents are also evaluated on the unseen maps (D1, D2).

Output: runs/confirm/*.json.gz, results/confirm.json
Run: python3 10_confirm.py   (about 4 min)
"""
from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np

from analysis_lib import agg, load_runs
from common import RESULTS, RUNS, dump

SEEDS = list(range(10, 20))
EVAL = list(range(40_000, 40_200))


def configs():
    ch = json.load(open(RESULTS / "tuning.json"))["chosen"]
    return {"ppo_ent0.1": ("ppo", {**ch["ppo"]["config"], "ent_coef": 0.1}),
            "ppo_tuned": ("ppo", ch["ppo"]["config"]),
            "q_tuned": ("qlearning", ch["qlearning"]["config"]),
            "q_eps0.3": ("qlearning", {**ch["qlearning"]["config"], "eps_kind": "const", "eps_end": 0.3}),
            # added after the pre-registered coverage probe (predictions/coverage_probe_plan.md) triggered the
            # recommendation's change condition; confirmed on the same fresh seeds as the PPO winner
            "q_q0opt": ("qlearning", {**ch["qlearning"]["config"], "q_init": 1.0})}


def job(args):
    name, seed = args
    algo, cfg = configs()[name]
    from runlib import train_run
    tag = name.replace("_", "-").replace(".", "p")
    if (RUNS / "confirm" / f"{algo}_B_s{seed}_{tag}.json.gz").exists():
        return name, seed, "exists"
    res, _ = train_run(algo, cfg, "B", seed, final_seeds=EVAL, d_eval=True, final_trace=False,
                       save_dir=RUNS / "confirm", tag=name.replace("_", "-").replace(".", "p"))
    return name, seed, res["final"]["greedy"]["success"]


def main():
    jobs = [(n, s) for n in configs() for s in SEEDS]
    jobs.sort(key=lambda j: not j[0].startswith("ppo"))
    with Pool(11) as p:
        for o in p.imap_unordered(job, jobs):
            print(o, flush=True)
    out = {"train_seeds": SEEDS, "eval_seeds": [EVAL[0], EVAL[-1]]}
    for name, (algo, cfg) in configs().items():
        rs = load_runs("confirm", algo, "B", name.replace("_", "-").replace(".", "p"))
        d = {"config": cfg, "sources": [r["_path"] for r in rs]}
        for key in ["greedy", "greedy@unseen_flip", "greedy@unseen_rot"] + (["sampled"] if algo == "ppo" else []):
            d[key] = {m: agg([r["final"][key][m] for r in rs]) for m in
                      ["success", "failure", "timeout", "route_long", "len_success"]}
            d[key]["per_seed_success"] = [r["final"][key]["success"] for r in rs]
        d["curve25k"] = agg([[c["success"] for c in r["curve"] if c["t"] == 25_000][0] for r in rs])
        d["train_wall_s"] = agg([r["train_wall_s"] for r in rs])
        out[name] = d
        print(name, {k: (round(v["success"]["mean"], 3), round(v["success"]["sd"], 3), round(v["failure"]["mean"], 3))
                     for k, v in d.items() if isinstance(v, dict) and "success" in v})
    dump(out, RESULTS / "confirm.json")


if __name__ == "__main__":
    main()
