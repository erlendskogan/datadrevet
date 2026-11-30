"""Hyperparameter search with the same allowance for both algorithms (comparison rules 6 and 7).

12 configurations per algorithm, drawn at random (seeded) from fixed grids; each trained at the full budget
with the 3 tuning seeds in Setting B; scored only on the 100 validation episodes (seeds 20000-20099), never on
the held-out test episodes. Selection rule (same for both): highest mean final validation success; among configs
within 0.01 of the best, the highest area under the validation learning curve (learning speed).

Output: results/tuning.json (all configs and scores, the chosen configs), runs/tune/*.json.gz
Run: python3 01_tune.py   (about 10 min on 11 worker processes)
"""
from __future__ import annotations

import itertools
import time
from multiprocessing import Pool

import numpy as np

from common import BUDGET, RESULTS, RUNS, TUNE_SEEDS, VALID_EVAL_SEEDS, dump, software_versions
from runlib import train_run

N_CONFIGS = 12
GRIDS = {
    "qlearning": {
        "alpha": [0.05, 0.1, 0.2, 0.3, 0.5],
        "eps_frac": [0.1, 0.25, 0.5, 0.75],
        "eps_end": [0.01, 0.05, 0.1],
    },
    "ppo": {
        "lr": [1e-4, 3e-4, 1e-3, 3e-3],
        "ent_coef": [0.0, 0.003, 0.01, 0.03],
        "n_epochs": [4, 10],
        "n_steps": [256, 1024, 2048],
    },
}
FIXED = {
    "qlearning": {"gamma": 0.99, "eps_kind": "linear", "eps_start": 1.0, "q_init": 0.0},
    "ppo": {"gamma": 0.99, "batch_size": 64, "clip": 0.2, "gae_lambda": 0.95, "vf_coef": 0.5,
            "max_grad_norm": 0.5, "hidden": 64},
}


def sample_configs(algo, n=N_CONFIGS, seed=2026):
    grid = GRIDS[algo]
    allc = [dict(zip(grid, vals)) for vals in itertools.product(*grid.values())]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(allc), size=n, replace=False)
    return [{**FIXED[algo], **allc[i]} for i in idx]


def job(args):
    algo, ci, cfg, seed = args
    res, _ = train_run(algo, cfg, "B", seed, BUDGET, curve_seeds=VALID_EVAL_SEEDS[:50],
                       final_seeds=VALID_EVAL_SEEDS, save_dir=RUNS / "tune", tag=f"c{ci}")
    return algo, ci, seed, res["final"]["greedy"]["success"], np.mean([c["success"] for c in res["curve"]]), \
        res["train_wall_s"]


def main():
    t0 = time.time()
    jobs = []
    configs = {a: sample_configs(a) for a in GRIDS}
    for algo in GRIDS:
        for ci, cfg in enumerate(configs[algo]):
            for s in TUNE_SEEDS:
                jobs.append((algo, ci, cfg, s))
    with Pool(11) as pool:
        out = pool.map(job, jobs, chunksize=1)
    table = {a: [{"config": c, "val_success": [], "val_auc": [], "train_wall_s": []} for c in configs[a]] for a in GRIDS}
    for algo, ci, s, succ, auc, wall in out:
        table[algo][ci]["val_success"].append(succ)
        table[algo][ci]["val_auc"].append(auc)
        table[algo][ci]["train_wall_s"].append(wall)
    chosen = {}
    for algo in GRIDS:
        for row in table[algo]:
            row["mean_success"] = float(np.mean(row["val_success"]))
            row["mean_auc"] = float(np.mean(row["val_auc"]))
        best = max(r["mean_success"] for r in table[algo])
        cands = [i for i, r in enumerate(table[algo]) if r["mean_success"] >= best - 0.01]
        ci = max(cands, key=lambda i: table[algo][i]["mean_auc"])
        chosen[algo] = {"index": ci, "config": table[algo][ci]["config"]}
        print(algo, "chosen", ci, table[algo][ci]["config"], table[algo][ci]["mean_success"], table[algo][ci]["mean_auc"])
    dump({"table": table, "chosen": chosen, "grids": GRIDS, "fixed": FIXED, "n_configs": N_CONFIGS,
          "tune_seeds": TUNE_SEEDS, "validation_seeds": [VALID_EVAL_SEEDS[0], VALID_EVAL_SEEDS[-1]],
          "budget": BUDGET, "wall_s": time.time() - t0, "versions": software_versions()},
         RESULTS / "tuning.json")


if __name__ == "__main__":
    main()
