"""Entropy probe 2 (pre-registered in predictions/entropy_probe2_plan.md): PPO with constant entropy 0.1 in Setting C.
Output: runs/probe/ppo_C_s0-4_ent0p1.json.gz, results/entropy_probe2.json"""
import json
from multiprocessing import Pool

import numpy as np

from analysis_lib import load_runs
from common import MECH_SEEDS, RESULTS, RUNS, dump
from runlib import train_run


def job(seed):
    cfg = {**json.load(open(RESULTS / "tuning.json"))["chosen"]["ppo"]["config"], "ent_coef": 0.1}
    res, _ = train_run("ppo", cfg, "C", seed, save_dir=RUNS / "probe", tag="ent0p1")
    return seed, res["final"]["greedy"]["route_long"]


def main():
    with Pool(5) as p:
        print(p.map(job, MECH_SEEDS))
    pr = load_runs("probe", "ppo", "C", "ent0p1")
    ref = [r for r in load_runs("main", "ppo", "C") if r["seed"] in MECH_SEEDS]
    g = lambda rs, k: [r["final"]["greedy"][k] for r in rs]
    out = {"ent0.1_C": {k: g(pr, k) for k in ["success", "failure", "timeout", "route_long", "len_success"]},
           "tuned_C_seeds0_4": {k: g(ref, k) for k in ["success", "failure", "timeout", "route_long", "len_success"]}}
    L = float(np.mean(out["ent0.1_C"]["route_long"]))
    out["mean_long"] = L
    out["verdict"] = "X2 favoured" if L >= 0.5 else "X1 favoured" if L <= 0.2 else "inconclusive"
    dump(out, RESULTS / "entropy_probe2.json")
    print(out["verdict"], {k: np.round(np.mean(v), 3) for k, v in out["ent0.1_C"].items()},
          {k: np.round(np.mean(v), 3) for k, v in out["tuned_C_seeds0_4"].items()})


if __name__ == "__main__":
    main()
