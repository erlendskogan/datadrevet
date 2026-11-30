"""Part 3 follow-up probe, pre-registered in predictions/entropy_probe_plan.md.

PPO, tuned config, entropy coefficient 0.1 for the first 30k interactions and 0 afterwards; Setting B, seeds 0-4.
Compared with constant 0.1 (runs/mech). Output: runs/probe/*.json.gz, results/entropy_probe.json
"""
import json
from multiprocessing import Pool

import numpy as np

from analysis_lib import load_runs
from common import MECH_SEEDS, RESULTS, RUNS, dump
from runlib import train_run


def cfg():
    return {**json.load(open(RESULTS / "tuning.json"))["chosen"]["ppo"]["config"], "ent_coef": 0.1, "ent_off_at": 30_000}


def job(seed):
    res, _ = train_run("ppo", cfg(), "B", seed, save_dir=RUNS / "probe", tag="entanneal")
    return seed, res["final"]["greedy"]["success"]


def main():
    with Pool(5) as p:
        print(p.map(job, MECH_SEEDS))
    ann = load_runs("probe", "ppo", "B", "entanneal")
    idx = json.load(open(RESULTS / "mech_index.json"))["variants"]
    tag = [v["tag"] for v in idx if v["algo"] == "ppo" and v["investigation"] == "entropy" and v["config"]["ent_coef"] == 0.1][0]
    const = load_runs("mech", "ppo", "B", tag)
    g = lambda rs, k: [r["final"]["greedy"][k] for r in rs]
    out = {"annealed": {k: g(ann, k) for k in ["success", "failure", "timeout", "route_long"]},
           "constant_0.1": {k: g(const, k) for k in ["success", "failure", "timeout", "route_long"]},
           "constant_tag": tag}
    L, Sx = np.mean(out["annealed"]["route_long"]), np.mean(out["annealed"]["success"])
    out["verdict"] = ("E1 favoured" if L >= 0.8 and Sx >= 0.95 else "E2 favoured" if L <= 0.5 else "inconclusive")
    out["means"] = {"annealed_long": L, "annealed_success": Sx,
                    "const_long": float(np.mean(out["constant_0.1"]["route_long"])),
                    "const_success": float(np.mean(out["constant_0.1"]["success"]))}
    dump(out, RESULTS / "entropy_probe.json")
    print(out["verdict"], out["means"], out["annealed"])


if __name__ == "__main__":
    main()
