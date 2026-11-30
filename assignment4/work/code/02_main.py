"""Part 2: Settings A, B, C (training) and D (B agents evaluated on unseen maps without training).

Both algorithms use the configuration chosen in 01_tune.py, the same 10 training seeds, the same 100k-interaction
budget, learning-curve checkpoints every 5k interactions (50 curve episodes), and 200 held-out test episodes per
trained agent (step traces saved). PPO is also evaluated with sampled actions (reported separately).

Output: runs/main/*.json.gz (+ _traces.json.gz, _model.npz)
Run: python3 02_main.py   (after 01_tune.py)
"""
from __future__ import annotations

import json
import time
from multiprocessing import Pool

from common import RESULTS, RUNS, TRAIN_SEEDS, dump
from runlib import train_run


def job(args):
    algo, cfg, setting, seed = args
    res, _ = train_run(algo, cfg, setting, seed, final_trace=True, d_eval=(setting == "B"), save_dir=RUNS / "main")
    return algo, setting, seed, res["train_wall_s"], res["final"]["greedy"]["success"]


def main():
    chosen = json.load(open(RESULTS / "tuning.json"))["chosen"]
    jobs = [(algo, chosen[algo]["config"], s, seed)
            for algo in ["ppo", "qlearning"] for s in ["A", "B", "C"] for seed in TRAIN_SEEDS]
    t0 = time.time()
    with Pool(11) as pool:
        out = pool.map(job, jobs, chunksize=1)
    for o in out:
        print(o)
    dump({"jobs": len(jobs), "wall_s": time.time() - t0}, RESULTS / "main_runtime.json")


if __name__ == "__main__":
    main()
