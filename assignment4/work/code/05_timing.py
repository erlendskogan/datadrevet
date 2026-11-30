"""Runtime at equal interactions (comparison rule 8), measured one run at a time with nothing else running.

3 seeds per algorithm, Setting B, tuned configuration, full 100k budget, no curve evaluation.
Output: results/timing.json
Run: python3 05_timing.py   (run alone; about 3 min)
"""
from __future__ import annotations

import json

import numpy as np

from common import RESULTS, dump, software_versions
from runlib import train_run


def main():
    chosen = json.load(open(RESULTS / "tuning.json"))["chosen"]
    out = {"versions": software_versions(), "note": "single process, torch.set_num_threads(1), no learning-curve "
                                                    "evaluation; train_wall_s excludes the final evaluation"}
    for algo in ["qlearning", "ppo"]:
        rows = []
        for seed in [0, 1, 2]:
            res, _ = train_run(algo, chosen[algo]["config"], "B", seed, curve_seeds=None, final_seeds=range(10_000, 10_200))
            rows.append({"seed": seed, "train_wall_s": res["train_wall_s"], "cpu_s_total": res["cpu_s_total"],
                         "final_eval_wall_s_200eps": res["final_eval_wall_s"]})
            print(algo, rows[-1], flush=True)
        out[algo] = {"runs": rows, "mean_train_wall_s": float(np.mean([r["train_wall_s"] for r in rows])),
                     "us_per_interaction": float(np.mean([r["train_wall_s"] for r in rows]) / 100_000 * 1e6)}
    out["ratio_ppo_over_q"] = out["ppo"]["mean_train_wall_s"] / out["qlearning"]["mean_train_wall_s"]
    dump(out, RESULTS / "timing.json")


if __name__ == "__main__":
    main()
