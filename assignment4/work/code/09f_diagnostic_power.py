"""Part 3 diagnostic, power extension (pre-registered in predictions/diagnostic_power_plan.md).

Q-learning vs Double Q-learning (tuned configuration otherwise), Setting B, fresh training seeds 200-279 (80 each),
held-out test episodes 10000-10199. Decision rule and measures exactly as in the plan.

Output: runs/diag_power/*.json.gz, results/diagnostic_power.json
Run: python3 09f_diagnostic_power.py   (about 1-2 min on 12 threads)
"""
from __future__ import annotations

import json
import math
from multiprocessing import Pool

import numpy as np
from scipy.stats import fisher_exact

from analysis_lib import load_runs
from common import RESULTS, RUNS, dump
from runlib import train_run

SEEDS = list(range(200, 280))
GROUP = "diag_power"


def job(args):
    seed, double = args
    cfg = {**json.load(open(RESULTS / "tuning.json"))["chosen"]["qlearning"]["config"]}
    if double:
        cfg["double"] = True
    train_run("qlearning", cfg, "B", seed, save_dir=RUNS / GROUP, tag="double" if double else "")
    return seed, double


def wilson(k: int, n: int, z: float = 1.959964):
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def newcombe(k1: int, n1: int, k2: int, n2: int):
    """Newcombe's hybrid score interval for p1 - p2."""
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def summary(rs):
    g = [r["final"]["greedy"] for r in rs]
    return {"n": len(rs),
            "long_seeds": int(sum(x["route_long"] >= 0.5 for x in g)),
            "mean_long_share": float(np.mean([x["route_long"] for x in g])),
            "success": float(np.mean([x["success"] for x in g])),
            "failure": float(np.mean([x["failure"] for x in g])),
            "timeout": float(np.mean([x["timeout"] for x in g])),
            "per_seed": [{"seed": r["seed"], "long": r["final"]["greedy"]["route_long"],
                          "success": r["final"]["greedy"]["success"], "failure": r["final"]["greedy"]["failure"],
                          "timeout": r["final"]["greedy"]["timeout"], "source": r["_path"]} for r in rs]}


def main():
    with Pool(12) as p:
        p.map(job, [(s, d) for s in SEEDS for d in (False, True)])
    q = [r for r in load_runs(GROUP, "qlearning", "B") if r["seed"] in SEEDS]
    dq = [r for r in load_runs(GROUP, "qlearning", "B", "double") if r["seed"] in SEEDS]
    assert len(q) == len(dq) == len(SEEDS)
    sq, sdq = summary(q), summary(dq)
    k_dq, k_q, n = sdq["long_seeds"], sq["long_seeds"], len(SEEDS)
    d = k_dq / n - k_q / n
    lo, hi = newcombe(k_dq, n, k_q, n)
    table = [[k_dq, n - k_dq], [k_q, n - k_q]]
    p_one = float(fisher_exact(table, alternative="greater")[1])
    p_two = float(fisher_exact(table)[1])
    h1 = p_one < 0.05 and d >= 0.15
    h2 = hi < 0.3
    verdict = ("H1 supported" if h1 and not h2 else
               "consistent with H2 (no maximisation-bias effect of 0.3 or more)" if h2 and not h1 else "inconclusive")
    out = {"plan": "predictions/diagnostic_power_plan.md", "train_seeds": [SEEDS[0], SEEDS[-1]],
           "eval_seeds": "10000-10199",
           "qlearning": sq, "double_q": sdq,
           "d_long_seed_share": d, "d_ci95_newcombe": [lo, hi],
           "fisher_p_one_sided": p_one, "fisher_p_two_sided": p_two,
           "verdict": verdict}
    dump(out, RESULTS / "diagnostic_power.json")
    print(json.dumps({k: v for k, v in out.items() if k not in ("qlearning", "double_q")}, indent=1))
    for name, s in (("Q-learning", sq), ("Double Q", sdq)):
        print(name, {k: v for k, v in s.items() if k != "per_seed"})


if __name__ == "__main__":
    main()
