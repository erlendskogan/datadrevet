"""Budget check added after the third review round (2 December 2026; post hoc, no decision rule).

Does Q-learning's route or success change if training runs 4x longer than the 100k budget?
- Tuned Q-learning, Setting B, seeds 0-9, 400k interactions, held-out test episodes 10000-10199.
- Optimistic Q0 = 1, Setting B, seeds 10-19, 400k interactions, confirmation episodes 40000-40199.
The epsilon decay is kept at the same 10k interactions (eps_frac scaled by 100k/400k), so the first 100k
interactions of each run are identical to the stored 100k run with the same seed; only the extra 300k is new.
PPO is not re-run (about 2 CPU-minutes per 100k).

Output: runs/long_budget/*.json.gz, results/long_budget.json
Run: python3 15_long_budget.py   (about 1-2 min on 12 threads)
"""
from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np

from analysis_lib import load_runs
from common import BUDGET, RESULTS, RUNS, TEST_EVAL_SEEDS, dump
from runlib import train_run

LONG = 400_000
CONFIRM_EVAL = list(range(40_000, 40_200))
ARMS = {"q-tuned": (list(range(10)), {}, TEST_EVAL_SEEDS, ("main", None)),
        "q-q0opt": (list(range(10, 20)), {"q_init": 1.0}, CONFIRM_EVAL, ("confirm", "q-q0opt"))}


def job(args):
    tag, seed = args
    seeds, extra, final_seeds, _ = ARMS[tag]
    base = json.load(open(RESULTS / "tuning.json"))["chosen"]["qlearning"]["config"]
    cfg = {**base, **extra, "eps_frac": base["eps_frac"] * BUDGET / LONG}
    train_run("qlearning", cfg, "B", seed, budget=LONG, final_seeds=final_seeds,
              save_dir=RUNS / "long_budget", tag=f"{tag}-400k")
    return tag, seed


def g(r):
    x = r["final"]["greedy"]
    return {"seed": r["seed"], "success": x["success"], "failure": x["failure"], "timeout": x["timeout"],
            "long": x["route_long"]}


def main():
    with Pool(12) as p:
        p.map(job, [(t, s) for t, (seeds, *_ ) in ARMS.items() for s in seeds])
    out = {"budget_long": LONG, "budget_main": BUDGET}
    for tag, (seeds, _, _, (group, gtag)) in ARMS.items():
        long_runs = sorted(load_runs("long_budget", "qlearning", "B", f"{tag}-400k"), key=lambda r: r["seed"])
        base_runs = sorted([r for r in load_runs(group, "qlearning", "B", gtag) if r["seed"] in seeds],
                           key=lambda r: r["seed"])
        assert [r["seed"] for r in long_runs] == [r["seed"] for r in base_runs] == seeds
        a, b = [g(r) for r in base_runs], [g(r) for r in long_runs]
        same_route = sum((x["long"] >= 0.5) == (y["long"] >= 0.5) for x, y in zip(a, b))
        # curve checkpoints (50 curve episodes, every 5k) after 100k
        curves = [[c["success"] for c in r["curve"] if c["t"] > BUDGET] for r in long_runs]
        out[tag] = {"seeds": seeds,
                    "success_100k": float(np.mean([x["success"] for x in a])),
                    "success_400k": float(np.mean([y["success"] for y in b])),
                    "failure_100k": float(np.mean([x["failure"] for x in a])),
                    "failure_400k": float(np.mean([y["failure"] for y in b])),
                    "timeout_100k": float(np.mean([x["timeout"] for x in a])),
                    "timeout_400k": float(np.mean([y["timeout"] for y in b])),
                    "long_seeds_100k": int(sum(x["long"] >= 0.5 for x in a)),
                    "long_seeds_400k": int(sum(y["long"] >= 0.5 for y in b)),
                    "seeds_same_route": int(same_route),
                    "min_curve_success_after_100k": float(min(min(c) for c in curves)),
                    "per_seed_100k": a, "per_seed_400k": b,
                    "sources": [r["_path"] for r in long_runs]}
    dump(out, RESULTS / "long_budget.json")
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if not kk.startswith(("per_seed", "sources"))}
                          if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
