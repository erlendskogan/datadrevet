"""Post-hoc analysis added after the third review round (2 December 2026); read-only on existing runs.

1) Where does tuned Q-learning's route come from? For every tuned Q-learning agent in Setting B (runs/main seeds 0-9,
   runs/diag_power seeds 200-279, untagged), count during the exploration phase (training episodes that ended by
   interaction 10,000, when epsilon reaches its floor) how many episodes ENTERED each route and how many REACHED THE
   FRUIT via each route. Compare which count predicts the agent's final held-out route (long share >= 0.5).
2) Optimal start values Q*(start, UP) and Q*(start, RIGHT) in Setting B for the gammas of the Part 3 sweep
   (mean over the 4 ghost phases), and the optimal start gap at the tuned gamma.
3) Confirmation run: number of seeds with held-out failure above 0.05 per agent.
4) Setting A (classroom demo evidence): seeds at success 1.00 per algorithm and a Fisher exact test.

Output: results/route_origin.json
Run: python3 14_route_origin.py   (about 1 min; after 02_main.py, 09f_diagnostic_power.py, 10_confirm.py)
"""
from __future__ import annotations

import json

import numpy as np

from scipy.stats import fisher_exact

from analysis_lib import load_runs
from common import RESULTS, dump, env_kwargs
from dp import value_iteration
from mazeenv import MazeEnv

EXPLORE_END = 10_000
GAMMAS = [0.8, 0.9, 0.95, 0.99, 0.999]


def early_counts(r):
    ep = [e for e in r["episodes"] if e[0] <= EXPLORE_END]
    entered = {k: sum(e[4] in (k, "mixed") for e in ep) for k in ("short", "long")}
    reached = {k: sum(e[2] == "success" and e[4] == k for e in ep) for k in ("short", "long")}
    return entered, reached


def predict(a, b):
    """'long' if long count > short count, 'short' if smaller, None on ties."""
    return None if a["long"] == b["long"] else ("long" if a["long"] > b["long"] else "short")


def main():
    agents = []
    for group, seeds in (("main", range(10)), ("diag_power", range(200, 280))):
        for r in load_runs(group, "qlearning", "B"):
            if r["seed"] not in seeds:
                continue
            entered, reached = early_counts(r)
            final = "long" if r["final"]["greedy"]["route_long"] >= 0.5 else "short"
            agents.append({"group": group, "seed": r["seed"], "final_route": final,
                           "entered_short": entered["short"], "entered_long": entered["long"],
                           "reached_short": reached["short"], "reached_long": reached["long"]})

    def accuracy(key):
        hits = n = ties = 0
        for a in agents:
            pick = predict({"long": a[f"{key}_long"]}, {"long": a[f"{key}_short"]})
            if pick is None:
                ties += 1
                continue
            n += 1
            hits += pick == a["final_route"]
        return {"correct": hits, "non_tied": n, "ties": ties}

    out = {"explore_end_interaction": EXPLORE_END, "n_agents": len(agents),
           "predict_final_route_by_more_entries": accuracy("entered"),
           "predict_final_route_by_more_fruit_reached": accuracy("reached"),
           "mean_entered_short": float(np.mean([a["entered_short"] for a in agents])),
           "mean_entered_long": float(np.mean([a["entered_long"] for a in agents])),
           "mean_reached_short": float(np.mean([a["reached_short"] for a in agents])),
           "mean_reached_long": float(np.mean([a["reached_long"] for a in agents])),
           "agents": agents}

    env = MazeEnv(**env_kwargs("B"))
    qstar = {}
    for g in GAMMAS:
        _, Q = value_iteration(env, g)
        up = float(np.mean([Q[(env.start, ph)][1] for ph in range(env.period)]))
        right = float(np.mean([Q[(env.start, ph)][2] for ph in range(env.period)]))
        qstar[str(g)] = {"UP": up, "RIGHT": right, "optimal_first_move": "UP (long)" if up > right else "RIGHT (short)"}
    out["qstar_start_by_gamma_B"] = qstar
    out["optimal_start_gap_B_up_minus_right_gamma0.99"] = qstar["0.99"]["UP"] - qstar["0.99"]["RIGHT"]

    conf = {}
    for algo, tag in (("qlearning", "q-q0opt"), ("ppo", "ppo-ent0p1"), ("ppo", "ppo-tuned"), ("qlearning", "q-tuned")):
        f = [r["final"]["greedy"]["failure"] for r in load_runs("confirm", algo, "B", tag)]
        conf[tag] = {"seeds_with_failure_above_0.05": int(sum(x > 0.05 for x in f)), "n": len(f),
                     "per_seed_failure": f}
    out["confirm_seeds_failure_above_0.05"] = conf
    p2 = json.load(open(RESULTS / "part2_summary.json"))
    k = {al: int(sum(x == 1.0 for x in p2[f"{al}/A"]["per_seed"]["success"])) for al in ("qlearning", "ppo")}
    n = {al: len(p2[f"{al}/A"]["per_seed"]["success"]) for al in ("qlearning", "ppo")}
    out["A_seeds_at_success_1"] = {"qlearning": [k["qlearning"], n["qlearning"]], "ppo": [k["ppo"], n["ppo"]],
                                   "fisher_p_two_sided": float(fisher_exact(
                                       [[k["qlearning"], n["qlearning"] - k["qlearning"]],
                                        [k["ppo"], n["ppo"] - k["ppo"]]])[1])}
    dump(out, RESULTS / "route_origin.json")
    print(json.dumps({k: v for k, v in out.items() if k != "agents"}, indent=1))


if __name__ == "__main__":
    main()
