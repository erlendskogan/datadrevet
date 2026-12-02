"""D3 test of the transfer fallback (pre-registered in predictions/d3_fallback_plan.md), plus descriptive checks.

1) PPO with entropy 0.1 and optimistic Q-learning (Q0 = 1), seeds 10-19 (runs/confirm) and 300-339
   (runs/final_round), frozen, evaluated on the new layout D3 (slip 0.2, greedy, test episodes 10000-10199).
2) Descriptive: optimal-play success on D3; looping seeds (>= 20% timeouts) in runs/diag_power; like-for-like
   start-value gaps Q - Q* for UP and RIGHT in the 10 main Q-learning B agents.

Output: results/d3_fallback.json
Run: python3 17_d3_fallback.py   (about 2 min; after 09_diagnostic.py, 09f, 10_confirm.py and 16_final_round.py)
"""
from __future__ import annotations

import importlib
import json

import numpy as np
import torch

from agents import make_agent
from analysis_lib import load_model, load_runs
from common import BUDGET, RESULTS, TEST_EVAL_SEEDS, dump, env_kwargs
from dp import value_iteration
from mazeenv import MazeEnv
from runlib import evaluate, summarise

D3 = importlib.import_module("16_final_round").D3
KW_B = {k: v for k, v in env_kwargs("B").items() if k != "maze"}
GROUPS = (("confirm", list(range(10, 20))), ("final_round", list(range(300, 340))))


def frozen(algo, group, seed, tag, cfg):
    agent = make_agent(algo, 308, BUDGET, seed, **cfg)
    m = load_model(group, algo, "B", seed, tag)
    if algo == "qlearning":
        agent.Q = m["Q"].copy()
    else:
        agent.net.load_state_dict(m.state_dict())
    return agent


def optimal_play(env_kw, seeds):
    env = MazeEnv(**env_kw)
    _, Q = value_iteration(env, 0.99)
    out = []
    for s in seeds:
        env.reset(seed=int(s))
        while True:
            a = int(np.argmax(Q[(env.pos, env.phase)]))
            _, _, te, tr, info = env.step(a)
            if te or tr:
                break
        out.append(info["outcome"])
    return {"success": float(np.mean([o == "success" for o in out])),
            "failure": float(np.mean([o == "caught" for o in out])), "n": len(out)}


def main():
    ch = json.load(open(RESULTS / "tuning.json"))["chosen"]
    arms = {"ppo_ent0.1": ("ppo", "ppo-ent0p1", {**ch["ppo"]["config"], "ent_coef": 0.1}),
            "optimistic_q": ("qlearning", "q-q0opt", {**ch["qlearning"]["config"], "q_init": 1.0})}
    res = {}
    for name, (algo, tag, cfg) in arms.items():
        per = []
        for group, seeds in GROUPS:
            for seed in seeds:
                s = summarise(evaluate(frozen(algo, group, seed, tag, cfg), {**KW_B, "maze": D3}, TEST_EVAL_SEEDS,
                                       "greedy"))
                per.append({"group": group, "seed": seed, "success": s["success"], "failure": s["failure"],
                            "timeout": s["timeout"]})
        res[name] = {"n": len(per), "success": float(np.mean([x["success"] for x in per])),
                     "failure": float(np.mean([x["failure"] for x in per])),
                     "timeout": float(np.mean([x["timeout"] for x in per])),
                     "best_agent_success": float(max(x["success"] for x in per)), "per_agent": per}
    p, q = res["ppo_ent0.1"]["success"], res["optimistic_q"]["success"]
    keep = p >= 0.5 and p - q >= 0.1
    out = {"plan": "predictions/d3_fallback_plan.md", "eval_episodes": "10000-10199", **res,
           "fallback_kept": bool(keep),
           "decision": "keep PPO with entropy 0.1 as fallback" if keep else "withdraw the fallback",
           "predictions": {"a_optimistic_q_le_0.10": q <= 0.10, "b_ppo_ent0.1_lt_0.5": p < 0.5}}

    # descriptive checks
    out["optimal_play_D3"] = optimal_play({**KW_B, "maze": D3}, TEST_EVAL_SEEDS)
    loops = {}
    for tag, name in ((None, "qlearning"), ("double", "double_q")):
        rs = [r for r in load_runs("diag_power", "qlearning", "B", tag) if 200 <= r["seed"] < 280]
        t = [r["final"]["greedy"]["timeout"] for r in rs]
        loops[name] = {"n": len(rs), "seeds_timeout_ge_0.2": int(sum(x >= 0.2 for x in t)),
                       "timeouts_of_those": sorted(round(x, 3) for x in t if x >= 0.2)}
    out["diag_power_looping_seeds"] = loops
    d = json.load(open(RESULTS / "diagnostic.json"))["audit"]
    short = [a for a in d if a["heldout_long"] < 0.5]
    out["start_value_gaps_main_B"] = {
        "all_seeds": {"UP": float(np.mean([a["dQ_start_UP"] for a in d])),
                      "RIGHT": float(np.mean([a["dQ_start_RIGHT"] for a in d])), "n": len(d)},
        "short_route_seeds": {"UP": float(np.mean([a["dQ_start_UP"] for a in short])),
                              "RIGHT": float(np.mean([a["dQ_start_RIGHT"] for a in short])), "n": len(short)}}
    dump(out, RESULTS / "d3_fallback.json")
    show = {k: ({kk: vv for kk, vv in v.items() if kk != "per_agent"} if isinstance(v, dict) else v)
            for k, v in out.items()}
    print(json.dumps(show, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
