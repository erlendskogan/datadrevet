"""Final round: three pre-registered tests (predictions/final_round_plan.md, written and hashed before the runs).

T1 (Part 6): optimistic Q-learning (Q0 = 1) vs PPO with entropy 0.1, Setting B, fresh seeds 300-339, fresh evaluation
    episodes 50000-50199; paired failure difference with a bootstrap CI.
T2 (Part 3): does reward coverage predict tuned Q-learning's final route? Fresh seeds 400-479, test episodes.
T3 (Part 2, Setting D): the 20 Setting-B main agents evaluated, without training, on a new layout D3 ("unseen_new").

Output: runs/final_round/*.json.gz, results/final_round.json
Run: python3 16_final_round.py   (about 6 min on 12 threads; after 02_main.py)
"""
from __future__ import annotations

import json
import math
from multiprocessing import Pool

import numpy as np
import torch
from scipy.stats import fisher_exact, wilcoxon

from agents import make_agent
from analysis_lib import load_model, load_runs
from common import BUDGET, RESULTS, RUNS, TEST_EVAL_SEEDS, dump, env_kwargs
from mazeenv import MazeMap, _bounce
from runlib import evaluate, summarise, train_run

GROUP = "final_round"
T1_SEEDS = list(range(300, 340))
T1_EVAL = list(range(50_000, 50_200))
T2_SEEDS = list(range(400, 480))
EXPLORE_END = 10_000

D3 = MazeMap("unseen_new", ("###########",
                            "#S...######",
                            "#.##.....##",
                            "#.##.###.##",
                            "#.##.###.G#",
                            "#........##",
                            "###########"), (_bounce([(2, 6), (2, 7), (2, 8)]),))


def chosen():
    return json.load(open(RESULTS / "tuning.json"))["chosen"]


def job(args):
    kind, seed = args
    ch = chosen()
    if kind == "q-q0opt":
        train_run("qlearning", {**ch["qlearning"]["config"], "q_init": 1.0}, "B", seed, final_seeds=T1_EVAL,
                  save_dir=RUNS / GROUP, tag=kind)
    elif kind == "ppo-ent0p1":
        train_run("ppo", {**ch["ppo"]["config"], "ent_coef": 0.1}, "B", seed, final_seeds=T1_EVAL,
                  save_dir=RUNS / GROUP, tag=kind)
    else:  # T2: tuned Q-learning on the usual test episodes
        train_run("qlearning", ch["qlearning"]["config"], "B", seed, save_dir=RUNS / GROUP, tag=kind)
    return kind, seed


def wilson(k, n, z=1.959964):
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def g(r):
    return r["final"]["greedy"]


def t1():
    q = sorted(load_runs(GROUP, "qlearning", "B", "q-q0opt"), key=lambda r: r["seed"])
    p = sorted(load_runs(GROUP, "ppo", "B", "ppo-ent0p1"), key=lambda r: r["seed"])
    assert [r["seed"] for r in q] == [r["seed"] for r in p] == T1_SEEDS
    fq, fp = np.array([g(r)["failure"] for r in q]), np.array([g(r)["failure"] for r in p])
    d = fq - fp
    rng = np.random.default_rng(0)
    bs = [rng.choice(d, len(d)).mean() for _ in range(20_000)]
    ci = [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]
    verdict = ("optimistic Q-learning fails less" if ci[1] < 0 else
               "PPO fails less" if ci[0] > 0 else "tied")

    def arm(rs):
        s = np.array([g(r)["success"] for r in rs])
        f = np.array([g(r)["failure"] for r in rs])
        n_fail5 = int((f > 0.05).sum())
        n_bad = int((s < 0.9).sum())
        return {"n": len(rs), "success": float(s.mean()), "failure": float(f.mean()),
                "timeout": float(np.mean([g(r)["timeout"] for r in rs])),
                "long_share": float(np.mean([g(r)["route_long"] for r in rs])),
                "worst_seed_success": float(s.min()), "seeds_failure_above_0.05": n_fail5,
                "seeds_success_below_0.9": n_bad, "seeds_success_below_0.9_wilson95": wilson(n_bad, len(rs)),
                "per_seed": [{"seed": r["seed"], "success": g(r)["success"], "failure": g(r)["failure"],
                              "timeout": g(r)["timeout"], "long": g(r)["route_long"], "source": r["_path"]} for r in rs]}

    aq, ap = arm(q), arm(p)
    return {"train_seeds": [T1_SEEDS[0], T1_SEEDS[-1]], "eval_episodes": "50000-50199",
            "optimistic_q": aq, "ppo_ent0.1": ap,
            "failure_diff_q_minus_ppo_paired": float(d.mean()), "failure_diff_ci95": ci,
            "wilcoxon_p": float(wilcoxon(d).pvalue) if np.any(d != 0) else None,
            "fisher_p_seeds_failure_above_0.05": float(fisher_exact(
                [[aq["seeds_failure_above_0.05"], 40 - aq["seeds_failure_above_0.05"]],
                 [ap["seeds_failure_above_0.05"], 40 - ap["seeds_failure_above_0.05"]]])[1]),
            "verdict": verdict,
            "recommendation": "PPO with entropy 0.1" if verdict == "PPO fails less" else "optimistic Q-learning"}


def t2():
    rs = sorted(load_runs(GROUP, "qlearning", "B", "q-tuned"), key=lambda r: r["seed"])
    assert [r["seed"] for r in rs] == T2_SEEDS
    rows = []
    for r in rs:
        ep = [e for e in r["episodes"] if e[0] <= EXPLORE_END]
        ent = {k: sum(e[4] in (k, "mixed") for e in ep) for k in ("short", "long")}
        rea = {k: sum(e[2] == "success" and e[4] == k for e in ep) for k in ("short", "long")}
        rows.append({"seed": r["seed"], "final": "long" if g(r)["route_long"] >= 0.5 else "short",
                     "entered": ent, "reached": rea})

    def acc(key):
        hit = n = 0
        for x in rows:
            a = x[key]
            if a["long"] == a["short"]:
                continue
            n += 1
            hit += ("long" if a["long"] > a["short"] else "short") == x["final"]
        return {"correct": hit, "non_tied": n, "accuracy": hit / n if n else None}

    aR, aE = acc("reached"), acc("entered")
    sup = aR["accuracy"] is not None and aR["accuracy"] >= 0.80 and aE["accuracy"] is not None \
        and aR["accuracy"] - aE["accuracy"] >= 0.20
    con = aR["accuracy"] is not None and aR["accuracy"] < 0.65
    return {"train_seeds": [T2_SEEDS[0], T2_SEEDS[-1]], "n": len(rows),
            "long_seeds": sum(x["final"] == "long" for x in rows),
            "predictor_reward_coverage": aR, "predictor_entries": aE,
            "verdict": "supported" if sup else "contradicted" if con else "inconclusive", "agents": rows}


def frozen_agent(algo, seed):
    ch = chosen()
    agent = make_agent(algo, 308, BUDGET, seed, **ch[algo]["config"])
    m = load_model("main", algo, "B", seed)
    if algo == "qlearning":
        agent.Q = m["Q"].copy()
    else:
        agent.net.load_state_dict(m.state_dict())
    return agent


def t3():
    out = {"map": list(D3.rows), "patrol": [list(c) for c in D3.patrols[0]]}
    sanity, per = [], {"qlearning": [], "ppo": []}
    kwB = {k: v for k, v in env_kwargs("B").items() if k != "maze"}
    for algo in ("qlearning", "ppo"):
        stored = {r["seed"]: r for r in load_runs("main", algo, "B")}
        for seed in range(10):
            ag = frozen_agent(algo, seed)
            rot = summarise(evaluate(ag, {**kwB, "maze": "unseen_rot"}, TEST_EVAL_SEEDS, "greedy"))
            sanity.append(rot["success"] == stored[seed]["final"]["greedy@unseen_rot"]["success"])
            ag = frozen_agent(algo, seed)
            s = summarise(evaluate(ag, {**kwB, "maze": D3}, TEST_EVAL_SEEDS, "greedy"))
            per[algo].append({"seed": seed, "success": s["success"], "failure": s["failure"],
                              "timeout": s["timeout"]})
    mq = float(np.mean([x["success"] for x in per["qlearning"]]))
    mp = float(np.mean([x["success"] for x in per["ppo"]]))
    out.update({"sanity_D2_reproduced": all(sanity), "sanity_count": [int(sum(sanity)), len(sanity)],
                "qlearning": {"success": mq,
                              "failure": float(np.mean([x["failure"] for x in per["qlearning"]])),
                              "timeout": float(np.mean([x["timeout"] for x in per["qlearning"]])),
                              "per_seed": per["qlearning"]},
                "ppo": {"success": mp,
                        "failure": float(np.mean([x["failure"] for x in per["ppo"]])),
                        "timeout": float(np.mean([x["timeout"] for x in per["ppo"]])),
                        "per_seed": per["ppo"]},
                "predictions": {"a_q_success_le_0.10": mq <= 0.10, "b_ppo_gt_q": mp > mq,
                                "c_ppo_lt_0.70": mp < 0.70}})
    return out


def main():
    jobs = [("ppo-ent0p1", s) for s in T1_SEEDS] + [("q-q0opt", s) for s in T1_SEEDS] + \
           [("q-tuned", s) for s in T2_SEEDS]
    with Pool(12) as p:
        p.map(job, jobs, chunksize=1)
    out = {"plan": "predictions/final_round_plan.md", "T1": t1(), "T2": t2(), "T3": t3()}
    dump(out, RESULTS / "final_round.json")
    short = {k: {kk: vv for kk, vv in v.items() if kk not in ("agents",)} for k, v in out.items() if isinstance(v, dict)}
    for k in short:
        for a in ("optimistic_q", "ppo_ent0.1", "qlearning", "ppo"):
            if a in short[k]:
                short[k][a] = {kk: vv for kk, vv in short[k][a].items() if kk != "per_seed"}
    print(json.dumps(short, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
