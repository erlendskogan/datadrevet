"""Coverage probe (pre-registered in predictions/coverage_probe_plan.md): Q-learning with optimistic Q0 = 1.0, B, seeds 0-4.
Also: loop check for the alpha >= 0.1 Part 3 agents (do their greedy policies cycle without slips?).
Output: runs/coverage/*.json.gz, results/coverage_probe.json"""
import json
from multiprocessing import Pool

import numpy as np

from analysis_lib import load_model, load_runs
from common import MECH_SEEDS, RESULTS, RUNS, dump, env_kwargs
from mazeenv import MazeEnv
from runlib import train_run


def job(seed):
    cfg = {**json.load(open(RESULTS / "tuning.json"))["chosen"]["qlearning"]["config"], "q_init": 1.0}
    res, _ = train_run("qlearning", cfg, "B", seed, save_dir=RUNS / "coverage", tag="q0opt")
    return seed, res["final"]["greedy"]["route_long"]


def greedy_loops(Q, env):
    """For each start phase: follow the greedy action with deterministic transitions (no slips, first max on ties).
    Returns the number of start phases whose path never reaches the goal or a capture within 50 steps (a loop)."""
    loops = 0
    for ph in range(env.period):
        pos, phase, seen = env.start, ph, set()
        for _ in range(50):
            a = int(np.argmax(Q[env.state_id(pos, phase)]))
            pos, phase, o = env.transition(pos, phase, a)
            if o:
                break
        else:
            loops += 1
    return loops


def main():
    with Pool(5) as p:
        print(p.map(job, MECH_SEEDS))
    rs = load_runs("coverage", "qlearning", "B", "q0opt")
    ref = [r for r in load_runs("main", "qlearning", "B") if r["seed"] in MECH_SEEDS]
    g = lambda rr, k: [r["final"]["greedy"][k] for r in rr]
    out = {"q0opt": {k: g(rs, k) for k in ["success", "failure", "timeout", "route_long"]},
           "tuned_seeds0_4": {k: g(ref, k) for k in ["success", "failure", "timeout", "route_long"]}}
    L = float(np.mean(out["q0opt"]["route_long"]))
    out["mean_long"] = L
    out["verdict"] = "coverage supported" if L >= 0.5 else "coverage not supported" if L <= 0.25 else "inconclusive"
    # loop check for the update-size variants
    env = MazeEnv(**env_kwargs("B"))
    idx = json.load(open(RESULTS / "mech_index.json"))["variants"]
    loops = []
    for v in idx:
        if v["investigation"] == "update_size" and v["algo"] == "qlearning" and v["config"]["alpha"] >= 0.1:
            for r in load_runs("mech", "qlearning", "B", v["tag"]):
                m = load_model("mech", "qlearning", "B", r["seed"], v["tag"])
                loops.append({"alpha": v["config"]["alpha"], "seed": r["seed"], "timeout": r["final"]["greedy"]["timeout"],
                              "loop_phases": greedy_loops(m["Q"], env)})
    out["alpha_loop_check"] = loops
    hi = [x for x in loops if x["timeout"] >= 0.2]
    out["alpha_loop_summary"] = {"agents_timeout_ge_0.2": len(hi), "of_which_greedy_loop": sum(x["loop_phases"] > 0 for x in hi)}
    dump(out, RESULTS / "coverage_probe.json")
    print(out["verdict"], L, {k: round(float(np.mean(v)), 3) for k, v in out["q0opt"].items()}, out["alpha_loop_summary"])


if __name__ == "__main__":
    main()
