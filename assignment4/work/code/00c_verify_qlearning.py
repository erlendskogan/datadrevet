"""Correctness check of the Q-learning implementation (not an assessed experiment).

With a uniformly random behaviour policy (constant epsilon = 1) and a decaying step size, off-policy Q-learning
must converge to the optimal Q* computed by value iteration. Seeds 900-902 are outside every experiment seed list.
Output: results/verify_qlearning.json
"""
import numpy as np

from agents import QLearningAgent
from common import GAMMA, RESULTS, dump, env_kwargs
from dp import value_iteration
from mazeenv import MazeEnv

out = {}
for setting in ["A", "B"]:
    env0 = MazeEnv(**env_kwargs(setting))
    _, Qstar = value_iteration(env0, GAMMA)
    for seed in [900, 901, 902]:
        env = MazeEnv(**env_kwargs(setting))
        ag = QLearningAgent(env.n_states, gamma=GAMMA, alpha=0.1, eps_kind="const", eps_end=1.0, seed=seed)
        obs, info = env.reset(seed=seed)
        counts = np.zeros(env.n_states * 5)
        for t in range(1_000_000):
            a = ag.act(obs, info)
            sid = info["state_id"]
            counts[sid * 5 + a] += 1
            ag.alpha = max(0.01, 1.0 / (1 + counts[sid * 5 + a]) ** 0.6)
            obs2, r, te, tr, info2 = env.step(a)
            ag.observe(obs, info, a, r, obs2, info2, te, tr)
            obs, info = obs2, info2
            if te or tr:
                obs, info = env.reset()
        # states never visited by the random walk (e.g. the agent on the crossing just after the ghost left it,
        # which can only arise after a capture) are excluded
        vis = {k: q for k, q in Qstar.items() if ag.N[env0.state_id(*k)].sum() > 0}
        err = [np.abs(ag.Q[env0.state_id(*k)] - q).max() for k, q in vis.items()]
        agree = np.mean([q[np.argmax(ag.Q[env0.state_id(*k)])] >= q.max() - 0.01 for k, q in vis.items()])
        out[f"{setting}/{seed}"] = {"n_visited_states": len(vis), "n_states": len(Qstar), "max_abs_err": float(np.max(err)), "mean_abs_err": float(np.mean(err)),
                                    "greedy_within_0.01_of_optimal": float(agree)}
        print(setting, seed, out[f"{setting}/{seed}"], flush=True)
dump(out, RESULTS / "verify_qlearning.json")
