"""Value audit (no training) of the Part 3 exploration variants: the 'case that does not fit H2'.

For each Q-learning exploration variant (runs/mech) report per seed: held-out long share, Q - Q* at the start for UP
(long) and RIGHT (short), the share of training episodes on each route, and total updates of the long-route row
(row 1) and the short corridor (row 3).
Output: results/slow_decay_audit.json
"""
import json

import numpy as np

from analysis_lib import load_model, load_runs
from common import GAMMA, RESULTS, dump, env_kwargs
from dp import value_iteration
from mazeenv import MazeEnv

env = MazeEnv(**env_kwargs("B"))
_, Qs = value_iteration(env, GAMMA)
out = {}
for v in json.load(open(RESULTS / "mech_index.json"))["variants"]:
    if v["investigation"] != "exploration":
        continue
    rows = []
    for r in load_runs("mech", "qlearning", "B", v["tag"]):
        m = load_model("mech", "qlearning", "B", r["seed"], v["tag"])
        N = m["N"].reshape(env.H, env.W, env.period, 5).sum(axis=(2, 3))
        rows.append({"seed": r["seed"], "heldout_long": r["final"]["greedy"]["route_long"],
                     "dQ_start_UP": float(np.mean([m["Q"][env.state_id(env.start, p), 1] - Qs[(env.start, p)][1] for p in range(4)])),
                     "dQ_start_RIGHT": float(np.mean([m["Q"][env.state_id(env.start, p), 2] - Qs[(env.start, p)][2] for p in range(4)])),
                     "train_long_share": float(np.mean([e[4] == "long" for e in r["episodes"]])),
                     "train_short_share": float(np.mean([e[4] == "short" for e in r["episodes"]])),
                     "updates_row1": int(N[1].sum()), "updates_row3": int(N[3].sum()),
                     "updates_corridor_cols2_8": int(N[3, 2:9].sum()), "updates_start_cell": int(N[3, 1])})
    out[v["label"]] = {"tag": v["tag"], "per_seed": rows,
                       "mean_dQ_UP": float(np.mean([x["dQ_start_UP"] for x in rows])),
                       "mean_dQ_RIGHT": float(np.mean([x["dQ_start_RIGHT"] for x in rows])),
                       "mean_updates_row1": float(np.mean([x["updates_row1"] for x in rows])),
                       "mean_updates_row3": float(np.mean([x["updates_row3"] for x in rows])),
                       "mean_updates_corridor_cols2_8": float(np.mean([x["updates_corridor_cols2_8"] for x in rows]))}
    print(v["label"], {k: round(val, 3) for k, val in out[v["label"]].items() if k.startswith("mean")})
out["_optimal_start_values"] = {"UP": float(np.mean([Qs[(env.start, p)][1] for p in range(4)])),
                                 "RIGHT": float(np.mean([Qs[(env.start, p)][2] for p in range(4)])),
                                 "note": "value iteration, Setting B, gamma 0.99, mean over the 4 ghost phases"}
print(out["_optimal_start_values"])
dump(out, RESULTS / "slow_decay_audit.json")
