"""Part 5 review check (proposed in the team review, 30 Nov 2026; post hoc, not pre-registered).

Question: does optimistic Q0 = 1 work by *coverage* (the long route is explored more while epsilon decays) or by
*elimination* (both routes are explored alike; the short route's optimistic values fall to their true, risky value,
so the long route wins afterwards)?
Compares tuned Q-learning (Q0 = 0) with optimistic Q0 = 1 in Setting B, using the saved runs only (no training):
- route shares and interactions per route among training episodes in the first 10k interactions (epsilon decays
  1 -> 0.05 over exactly this window) and in 10k-30k;
- total updates of the long-route row (row 1) and of the short corridor (row 3, columns 2-8) at 100k;
- Q - Q* at the start (mean over the 4 ghost phases) for UP (long) and RIGHT (short), and Q(RIGHT) - Q(UP) there
  (elimination signature: RIGHT stops being updated once it falls just below UP, while still above its own Q*).
Note: "interactions_long" is the total length of training episodes labelled "long" (touched row 1, never the
crossing); in the first 10k most of these are random 50-step timeouts, not completed long routes.
Groups: tuned = runs/main seeds 0-9 + runs/confirm q-tuned seeds 10-19 (20 agents);
        optimistic = runs/coverage q0opt seeds 0-4 + runs/confirm q-q0opt seeds 10-19 (15 agents).
Needs NumPy only. Output: results/review_update_counts.json
"""
import gzip
import json

import numpy as np

from common import GAMMA, RESULTS, RUNS, dump, env_kwargs
from dp import value_iteration
from mazeenv import MazeEnv

EPS_END = 10_000          # epsilon reaches 0.05 here (tuned schedule: linear over the first 10% of 100k)
GROUPS = {
    "tuned_Q0_0": [RUNS / "main" / f"qlearning_B_s{s}" for s in range(10)]
                  + [RUNS / "confirm" / f"qlearning_B_s{s}_q-tuned" for s in range(10, 20)],
    "optimistic_Q0_1": [RUNS / "coverage" / f"qlearning_B_s{s}_q0opt" for s in range(5)]
                       + [RUNS / "confirm" / f"qlearning_B_s{s}_q-q0opt" for s in range(10, 20)],
}

env = MazeEnv(**env_kwargs("B"))
_, Qs = value_iteration(env, GAMMA)


def window(eps, lo, hi):
    e = [x for x in eps if lo < x[0] <= hi]        # x = [interaction count at episode end, return, outcome, length, route]
    return {"long_share": float(np.mean([x[4] == "long" for x in e])),
            "short_share": float(np.mean([x[4] == "short" for x in e])),
            "interactions_long": int(sum(x[3] for x in e if x[4] == "long")),
            "interactions_short": int(sum(x[3] for x in e if x[4] == "short")),
            "long_episodes_timeout_share": (float(np.mean([x[2] == "timeout" for x in e if x[4] == "long"]))
                                            if any(x[4] == "long" for x in e) else None)}


def dq(Q, a):
    return float(np.mean([Q[env.state_id(env.start, p), a] - Qs[(env.start, p)][a] for p in range(env.period)]))


out = {}
for name, stems in GROUPS.items():
    rows = []
    for st in stems:
        with gzip.open(f"{st}.json.gz", "rt") as f:
            r = json.load(f)
        assert r["cfg"]["eps_frac"] * r["budget"] == EPS_END and r["cfg"]["eps_kind"] == "linear", st
        m = np.load(f"{st}_model.npz")
        N = m["N"].reshape(env.H, env.W, env.period, 5).sum(axis=(2, 3))
        rows.append({"run": str(st.relative_to(RUNS.parent)), "seed": r["seed"],
                     "heldout_long": r["final"]["greedy"]["route_long"],
                     "first_10k": window(r["episodes"], 0, EPS_END), "10k_30k": window(r["episodes"], EPS_END, 30_000),
                     "updates_row1_long": int(N[1].sum()), "updates_corridor_short": int(N[3, 2:9].sum()),
                     "dQ_start_UP": dq(m["Q"], 1), "dQ_start_RIGHT": dq(m["Q"], 2),
                     "start_Q_RIGHT_minus_UP": float(np.mean([m["Q"][env.state_id(env.start, p), 2]
                                                              - m["Q"][env.state_id(env.start, p), 1] for p in range(env.period)]))})
    mean = lambda f: float(np.mean([f(x) for x in rows]))
    out[name] = {"n_agents": len(rows), "per_agent": rows, "mean": {
        "heldout_long": mean(lambda x: x["heldout_long"]),
        "first_10k_long_share": mean(lambda x: x["first_10k"]["long_share"]),
        "first_10k_short_share": mean(lambda x: x["first_10k"]["short_share"]),
        "first_10k_interactions_long": mean(lambda x: x["first_10k"]["interactions_long"]),
        "first_10k_interactions_short": mean(lambda x: x["first_10k"]["interactions_short"]),
        "first_10k_long_episodes_timeout_share": mean(lambda x: x["first_10k"]["long_episodes_timeout_share"]),
        "10k_30k_long_share": mean(lambda x: x["10k_30k"]["long_share"]),
        "updates_row1_long": mean(lambda x: x["updates_row1_long"]),
        "updates_corridor_short": mean(lambda x: x["updates_corridor_short"]),
        "dQ_start_UP": mean(lambda x: x["dQ_start_UP"]), "dQ_start_RIGHT": mean(lambda x: x["dQ_start_RIGHT"]),
        "start_Q_RIGHT_minus_UP": mean(lambda x: x["start_Q_RIGHT_minus_UP"])},
        "range": {k: [float(min(x[k] for x in rows)), float(max(x[k] for x in rows))]
                  for k in ("dQ_start_UP", "dQ_start_RIGHT", "start_Q_RIGHT_minus_UP")}}
    print(name, {k: round(v, 3) for k, v in out[name]["mean"].items()})
# slow-decay variant (runs/mech m01, cited in the brief's "case that does not fit H2"): does exploration finish the
# long route? Updates at its far end (1,9) vs the short corridor's last cell before the fruit (3,8), and at (1,1).
far = []
for s in range(5):
    N = np.load(RUNS / "mech" / f"qlearning_B_s{s}_m01_model.npz")["N"].reshape(env.H, env.W, env.period, 5).sum(axis=(2, 3))
    far.append({"seed": s, "updates_1_1": int(N[1, 1]), "updates_1_9_long_far_end": int(N[1, 9]), "updates_3_8": int(N[3, 8])})
out["slow_decay_m01_route_ends"] = {"per_seed": far, "mean": {k: float(np.mean([x[k] for x in far])) for k in far[0] if k != "seed"}}
print("slow decay route ends", out["slow_decay_m01_route_ends"]["mean"])
out["_note"] = ("Post hoc check proposed in the Part 5 review; no decision rule was fixed in advance. The ε-decay window is "
                "the first 10k interactions for both groups (asserted from each run's config). heldout_long uses test "
                "episodes 10000-10199 (runs/main, runs/coverage) or 40000-40199 (runs/confirm).")
dump(out, RESULTS / "review_update_counts.json")
