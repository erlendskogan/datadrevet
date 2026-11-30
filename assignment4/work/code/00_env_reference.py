"""Environment checks and the value-iteration reference (no learning agent involved).

Output: results/env_reference.json, figures/maps.pdf
"""
from __future__ import annotations

import numpy as np

from common import D_MAPS, FIGURES, GAMMA, RESULTS, SETTINGS, dump, env_kwargs
from dp import success_probability, value_iteration
from mazeenv import ACTIONS, MAPS, MazeEnv


def mechanics_tests():
    env = MazeEnv("train")
    # Swap through the ghost: agent at (3,4), ghost at (3,5) moving down, agent moves right -> caught.
    for ph in range(env.period):
        if env.ghost_cells(ph)[0] == (3, 5):
            _, _, o = env.transition((3, 4), ph, 2)
            assert o == "caught", o
        if env.ghost_cells(ph)[0] == (4, 5) and env.ghost_cells(ph + 1)[0] == (3, 5):
            _, _, o = env.transition((3, 4), ph, 2)
            assert o == "caught", o
            _, _, o = env.transition((3, 4), ph, 0)
            assert o is None
    # Walls block, goal terminates.
    assert env.transition((3, 1), 0, 4)[0] == (3, 1)
    assert env.transition((3, 8), 0, 2)[2] == "success"
    # Slip frequency.
    env = MazeEnv("train", slip=0.2)
    env.reset(seed=1)
    n = 20000
    slips = sum(env.executed_action(2)[1] for _ in range(n))
    assert abs(slips / n - 0.2) < 0.01
    return {"swap_collision": True, "slip_rate_check": slips / n}


def route_of(env, policy, phase):
    p, ph, path = env.start, phase, [env.start]
    for _ in range(40):
        p, ph, o = env.transition(p, ph, policy[(p, ph)])
        path.append(p)
        if o:
            break
    long_row = 1 if env.map.name == "train" else 5
    return "long" if any(x[0] == long_row for x in path) else "short"


def main():
    ref = {"mechanics": mechanics_tests(), "settings": {}}
    for s in ["A", "B", "C"]:
        for maze in ["train"] + (D_MAPS if s == "B" else []):
            env = MazeEnv(**env_kwargs(s, maze))
            V, Q = value_iteration(env, GAMMA)
            pol = {k: int(np.argmax(q)) for k, q in Q.items()}
            P = success_probability(env, pol)
            starts = [(env.start, ph) for ph in range(env.period) if (env.start, ph) in P]
            # forced routes: block one route by a wall and re-solve
            out = {"optimal_success": float(np.mean([P[k] for k in starts])),
                   "optimal_routes_by_phase": [route_of(env, pol, ph) for _, ph in starts]}
            ref["settings"][f"{s}/{maze}"] = out
    # forced-route reference on the training map
    for s in ["A", "B", "C"]:
        for name, cell in [("short_only", (2, 1)), ("long_only", (3, 2))]:
            env = MazeEnv(**env_kwargs(s))
            env.wall[cell] = True
            V, Q = value_iteration(env, GAMMA)
            pol = {k: int(np.argmax(q)) for k, q in Q.items()}
            P = success_probability(env, pol)
            starts = [(env.start, ph) for ph in range(env.period) if (env.start, ph) in P]
            ref["settings"][f"{s}/train"][name + "_success"] = float(np.mean([P[k] for k in starts]))
    dump(ref, RESULTS / "env_reference.json")
    for k, v in ref["settings"].items():
        print(k, v)
    plot_maps()


def plot_maps():
    import matplotlib.pyplot as plt
    names = ["train"] + D_MAPS
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.6))
    for ax, name in zip(axes, names):
        env = MazeEnv(name)
        img = np.where(env.wall, 0.15, 0.97)
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        lane = env.patrols[0]
        for (r, c) in set(lane):
            ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color="#f4a6a6", alpha=.8))
        ax.text(env.start[1], env.start[0], "S", ha="center", va="center", fontsize=11, weight="bold", color="#1f4e9c")
        ax.text(env.goal[1], env.goal[0], "G", ha="center", va="center", fontsize=11, weight="bold", color="#1a7f37")
        for (r, c) in set(lane):
            ax.text(c, r, "g", ha="center", va="center", fontsize=9, color="#9b1c1c")
        ax.set_title({"train": "Training map (A, B, C)", "unseen_flip": "Unseen map D1 (flip)",
                      "unseen_rot": "Unseen map D2 (rotate)"}[name], fontsize=10)
        ax.set_xticks(range(env.W)); ax.set_yticks(range(env.H))
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(FIGURES / "maps.pdf")
    fig.savefig(FIGURES / "maps.png", dpi=150)


if __name__ == "__main__":
    main()
