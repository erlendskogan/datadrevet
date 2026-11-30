"""Figure of the three prediction states (Part 1) and their optimal (value-iteration) Q-values.

Output: figures/pred_states.pdf, results/pred_states_dp.json
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from common import FIGURES, GAMMA, RESULTS, dump, env_kwargs
from dp import value_iteration
from mazeenv import ACTIONS, MazeEnv

# (label, setting, maze, agent cell, ghost phase, caption)
STATES = [
    ("S1", "B", "train", (3, 4), 2, "S1: before the crossing, ghost below (B)"),
    ("S2", "A", "train", (3, 4), 3, "S2: ghost about to enter (A)"),
    ("S3", "B", "unseen_rot", (3, 9), 2, "S3: start of unseen map D2 (B agents)"),
]


def draw(ax, env, pos, phase, title):
    ax.imshow(np.where(env.wall, 0.15, 0.97), cmap="gray", vmin=0, vmax=1)
    for (r, c) in set(env.patrols[0]):
        ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color="#f4a6a6", alpha=.5))
    g = env.ghost_cells(phase)[0]
    gn = env.ghost_cells(phase + 1)[0]
    ax.text(env.goal[1], env.goal[0], "G", ha="center", va="center", fontsize=11, weight="bold", color="#1a7f37")
    ax.text(pos[1], pos[0], "P", ha="center", va="center", fontsize=11, weight="bold", color="#1f4e9c")
    ax.text(g[1], g[0], "M", ha="center", va="center", fontsize=11, weight="bold", color="#9b1c1c")
    if gn != g:
        ax.annotate("", xy=(gn[1], gn[0] + (0.25 if gn[0] < g[0] else -0.25)), xytext=(g[1], g[0]),
                    arrowprops=dict(arrowstyle="->", color="#9b1c1c", lw=1.5))
    ax.set_title(title, fontsize=9)
    ax.set_xticks(range(env.W)); ax.set_yticks(range(env.H)); ax.tick_params(labelsize=6)


def main():
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 2.6))
    out = {}
    for ax, (lab, s, maze, pos, ph, title) in zip(axes, STATES):
        env = MazeEnv(**env_kwargs(s, maze))
        draw(ax, env, pos, ph, title)
        V, Q = value_iteration(env, GAMMA)
        out[lab] = {"setting": s, "maze": maze, "pos": pos, "phase": ph, "state_id": env.state_id(pos, ph),
                    "dp_Q": dict(zip(ACTIONS, np.round(Q[(pos, ph)], 4).tolist()))}
        print(lab, out[lab])
    fig.tight_layout()
    fig.savefig(FIGURES / "pred_states.pdf")
    fig.savefig(FIGURES / "pred_states.png", dpi=150)
    dump(out, RESULTS / "pred_states_dp.json")


if __name__ == "__main__":
    main()
