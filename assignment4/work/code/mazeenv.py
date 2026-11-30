"""MiniMsPacMan: a small grid abstraction of MsPacMan for the IT3212 Assignment 4 study.

The agent (Ms Pac-Man) must reach the goal cell (the fruit) without being caught by a ghost.
Ghosts follow fixed patrol cycles, so the full state is (agent cell, ghost phase). The ghost
phase at reset is drawn uniformly at random, so episodes start in different situations even
when transitions are deterministic.

Setting parameters
------------------
slip          probability that the executed action is replaced by one of the other four
              actions, chosen uniformly (0.0 = deterministic transitions, Setting A).
step_penalty  reward added on every step (0.0 in Settings A and B, negative in Setting C).
max_steps     episode time limit; reaching it is a *timeout* (truncation, not a failure).

Rewards: +1 on reaching the goal (terminal success); 0 when caught (terminal failure); the
step penalty is added on every step, including the terminal one.

Two observation formats are produced on every step and both stay identical in size across maps:
  * ``state_id`` (int): cell_index * period + phase, the tabular index used by Q-learning.
    Its meaning is tied to one map layout.
  * ``features`` (float32 vector of length N_FEATURES): a map-agnostic, agent-centred view
    used by PPO (5x5 local view of walls/ghosts/goal, relative goal vector, relative vector and
    last move of the nearest ghost).

The API mirrors Gymnasium: reset(seed) -> (obs, info); step(a) -> (obs, r, terminated,
truncated, info). ``obs`` is the feature vector; ``info['state_id']`` is the tabular index.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

ACTIONS = ["NOOP", "UP", "RIGHT", "DOWN", "LEFT"]
DELTAS = [(0, 0), (-1, 0), (0, 1), (1, 0), (0, -1)]
N_ACTIONS = 5
VIEW_R = 2  # local view radius -> 5x5 window
VIEW = 2 * VIEW_R + 1
N_FEATURES = 3 * VIEW * VIEW + 2 + 2 + 2


@dataclass(frozen=True)
class MazeMap:
    name: str
    rows: tuple[str, ...]          # '#' wall, '.' floor, 'S' start, 'G' goal
    patrols: tuple[tuple[tuple[int, int], ...], ...]  # one cyclic list of cells per ghost

    @property
    def shape(self):
        return len(self.rows), len(self.rows[0])


def _bounce(cells):
    """Back-and-forth patrol over a straight list of cells: a,b,c,d -> a,b,c,d,c,b."""
    cells = list(cells)
    return tuple(cells + cells[-2:0:-1])


# Training map (Settings A, B, C). The short route along row 3 (8 steps) crosses the ghost lane
# in column 5; the long route over row 1 (12 steps) never meets the ghost.
_TRAIN_ROWS = (
    "###########",
    "#.........#",
    "#.#######.#",
    "#S.......G#",
    "#####.#####",
    "#####.#####",
    "###########",
)
_TRAIN_PATROL = _bounce([(3, 5), (4, 5), (5, 5)])   # period 4


def _flip_v(rows, patrol):
    H = len(rows)
    return tuple(rows[::-1]), tuple((H - 1 - r, c) for r, c in patrol)


def _rot180(rows, patrol):
    H, W = len(rows), len(rows[0])
    return tuple(r[::-1] for r in rows[::-1]), tuple((H - 1 - r, W - 1 - c) for r, c in patrol)


MAPS: dict[str, MazeMap] = {}


def _register(m: MazeMap):
    H, W = m.shape
    assert all(len(r) == W for r in m.rows), m.name
    for p in m.patrols:
        for (r, c) in p:
            assert m.rows[r][c] != "#", (m.name, r, c)
        for a, b in zip(p, p[1:] + p[:1]):
            assert abs(a[0] - b[0]) + abs(a[1] - b[1]) <= 1, (m.name, a, b)
    MAPS[m.name] = m
    return m


_register(MazeMap("train", _TRAIN_ROWS, (_TRAIN_PATROL,)))
# Unseen maps for Setting D. Same size, same action set, same ghost period, same optimal success
# rate (they are symmetries of the training map), but cell IDs mean different places.
_r, _p = _flip_v(_TRAIN_ROWS, _TRAIN_PATROL)
_register(MazeMap("unseen_flip", _r, (_p,)))          # safe route below, ghost lane above
_r, _p = _rot180(_TRAIN_ROWS, _TRAIN_PATROL)
_register(MazeMap("unseen_rot", _r, (_p,)))           # goal on the left, safe route below


class MazeEnv:
    def __init__(self, maze: MazeMap | str = "train", slip: float = 0.0, step_penalty: float = 0.0,
                 max_steps: int = 50):
        self.map = MAPS[maze] if isinstance(maze, str) else maze
        self.slip = float(slip)
        self.step_penalty = float(step_penalty)
        self.max_steps = int(max_steps)
        H, W = self.map.shape
        self.H, self.W = H, W
        self.wall = np.array([[ch == "#" for ch in row] for row in self.map.rows], dtype=bool)
        self.start = next((r, c) for r, row in enumerate(self.map.rows) for c, ch in enumerate(row) if ch == "S")
        self.goal = next((r, c) for r, row in enumerate(self.map.rows) for c, ch in enumerate(row) if ch == "G")
        self.patrols = [list(p) for p in self.map.patrols]
        self.period = 1
        for p in self.patrols:
            self.period = self.period * len(p) // math.gcd(self.period, len(p))
        self.n_states = H * W * self.period
        self.rng = np.random.default_rng()
        self.pos = self.start
        self.phase = 0
        self.t = 0

    # ----- ghosts -----
    def ghost_cells(self, phase: int):
        return [p[phase % len(p)] for p in self.patrols]

    def ghost_moves(self, phase: int):
        """Displacement of each ghost's last move (arriving at ``phase``)."""
        out = []
        for p in self.patrols:
            a, b = p[(phase - 1) % len(p)], p[phase % len(p)]
            out.append((b[0] - a[0], b[1] - a[1]))
        return out

    # ----- observations -----
    def state_id(self, pos=None, phase=None) -> int:
        pos = self.pos if pos is None else pos
        phase = self.phase if phase is None else phase
        return (pos[0] * self.W + pos[1]) * self.period + phase % self.period

    def features(self, pos=None, phase=None) -> np.ndarray:
        pos = self.pos if pos is None else pos
        phase = self.phase if phase is None else phase
        r0, c0 = pos
        f = np.zeros(N_FEATURES, dtype=np.float32)
        ghosts = self.ghost_cells(phase)
        gset = set(ghosts)
        k = 0
        for dr in range(-VIEW_R, VIEW_R + 1):
            for dc in range(-VIEW_R, VIEW_R + 1):
                r, c = r0 + dr, c0 + dc
                inside = 0 <= r < self.H and 0 <= c < self.W
                f[k] = 1.0 if (not inside or self.wall[r, c]) else 0.0
                f[VIEW * VIEW + k] = 1.0 if (r, c) in gset else 0.0
                f[2 * VIEW * VIEW + k] = 1.0 if (r, c) == self.goal else 0.0
                k += 1
        base = 3 * VIEW * VIEW
        f[base + 0] = (self.goal[0] - r0) / self.H
        f[base + 1] = (self.goal[1] - c0) / self.W
        if ghosts:
            d = [abs(g[0] - r0) + abs(g[1] - c0) for g in ghosts]
            i = int(np.argmin(d))
            g = ghosts[i]
            mv = self.ghost_moves(phase)[i]
            f[base + 2] = (g[0] - r0) / self.H
            f[base + 3] = (g[1] - c0) / self.W
            f[base + 4] = mv[0]
            f[base + 5] = mv[1]
        return f

    def _info(self, **kw):
        d = {"state_id": self.state_id(), "pos": self.pos, "phase": self.phase, "t": self.t,
             "ghosts": self.ghost_cells(self.phase)}
        d.update(kw)
        return d

    # ----- dynamics -----
    def reset(self, seed: int | None = None, phase: int | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.pos = self.start
        self.phase = int(self.rng.integers(self.period)) if phase is None else int(phase) % self.period
        self.t = 0
        # never start on a ghost
        while self.pos in self.ghost_cells(self.phase):
            self.phase = (self.phase + 1) % self.period
        return self.features(), self._info()

    def _move(self, pos, a):
        dr, dc = DELTAS[a]
        r, c = pos[0] + dr, pos[1] + dc
        if self.wall[r, c]:
            return pos
        return (r, c)

    def transition(self, pos, phase, executed):
        """Deterministic part of a step given the executed action.
        Returns (new_pos, new_phase, outcome) with outcome in {None, 'success', 'caught'}."""
        new_pos = self._move(pos, executed)
        if new_pos in self.ghost_cells(phase):          # walked into a ghost
            return new_pos, phase, "caught"
        if new_pos == self.goal:
            return new_pos, phase, "success"
        new_phase = (phase + 1) % self.period
        if new_pos in self.ghost_cells(new_phase):      # ghost moved onto the agent (incl. swaps)
            return new_pos, new_phase, "caught"
        return new_pos, new_phase, None

    def executed_action(self, a: int) -> tuple[int, bool]:
        if self.slip > 0 and self.rng.random() < self.slip:
            others = [b for b in range(N_ACTIONS) if b != a]
            return int(others[self.rng.integers(len(others))]), True
        return int(a), False

    def step(self, a: int):
        executed, slipped = self.executed_action(int(a))
        self.pos, self.phase, outcome = self.transition(self.pos, self.phase, executed)
        self.t += 1
        reward = self.step_penalty
        terminated = outcome is not None
        if outcome == "success":
            reward += 1.0
        truncated = (not terminated) and self.t >= self.max_steps
        if truncated:
            outcome = "timeout"
        info = self._info(executed=executed, slipped=slipped, outcome=outcome)
        return self.features(), reward, terminated, truncated, info

    # ----- model access (used for value iteration and counterfactual rollouts) -----
    def get_state(self):
        return (self.pos, self.phase, self.t, self.rng.bit_generator.state)

    def set_state(self, s):
        self.pos, self.phase, self.t, rs = s
        self.rng.bit_generator.state = rs

    def render(self, pos=None, phase=None) -> str:
        pos = self.pos if pos is None else pos
        phase = self.phase if phase is None else phase
        g = set(self.ghost_cells(phase))
        out = []
        for r in range(self.H):
            line = ""
            for c in range(self.W):
                if (r, c) == pos:
                    line += "P"
                elif (r, c) in g:
                    line += "M"
                elif (r, c) == self.goal:
                    line += "G"
                elif self.wall[r, c]:
                    line += "#"
                else:
                    line += "."
            out.append(line)
        return "\n".join(out)
