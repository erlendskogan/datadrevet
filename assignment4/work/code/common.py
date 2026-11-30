"""Shared constants: settings, seed lists, budget, paths. Fixed before any agent was trained."""
from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent          # work/
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
RUNS = ROOT / "runs"
for d in (RESULTS, FIGURES, RUNS):
    d.mkdir(exist_ok=True)

# Settings. D re-uses the agents trained in B and evaluates them on unseen maps.
SETTINGS = {
    "A": dict(maze="train", slip=0.0, step_penalty=0.0),
    "B": dict(maze="train", slip=0.2, step_penalty=0.0),
    "C": dict(maze="train", slip=0.2, step_penalty=-0.04),
}
D_MAPS = ["unseen_flip", "unseen_rot"]
MAX_STEPS = 50
GAMMA = 0.99

# Common interaction budget (environment steps per training run, both algorithms).
BUDGET = 100_000
CURVE_EVERY = 5_000          # evaluation checkpoints for learning curves
CURVE_EPISODES = 50          # episodes per checkpoint

# Seed lists (disjoint).
TRAIN_SEEDS = list(range(10))                      # main runs (Settings A-C): 10 per algorithm
MECH_SEEDS = list(range(5))                        # Part 3 configurations: 5 per configuration
TUNE_SEEDS = [100, 101, 102]                       # hyperparameter search only
VALID_EVAL_SEEDS = list(range(20_000, 20_100))     # hyperparameter search scoring only
CURVE_EVAL_SEEDS = list(range(30_000, 30_000 + CURVE_EPISODES))  # learning-curve checkpoints
TEST_EVAL_SEEDS = list(range(10_000, 10_200))      # held-out final evaluation: 200 episodes


def env_kwargs(setting: str, maze: str | None = None) -> dict:
    kw = dict(SETTINGS[setting])
    if maze is not None:
        kw["maze"] = maze
    kw["max_steps"] = MAX_STEPS
    return kw


def software_versions() -> dict:
    import numpy
    import torch
    v = {"python": sys.version.split()[0], "numpy": numpy.__version__, "torch": torch.__version__,
         "platform": platform.platform(), "processor": platform.processor() or platform.machine(),
         "cpu_count": os.cpu_count()}
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    v["cpu_model"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    return v


def dump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
