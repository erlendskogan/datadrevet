"""Helpers for the analysis scripts: loading runs and models, bootstrap CIs over seeds, plot style."""
from __future__ import annotations

import glob
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from agents import ActorCritic
from common import RUNS
from mazeenv import N_FEATURES

COL = {"qlearning": "#2a78d6", "ppo": "#eb6834"}          # categorical slots 1-2 of the reference palette
NAME = {"qlearning": "Q-learning", "ppo": "PPO"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 8,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "lines.linewidth": 2.0, "legend.frameon": False,
        "savefig.bbox": "tight", "pdf.fonttype": 42,
    })


def load_json_gz(path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def load_runs(group: str, algo: str | None = None, setting: str | None = None, tag: str | None = None):
    pat = f"{algo or '*'}_{setting or '*'}_s*"
    out = []
    for p in sorted(glob.glob(str(RUNS / group / f"{pat}.json.gz"))):
        if p.endswith("_traces.json.gz"):
            continue
        name = Path(p).name[:-len(".json.gz")]
        parts = name.split("_")
        has_tag = not parts[-1].startswith("s")
        if tag is None and has_tag:
            continue
        if tag is not None and (not has_tag or parts[-1] != tag):
            continue
        r = load_json_gz(p)
        r["_path"] = str(Path(p).relative_to(RUNS.parent))
        out.append(r)
    out.sort(key=lambda r: r["seed"])
    return out


def load_traces(group, algo, setting, seed, tag=None):
    stem = f"{algo}_{setting}_s{seed}" + (f"_{tag}" if tag else "")
    return load_json_gz(RUNS / group / f"{stem}_traces.json.gz")


def load_model(group, algo, setting, seed, tag=None):
    stem = f"{algo}_{setting}_s{seed}" + (f"_{tag}" if tag else "")
    z = np.load(RUNS / group / f"{stem}_model.npz")
    if algo == "qlearning":
        return {"Q": z["Q"], "N": z["N"]}
    sd = {k.replace("__", "."): torch.as_tensor(z[k]) for k in z.files}
    n_in = sd["pi.0.weight"].shape[1]
    hidden = sd["pi.0.weight"].shape[0]
    net = ActorCritic(n_in, hidden)
    net.load_state_dict(sd)
    net.eval()
    return net


@torch.no_grad()
def ppo_probs(net, feats):
    logits, v = net(torch.as_tensor(np.asarray(feats), dtype=torch.float32))
    return torch.softmax(logits, -1).numpy(), v.numpy()


def boot_ci(x, n=10_000, seed=0, alpha=0.05):
    """95% percentile bootstrap CI of the mean over seeds."""
    x = np.asarray([v for v in x if v is not None], float)
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def agg(values):
    v = [x for x in values if x is not None]
    if not v:
        return {"mean": None, "sd": None, "ci": [None, None], "min": None, "max": None, "n": 0}
    lo, hi = boot_ci(v)
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "ci": [lo, hi],
            "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}


def train_window(run, last=10_000, key="return"):
    """Mean training-episode return / success over episodes ending in the last `last` interactions."""
    eps = [e for e in run["episodes"] if e[0] > run["budget"] - last]
    if not eps:
        return None
    if key == "return":
        return float(np.mean([e[1] for e in eps]))
    return float(np.mean([e[2] == "success" for e in eps]))


def train_curve(run, every=5_000, window=5_000, key="success"):
    """Training-episode success (or return) in non-overlapping windows of `window` interactions."""
    ts, vals = [], []
    eps = run["episodes"]
    for t in range(every, run["budget"] + 1, every):
        w = [e for e in eps if t - window < e[0] <= t]
        if w:
            ts.append(t)
            vals.append(np.mean([e[2] == "success" for e in w]) if key == "success" else np.mean([e[1] for e in w]))
    return np.array(ts), np.array(vals)
