"""Training loop, evaluation and logging shared by all experiment scripts."""
from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path

import numpy as np

from agents import make_agent
from common import (BUDGET, CURVE_EVAL_SEEDS, CURVE_EVERY, D_MAPS, RUNS, TEST_EVAL_SEEDS, env_kwargs,
                    software_versions)
from mazeenv import MazeEnv

EVAL_RNG_OFFSET = 7_000_000   # evaluation tie-break / sampling RNG = episode seed + offset


def route_cells(env: MazeEnv):
    """Cells that define the route labels: the lane crossing on the start row, and the long-route row."""
    crossing = [c for c in set(env.patrols[0]) if c[0] == env.start[0]]
    counts = {r: int((~env.wall[r]).sum()) for r in range(env.H) if r != env.start[0]}
    long_row = max(counts, key=counts.get)
    return set(crossing), long_row


def route_label(path, crossing, long_row):
    short = any(p in crossing for p in path)
    long_ = any(p[0] == long_row for p in path)
    if short and long_:
        return "mixed"
    if short:
        return "short"
    if long_:
        return "long"
    return "none"


def evaluate(agent, kw: dict, seeds, mode: str, trace: bool = False):
    """Run one episode per seed with frozen parameters.

    mode: 'greedy' (Q-learning argmax / PPO highest probability) or 'sampled' (PPO samples its policy).
    Returns a list of per-episode dicts (and step traces if trace=True).
    """
    agent.freeze()
    env = MazeEnv(**kw)
    crossing, long_row = route_cells(env)
    out = []
    for s in seeds:
        rng = np.random.default_rng(int(s) + EVAL_RNG_OFFSET)
        obs, info = env.reset(seed=int(s))
        path = [env.pos]
        ret, steps = 0.0, []
        start_phase = env.phase
        while True:
            scores = agent.action_scores(obs, info) if trace else None
            a = agent.act(obs, info, explore=(mode == "sampled"), rng=rng)
            pos, ph = env.pos, env.phase
            obs, r, te, tr, info = env.step(a)
            ret += r
            path.append(env.pos)
            if trace:
                steps.append([pos[0], pos[1], ph, a, info["executed"], int(info["slipped"]), r] + list(np.round(scores, 5)))
            if te or tr:
                break
        ep = {"seed": int(s), "outcome": info["outcome"], "return": ret, "length": env.t,
              "route": route_label(path, crossing, long_row), "start_phase": start_phase}
        if trace:
            ep["steps"] = steps
        out.append(ep)
    agent.unfreeze()
    return out


def summarise(eps):
    n = len(eps)
    oc = [e["outcome"] for e in eps]
    L = np.array([e["length"] for e in eps], float)
    succ = np.array([o == "success" for o in oc])
    fail = np.array([o == "caught" for o in oc])
    routes = [e["route"] for e in eps]
    return {
        "n": n,
        "success": float(succ.mean()), "failure": float(fail.mean()),
        "timeout": float(np.mean([o == "timeout" for o in oc])),
        "return": float(np.mean([e["return"] for e in eps])),
        "len_all": float(L.mean()),
        "len_success": float(L[succ].mean()) if succ.any() else None,
        "len_failure": float(L[fail].mean()) if fail.any() else None,
        "route_short": float(np.mean([r == "short" for r in routes])),
        "route_long": float(np.mean([r == "long" for r in routes])),
        "route_mixed": float(np.mean([r == "mixed" for r in routes])),
        "route_none": float(np.mean([r == "none" for r in routes])),
    }


def train_run(algo: str, cfg: dict, setting: str, seed: int, budget: int = BUDGET, curve_seeds=CURVE_EVAL_SEEDS,
              curve_every: int = CURVE_EVERY, final_seeds=TEST_EVAL_SEEDS, final_trace=False, d_eval=False,
              save_dir: Path | None = None, tag: str = ""):
    kw = env_kwargs(setting)
    env = MazeEnv(**kw)
    agent = make_agent(algo, env.n_states, budget, seed, **cfg)
    crossing, long_row = route_cells(env)
    obs, info = env.reset(seed=seed)
    path = [env.pos]
    ep_ret, episodes, curve = 0.0, [], []
    train_time = 0.0
    eval_time = 0.0
    cpu0 = time.process_time()
    t0 = time.perf_counter()
    for t in range(1, budget + 1):
        a = agent.act(obs, info, explore=True)
        obs2, r, te, tr, info2 = env.step(a)
        agent.observe(obs, info, a, r, obs2, info2, te, tr)
        ep_ret += r
        path.append(env.pos)
        obs, info = obs2, info2
        if te or tr:
            episodes.append([t, round(ep_ret, 4), info2["outcome"], env.t, route_label(path, crossing, long_row)])
            obs, info = env.reset()
            path = [env.pos]
            ep_ret = 0.0
        if curve_seeds and t % curve_every == 0:
            t1 = time.perf_counter()
            train_time += t1 - t0
            s = summarise(evaluate(agent, kw, curve_seeds, "greedy"))
            s["t"] = t
            if algo == "qlearning":
                s["epsilon"] = agent.eps(agent.t)
            else:
                s.update(agent.last_update_stats)
            curve.append(s)
            t0 = time.perf_counter()
            eval_time += t0 - t1
    train_time += time.perf_counter() - t0
    cpu_total = time.process_time() - cpu0
    res = {"algo": algo, "cfg": cfg, "setting": setting, "env": kw, "seed": seed, "budget": budget, "tag": tag,
           "train_interactions": budget, "train_wall_s": train_time, "curve_eval_wall_s": eval_time,
           "cpu_s_total": cpu_total, "n_train_episodes": len(episodes),
           "episodes": episodes, "curve": curve, "versions": software_versions(), "pid": os.getpid()}
    if algo == "ppo":
        res["n_updates"] = agent.n_updates
    t1 = time.perf_counter()
    final = {}
    traces = {}
    modes = ["greedy"] + (["sampled"] if algo == "ppo" else [])
    for mode in modes:
        eps = evaluate(agent, kw, final_seeds, mode, trace=final_trace)
        final[mode] = summarise(eps)
        final[mode]["per_episode"] = [{k: v for k, v in e.items() if k != "steps"} for e in eps]
        if final_trace:
            traces[f"{setting}/{mode}"] = eps
        if d_eval:
            for m in D_MAPS:
                dkw = env_kwargs(setting, m)
                deps = evaluate(agent, dkw, final_seeds, mode, trace=final_trace)
                final[f"{mode}@{m}"] = summarise(deps)
                final[f"{mode}@{m}"]["per_episode"] = [{k: v for k, v in e.items() if k != "steps"} for e in deps]
                if final_trace:
                    traces[f"{m}/{mode}"] = deps
    res["final_eval_wall_s"] = time.perf_counter() - t1
    res["final"] = final
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{algo}_{setting}_s{seed}{('_' + tag) if tag else ''}"
        with gzip.open(save_dir / f"{stem}.json.gz", "wt") as f:
            json.dump(res, f, default=_np)
        if final_trace:
            with gzip.open(save_dir / f"{stem}_traces.json.gz", "wt") as f:
                json.dump(traces, f, default=_np)
        np.savez_compressed(save_dir / f"{stem}_model.npz", **{k.replace(".", "__"): np.asarray(v)
                                                                 for k, v in agent.state_dict().items()
                                                                 if k != "Q_keys"})
    return res, agent


def _np(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def load_run(path: Path):
    with gzip.open(path, "rt") as f:
        return json.load(f)
