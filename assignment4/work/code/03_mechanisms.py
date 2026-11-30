"""Part 3: change one factor at a time from the tuned configuration, Setting B, 5 seeds (0-4) per configuration.

Everything not named in a configuration stays at the tuned value (results/tuning.json), and the setting, budget,
curve schedule and the 200 held-out test episodes are the same as in Part 2. The tuned configuration itself is
taken from the Part 2 runs with seeds 0-4 (identical seed, config and code, so re-running it would repeat them).

Output: runs/mech/*.json.gz, results/mech_index.json
Run: python3 03_mechanisms.py   (after 02_main.py)
"""
from __future__ import annotations

import json
from multiprocessing import Pool

from common import MECH_SEEDS, RESULTS, RUNS, dump
from runlib import train_run


def variants(chosen):
    q, p = chosen["qlearning"]["config"], chosen["ppo"]["config"]
    V = []   # (investigation, algo, label, override)
    for lab, o in [("linear, fast decay (10% of budget)", dict(eps_kind="linear", eps_frac=0.1)),
                   ("linear, slow decay (90% of budget)", dict(eps_kind="linear", eps_frac=0.9)),
                   ("exponential decay", dict(eps_kind="exp", eps_frac=0.5)),
                   ("constant 0.1", dict(eps_kind="const", eps_end=0.1)),
                   ("constant 0.3", dict(eps_kind="const", eps_end=0.3))]:
        V.append(("exploration", "qlearning", lab, o))
    for g in [0.8, 0.9, 0.95, 0.999]:
        V.append(("horizon", "qlearning", f"gamma={g}", dict(gamma=g)))
        V.append(("horizon", "ppo", f"gamma={g}", dict(gamma=g)))
    for e in [0.0, 0.003, 0.01, 0.03, 0.1]:
        if e != p["ent_coef"]:
            V.append(("entropy", "ppo", f"ent_coef={e}", dict(ent_coef=e)))
    for a in [0.02, 0.05, 0.1, 0.3, 0.8]:
        if a != q["alpha"]:
            V.append(("update_size", "qlearning", f"alpha={a}", dict(alpha=a)))
    for lr in [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]:
        if lr != p["lr"]:
            V.append(("update_size", "ppo", f"lr={lr}", dict(lr=lr)))
    for ep in [1, 4, 10, 20, 40]:
        if ep != p["n_epochs"]:
            V.append(("data_reuse", "ppo", f"n_epochs={ep}", dict(n_epochs=ep)))
    return V


def job(args):
    inv, algo, lab, cfg, seed, tag = args
    res, _ = train_run(algo, cfg, "B", seed, save_dir=RUNS / "mech", tag=tag)
    return tag, seed, res["final"]["greedy"]["success"]


def main():
    chosen = json.load(open(RESULTS / "tuning.json"))["chosen"]
    index, jobs = [], []
    for i, (inv, algo, lab, o) in enumerate(variants(chosen)):
        cfg = {**chosen[algo]["config"], **o}
        tag = f"m{i:02d}"
        index.append({"tag": tag, "investigation": inv, "algo": algo, "label": lab, "override": o, "config": cfg})
        for s in MECH_SEEDS:
            jobs.append((inv, algo, lab, cfg, s, tag))
    dump({"variants": index, "seeds": MECH_SEEDS, "baseline": "runs/main (seeds 0-4, Setting B)"},
         RESULTS / "mech_index.json")
    # PPO jobs first: they are the slow ones
    jobs.sort(key=lambda j: j[1] != "ppo")
    with Pool(11) as pool:
        for o in pool.imap_unordered(job, jobs):
            print(o, flush=True)


if __name__ == "__main__":
    main()
