"""Part 2 analysis: per-condition evidence table, learning curves, transfer and route figures.

Input: runs/main/*.json.gz (02_main.py), results/timing.json (05_timing.py)
Output: results/part2_summary.json, results/part2_per_seed.csv, report/tables/part2_*.tex,
        figures/curves.pdf, figures/transfer.pdf, figures/routes.pdf
"""
from __future__ import annotations

import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from analysis_lib import COL, INK2, NAME, agg, boot_ci, load_runs, style, train_curve, train_window
from common import BUDGET, FIGURES, RESULTS, ROOT, TRAIN_SEEDS, dump

TABLES = ROOT / "report" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
ALGOS = ["qlearning", "ppo"]
CONDS = [("A", "A", "greedy"), ("B", "B", "greedy"), ("C", "C", "greedy"),
         ("D1", "B", "greedy@unseen_flip"), ("D2", "B", "greedy@unseen_rot")]
METRICS = ["success", "failure", "timeout", "return", "len_success", "len_failure", "route_short", "route_long"]


def first_reach(curve, thr=0.9):
    for c in curve:
        if c["success"] >= thr:
            return c["t"]
    return None


def main():
    style()
    runs = {(a, s): load_runs("main", a, s) for a in ALGOS for s in "ABC"}
    for k, v in runs.items():
        assert [r["seed"] for r in v] == TRAIN_SEEDS, (k, [r["seed"] for r in v])
    summary, per_seed_rows = {}, []
    for a in ALGOS:
        for cond, s, key in CONDS + ([("B-sampled", "B", "sampled"), ("C-sampled", "C", "sampled"),
                                       ("A-sampled", "A", "sampled"), ("D1-sampled", "B", "sampled@unseen_flip"),
                                       ("D2-sampled", "B", "sampled@unseen_rot")] if a == "ppo" else []):
            rs = runs[(a, s)]
            d = {m: agg([r["final"][key][m] for r in rs]) for m in METRICS}
            d["per_seed"] = {m: [r["final"][key][m] for r in rs] for m in METRICS}
            d["train_interactions"] = rs[0]["train_interactions"] if not cond.startswith("D") else 0
            d["train_wall_s"] = agg([r["train_wall_s"] for r in rs])
            d["train_success_last10k"] = agg([train_window(r, key="success") for r in rs])
            d["train_return_last10k"] = agg([train_window(r, key="return") for r in rs])
            d["reach90"] = [first_reach(r["curve"]) for r in rs]
            d["sources"] = [r["_path"] for r in rs]
            summary[f"{a}/{cond}"] = d
            for r in rs:
                f = r["final"][key]
                per_seed_rows.append({"algo": a, "condition": cond, "seed": r["seed"],
                                      **{m: f[m] for m in METRICS}, "timeout": f["timeout"],
                                      "train_wall_s": r["train_wall_s"], "source": r["_path"]})
    # mean curves
    curves = {}
    for a in ALGOS:
        for s in "ABC":
            rs = runs[(a, s)]
            ts = [c["t"] for c in rs[0]["curve"]]
            M = np.array([[c["success"] for c in r["curve"]] for r in rs])
            F = np.array([[c["failure"] for c in r["curve"]] for r in rs])
            curves[f"{a}/{s}"] = {"t": ts, "success_mean": M.mean(0).tolist(),
                                  "success_ci": [boot_ci(M[:, j]) for j in range(M.shape[1])],
                                  "failure_mean": F.mean(0).tolist()}
    summary["_curves"] = curves
    try:
        summary["_timing"] = json.load(open(RESULTS / "timing.json"))
    except FileNotFoundError:
        pass
    dump(summary, RESULTS / "part2_summary.json")
    with open(RESULTS / "part2_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_seed_rows[0].keys()))
        w.writeheader()
        w.writerows(per_seed_rows)
    write_tables(summary)
    fig_curves(runs)
    fig_transfer(summary)
    fig_routes(summary)


def fmt(d, nd=2, sd=True):
    if d["mean"] is None:
        return "--"
    s = f"{d['mean']:.{nd}f}"
    if sd:
        s += f" ({d['sd']:.{nd}f})"
    return s


def write_tables(S):
    rows = []
    for cond, label in [("A", "A"), ("B", "B"), ("C", "C"), ("D1", "D1"), ("D2", "D2")]:
        for a in ALGOS:
            d = S[f"{a}/{cond}"]
            rows.append(f"{label} & {NAME[a]} & {fmt(d['success'])} & {fmt(d['failure'])} & {fmt(d['timeout'])} & "
                        f"{fmt(d['return'])} & {fmt(d['len_success'], 1)} & {fmt(d['len_failure'], 1)} & "
                        f"{fmt(d['route_long'])} & {fmt(d['train_wall_s'], 0, False) if not cond.startswith('D') else '--'} \\\\")
        rows.append("\\addlinespace[2pt]")
    with open(TABLES / "part2_main.tex", "w") as f:
        f.write("\n".join(rows[:-1]) + "\n")
    rows = []
    for cond in ["A", "B", "C", "D1", "D2"]:
        d = S[f"ppo/{cond}-sampled"]
        rows.append(f"{cond} & {fmt(d['success'])} & {fmt(d['failure'])} & {fmt(d['timeout'])} & "
                    f"{fmt(d['len_success'], 1, False)} & {fmt(d['route_long'])} \\\\")
    with open(TABLES / "part2_ppo_sampled.tex", "w") as f:
        f.write("\n".join(rows) + "\n")


def fig_curves(runs):
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=True, sharey="row")
    for j, s in enumerate("ABC"):
        for a in ALGOS:
            rs = runs[(a, s)]
            ts = np.array([c["t"] for c in rs[0]["curve"]]) / 1000
            M = np.array([[c["success"] for c in r["curve"]] for r in rs])
            ci = np.array([boot_ci(M[:, k]) for k in range(M.shape[1])])
            ax = axes[0, j]
            ax.plot(ts, M.mean(0), color=COL[a], label=NAME[a])
            ax.fill_between(ts, ci[:, 0], ci[:, 1], color=COL[a], alpha=0.18, lw=0)
            T = []
            for r in rs:
                t, v = train_curve(r)
                T.append(v)
            T = np.array(T)
            ci2 = np.array([boot_ci(T[:, k]) for k in range(T.shape[1])])
            ax = axes[1, j]
            ax.plot(t / 1000, T.mean(0), color=COL[a], label=NAME[a])
            ax.fill_between(t / 1000, ci2[:, 0], ci2[:, 1], color=COL[a], alpha=0.18, lw=0)
        axes[0, j].set_title(f"Setting {s}")
        axes[1, j].set_xlabel("interactions (thousands)")
    axes[0, 0].set_ylabel("held-out curve success\n(greedy / argmax)")
    axes[1, 0].set_ylabel("training-episode success\n(behaviour policy)")
    for ax in axes.flat:
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlim(0, BUDGET / 1000)
    axes[0, 0].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "curves.pdf")
    fig.savefig(FIGURES / "curves.png", dpi=150)
    plt.close(fig)


def fig_transfer(S):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    conds = ["B", "D1", "D2"]
    for ax, m, title in zip(axes, ["success", "failure", "timeout"], ["success rate", "failure (caught) rate", "timeout rate"]):
        for i, a in enumerate(ALGOS):
            for k, c in enumerate(conds):
                v = np.array(S[f"{a}/{c}"]["per_seed"][m])
                x = k + (i - 0.5) * 0.3
                jit = np.linspace(-0.06, 0.06, len(v))
                ax.scatter(x + jit, v, s=14, color=COL[a], alpha=0.75, lw=0, label=NAME[a] if k == 0 else None)
                ax.plot([x - 0.1, x + 0.1], [v.mean()] * 2, color=INK2, lw=1.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["B (train map)", "D1 flip", "D2 rotate"])
        ax.set_title(title)
        ax.set_ylim(-0.03, 1.03)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(FIGURES / "transfer.pdf")
    fig.savefig(FIGURES / "transfer.png", dpi=150)
    plt.close(fig)


def fig_routes(S):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    for ax, m, title in zip(axes, ["route_long", "failure"], ["long-route share", "failure (caught) rate"]):
        for i, a in enumerate(ALGOS):
            for k, c in enumerate("ABC"):
                v = np.array(S[f"{a}/{c}"]["per_seed"][m])
                x = k + (i - 0.5) * 0.3
                jit = np.linspace(-0.06, 0.06, len(v))
                ax.scatter(x + jit, v, s=14, color=COL[a], alpha=0.75, lw=0, label=NAME[a] if k == 0 else None)
                ax.plot([x - 0.1, x + 0.1], [v.mean()] * 2, color=INK2, lw=1.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(["A deterministic", "B slip 0.2", "C slip + penalty"])
        ax.set_title(title)
        ax.set_ylim(-0.03, 1.03)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(FIGURES / "routes.pdf")
    fig.savefig(FIGURES / "routes.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
