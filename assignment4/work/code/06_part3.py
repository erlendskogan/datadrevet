"""Part 3 analysis: one-factor-at-a-time mechanism experiments (Setting B, seeds 0-4).

Input: runs/mech/*.json.gz + results/mech_index.json (03_mechanisms.py), baseline = runs/main seeds 0-4 in B.
Output: results/part3_summary.json, report/tables/part3.tex, figures/mech.pdf
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from analysis_lib import COL, INK2, NAME, agg, load_runs, style
from common import FIGURES, MECH_SEEDS, RESULTS, ROOT, dump

TABLES = ROOT / "report" / "tables"
INV_TITLE = {"exploration": "Exploration: Q-learning epsilon schedule",
             "horizon": "Planning horizon: discount factor",
             "entropy": "Policy exploration: PPO entropy coefficient",
             "update_size": "Update size: learning rate",
             "data_reuse": "PPO data reuse: epochs per rollout"}


def curve_at(run, t):
    for c in run["curve"]:
        if c["t"] == t:
            return c["success"]
    return None


def row(runs, label, inv, algo, tag, cfg):
    g = lambda k: [r["final"]["greedy"][k] for r in runs]
    d = {"label": label, "investigation": inv, "algo": algo, "tag": tag, "config": cfg,
         "seeds": [r["seed"] for r in runs], "sources": [r["_path"] for r in runs]}
    for k in ["success", "failure", "timeout", "route_long", "route_short", "len_success"]:
        d[k] = agg(g(k))
        d[k + "_per_seed"] = g(k)
    d["curve25k"] = agg([curve_at(r, 25_000) for r in runs])
    d["auc"] = agg([np.mean([c["success"] for c in r["curve"]]) for r in runs])
    d["train_wall_s"] = agg([r["train_wall_s"] for r in runs])
    if algo == "ppo":
        d["sampled_success"] = agg([r["final"]["sampled"]["success"] for r in runs])
        d["clipfrac"] = agg([np.mean([c.get("clipfrac", np.nan) for c in r["curve"]]) for r in runs])
        d["approx_kl"] = agg([np.mean([c.get("approx_kl", np.nan) for c in r["curve"]]) for r in runs])
        d["entropy_end"] = agg([r["curve"][-1].get("entropy") for r in runs])
    d["curves"] = [[c["success"] for c in r["curve"]] for r in runs]
    return d


def main():
    style()
    idx = json.load(open(RESULTS / "mech_index.json"))
    chosen = json.load(open(RESULTS / "tuning.json"))["chosen"]
    out = []
    base = {}
    for algo in ["qlearning", "ppo"]:
        rs = [r for r in load_runs("main", algo, "B") if r["seed"] in MECH_SEEDS]
        base[algo] = row(rs, "tuned (baseline)", "baseline", algo, "main", chosen[algo]["config"])
    for v in idx["variants"]:
        if v["label"].startswith("linear, fast"):
            v = dict(v, label="linear over 10\\% (= tuned, re-run)")
        rs = load_runs("mech", v["algo"], "B", v["tag"])
        assert [r["seed"] for r in rs] == MECH_SEEDS, v
        out.append(row(rs, v["label"], v["investigation"], v["algo"], v["tag"], v["config"]))
    dump({"baseline": base, "variants": out}, RESULTS / "part3_summary.json")

    # table
    lines = []
    for inv in INV_TITLE:
        algos = sorted({v["algo"] for v in out if v["investigation"] == inv}, key=lambda a: a != "qlearning")
        for algo in algos:
            items = [v for v in out if v["investigation"] == inv and v["algo"] == algo]
            if inv != "exploration":          # the 10% linear schedule *is* the tuned one (re-run, identical)
                items = items + [base[algo]]
            if inv == "horizon":
                items.sort(key=lambda d: d["config"]["gamma"])
            elif inv == "update_size":
                items.sort(key=lambda d: d["config"]["alpha" if algo == "qlearning" else "lr"])
            elif inv == "entropy":
                items.sort(key=lambda d: d["config"]["ent_coef"])
            elif inv == "data_reuse":
                items.sort(key=lambda d: d["config"]["n_epochs"])
            lines.append(f"\\multicolumn{{9}}{{@{{}}l}}{{\\emph{{{INV_TITLE[inv]} ({NAME[algo]})}}}} \\\\")
            for d in items:
                lab = d["label"] if d["tag"] != "main" else _baseline_label(inv, algo, d["config"])
                lab = lab.replace("\\%", "%").replace("%", "\\%").replace("gamma=", "$\\gamma$=")
                lab = lab.replace("\\_", "_").replace("_", "\\_")
                f = lambda k, nd=2: f"{d[k]['mean']:.{nd}f}" if d[k]["mean"] is not None else "--"
                lines.append(f"\\quad {lab} & {f('success')} ({d['success']['sd']:.2f}) & {f('failure')} & {f('timeout')} & "
                             f"{f('route_long')} & {f('len_success', 1)} & {f('curve25k')} & "
                             f"{(d['clipfrac']['mean'] if algo == 'ppo' else float('nan')):.3f} & {f('train_wall_s', 0)} \\\\".replace("nan", "--"))
            lines.append("\\addlinespace[2pt]")
    with open(TABLES / "part3.tex", "w") as fh:
        fh.write("\n".join(lines[:-1]) + "\n")
    fig_mech(out, base)


def _baseline_label(inv, algo, cfg):
    if inv == "exploration":
        return f"linear, decay over {int(cfg['eps_frac'] * 100)}\\% (tuned)"
    if inv == "horizon":
        return f"gamma={cfg['gamma']} (tuned)"
    if inv == "entropy":
        return f"ent\\_coef={cfg['ent_coef']} (tuned)"
    if inv == "update_size":
        return (f"alpha={cfg['alpha']}" if algo == "qlearning" else f"lr={cfg['lr']}") + " (tuned)"
    if inv == "data_reuse":
        return f"n\\_epochs={cfg['n_epochs']} (tuned)"
    return "tuned"


def fig_mech(out, base):
    def eps_lab(d):
        c = d["config"]
        if c["eps_kind"] == "const":
            return f"const\n{c['eps_end']}"
        if c["eps_kind"] == "exp":
            return "exp"
        return f"lin\n{int(c['eps_frac'] * 100)}%"

    panels = [("exploration", "qlearning", eps_lab),
              ("horizon", "qlearning", lambda d: f"{d['config']['gamma']}"),
              ("horizon", "ppo", lambda d: f"{d['config']['gamma']}"),
              ("entropy", "ppo", lambda d: f"{d['config']['ent_coef']}"),
              ("update_size", "qlearning", lambda d: f"{d['config']['alpha']}"),
              ("update_size", "ppo", lambda d: {1e-4: "1e-4", 3e-4: "3e-4", 1e-3: "1e-3", 3e-3: "3e-3", 1e-2: "1e-2"}[d['config']['lr']]),
              ("data_reuse", "ppo", lambda d: f"{d['config']['n_epochs']}")]
    sortkey = {"horizon": lambda d: d["config"]["gamma"], "entropy": lambda d: d["config"]["ent_coef"],
               "update_size": lambda d: d["config"].get("alpha", d["config"].get("lr")),
               "data_reuse": lambda d: d["config"]["n_epochs"], "exploration": lambda d: 0}
    fig, axes = plt.subplots(2, 4, figsize=(8.6, 5.4))
    for ax, (inv, algo, labf) in zip(axes.flat, panels):
        items = [v for v in out if v["investigation"] == inv and v["algo"] == algo]
        if inv != "exploration":
            items = items + [dict(base[algo], label="tuned")]
        if inv != "exploration":
            items.sort(key=sortkey[inv])
        for k, d in enumerate(items):
            for m, mk, off in [("success", "o", -0.15), ("failure", "x", 0.15)]:
                v = np.array(d[m + "_per_seed"])
                ax.scatter(np.full(len(v), k + off), v, s=12, marker=mk, lw=1 if mk == "x" else 0,
                           color=COL[algo] if m == "success" else INK2, alpha=0.8)
                ax.plot([k + off - 0.12, k + off + 0.12], [v.mean()] * 2, color=COL[algo] if m == "success" else INK2, lw=1.5)
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([("*" if (d["tag"] == "main" or (inv == "exploration" and d["config"].get("eps_frac") == 0.1 and d["config"]["eps_kind"] == "linear")) else "") + labf(d) for d in items], rotation=0, ha="center", fontsize=8)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(f"{NAME[algo]}: {inv.replace('_', ' ')}", fontsize=9.5)
    ax = axes.flat[-1]
    ax.axis("off")
    ax.text(0, 0.7, "dots: held-out success per seed\ncrosses: failure (caught) per seed\nbars: mean over 5 seeds\n* = tuned configuration",
            fontsize=9, color=INK2, va="top")
    fig.tight_layout()
    fig.savefig(FIGURES / "mech.pdf")
    fig.savefig(FIGURES / "mech.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
