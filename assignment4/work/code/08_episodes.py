"""Part 4: select ten held-out episodes by a fixed rule and annotate three decisions in each.

Pool: all Setting B held-out (greedy/argmax) episodes of the 20 main agents (10 Q-learning, 10 PPO; 4,000 episodes).
For every agent we compute, exactly from the known environment model, the outcome probabilities of its own frozen
policy from every (cell, ghost phase, steps left). This gives each episode a prior success probability at its start
(p0) and each decision a per-action success / capture probability ("take a now, then behave as the agent does").

Selection rule (fixed in this file, seeded):
  typical success  : success, agent's modal route, length within the inter-quartile range of successes of that
                     algorithm, and p0 >= the median p0 of successes; 3 episodes, distinct agents, both algorithms.
  typical failure  : capture, length within the IQR of captures of that algorithm, p0 <= the median p0 of captures;
                     3 episodes, distinct agents, both algorithms.
  surprising success: per algorithm, the success (agent not used yet) with the lowest p_min, the smallest success probability
                     of the agent's own policy at any state the episode visited (it recovered from the worst spot).
  surprising failure: per algorithm, the capture (agent not used yet) whose own policy had the highest success
                     probability from that start (p0). (Revised after review: the earlier key, the one-step capture
                     probability of the final step, is 0.05 for every capture and therefore cannot rank them.)
History: a first version defined "surprising" as the lowest (success) or highest (capture) start probability p0;
it selected a success with p0 = 0.73, which is not surprising, so before writing the report the rule was changed to
p_min / p_catch_last as above, and one episode of each algorithm per category was required.
Decisions: the 3 steps with the largest spread between the best and worst action's success probability
("stakes"); the step that decided the outcome is always included.

Output: results/part4_episodes.json, results/part4_outcome_distribution.json, figures/episodes.pdf
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np

from analysis_lib import COL, INK2, NAME, load_model, load_runs, load_traces, ppo_probs, style
from common import FIGURES, GAMMA, RESULTS, TRAIN_SEEDS, dump, env_kwargs
from dp import policy_outcomes, transition_table, value_iteration
from mazeenv import ACTIONS, MazeEnv

RNG = np.random.default_rng(4)


def agent_policy(algo, model, env):
    """Greedy/argmax policy as a probability vector per (pos, phase), matching the evaluation rule."""
    cache = {}

    def pol(pos, phase):
        k = (pos, phase)
        if k not in cache:
            if algo == "qlearning":
                q = model["Q"][env.state_id(pos, phase)]
                best = np.flatnonzero(q == q.max())
                p = np.zeros(5)
                p[best] = 1.0 / len(best)
            else:
                pr, _ = ppo_probs(model, env.features(pos, phase))
                p = np.eye(5)[int(np.argmax(pr))]
            cache[k] = p
        return cache[k]

    return pol


def main():
    style()
    env = MazeEnv(**env_kwargs("B"))
    _, Qstar = value_iteration(env, GAMMA)
    global _table
    _table = transition_table(env)
    eps = []
    outcomes = {}
    for algo in ["qlearning", "ppo"]:
        for s in TRAIN_SEEDS:
            model = load_model("main", algo, "B", s)
            pol = agent_policy(algo, model, env)
            po = policy_outcomes(env, pol)
            tr = load_traces("main", algo, "B", s)["B/greedy"]
            routes = [e["route"] for e in tr]
            modal = max(set(routes), key=routes.count)
            for e in tr:
                k0 = (env.start, e["start_phase"])
                pmin = min(po["P"][env.max_steps - i][((st[0], st[1]), st[2])] for i, st in enumerate(e["steps"]))
                last = e["steps"][-1]
                p_catch_last = sum(pr for pr, _, _, o in _table[((last[0], last[1]), last[2])][last[3]] if o == "caught")
                e2 = {"algo": algo, "seed": s, "ep_seed": e["seed"], "outcome": e["outcome"], "length": e["length"],
                      "route": e["route"], "modal_route": modal, "start_phase": e["start_phase"],
                      "p0_success": po["P"][env.max_steps][k0], "p0_fail": po["Fail"][env.max_steps][k0],
                      "p_min": pmin, "p_catch_last": p_catch_last,
                      "p_last": po["P"][env.max_steps - len(e["steps"]) + 1][((last[0], last[1]), last[2])],
                      "steps": e["steps"], "_po": (algo, s)}
                if e["outcome"] == "caught":
                    k_left = env.max_steps - len(e["steps"]) + 1
                    qs = po["Qs"][k_left][((last[0], last[1]), last[2])]
                    e2["last_slipped"] = bool(last[5])
                    e2["last_gap"] = float(qs.max() - qs[last[3]])
                    e2["first_gap"] = float(max(po["Qs"][env.max_steps - i][((st[0], st[1]), st[2])].max()
                                                - po["Qs"][env.max_steps - i][((st[0], st[1]), st[2])][st[3]]
                                                for i, st in enumerate(e["steps"])))
                eps.append(e2)
            outcomes[f"{algo}/{s}"] = {"modal_route": modal,
                                       "p0_by_phase": [po["P"][env.max_steps].get((env.start, ph)) for ph in range(4)]}
            # keep the policy-outcome tables for annotation (small)
            outcomes[f"{algo}/{s}"]["_po"] = po
    # ---- distribution summary
    dist = {}
    for algo in ["qlearning", "ppo"]:
        E = [e for e in eps if e["algo"] == algo]
        for oc in ["success", "caught", "timeout"]:
            L = [e["length"] for e in E if e["outcome"] == oc]
            P0 = [e["p0_success"] for e in E if e["outcome"] == oc]
            dist[f"{algo}/{oc}"] = {"n": len(L), "len_q": np.percentile(L, [0, 25, 50, 75, 100]).tolist() if L else None,
                                   "p0_q": np.percentile(P0, [0, 25, 50, 75, 100]).tolist() if P0 else None,
                                   "routes": {r: sum(e["route"] == r for e in E if e["outcome"] == oc)
                                              for r in ["short", "long", "mixed", "none"]}}
        # where captures happen
        caught_cells = {}
        for e in E:
            if e["outcome"] == "caught":
                last = e["steps"][-1]
                cell = str(tuple(env.transition((last[0], last[1]), last[2], last[4])[0]))
                caught_cells[cell] = caught_cells.get(cell, 0) + 1
        dist[f"{algo}/caught_cells"] = caught_cells
        C = [e for e in E if e["outcome"] == "caught"]
        dist[f"{algo}/capture_decomposition"] = {
            "n": len(C),
            "final_step_slipped": float(np.mean([e["last_slipped"] for e in C])),
            "final_action_within_0.02_of_best": float(np.mean([e["last_gap"] <= 0.02 for e in C])),
            "slip_and_good_final_action": float(np.mean([e["last_slipped"] and e["last_gap"] <= 0.02 for e in C])),
            "some_action_in_episode_worse_than_best_by_0.05": float(np.mean([e["first_gap"] >= 0.05 for e in C])),
            "no_action_worse_than_0.02_and_slip": float(np.mean([e["first_gap"] <= 0.02 and e["last_slipped"] for e in C])),
        }
        # failure rate by start phase, per agent
        dist[f"{algo}/failure_by_phase"] = {ph: float(np.mean([e["outcome"] == "caught" for e in E if e["start_phase"] == ph]))
                                            for ph in range(4)}
    dump(dist, RESULTS / "part4_outcome_distribution.json")

    # ---- selection
    def pick(cands, n, used, need_both=True):
        out = []
        cands = list(cands)
        RNG.shuffle(cands)
        if need_both:
            for algo in ["qlearning", "ppo"]:
                for c in cands:
                    if c["algo"] == algo and (c["algo"], c["seed"]) not in used:
                        out.append(c); used.add((c["algo"], c["seed"])); break
        for c in cands:
            if len(out) >= n:
                break
            if (c["algo"], c["seed"]) not in used:
                out.append(c); used.add((c["algo"], c["seed"]))
        return out[:n]

    used = set()
    sel = []
    for oc, kind in [("success", "typical success"), ("caught", "typical failure")]:
        cands = []
        for algo in ["qlearning", "ppo"]:
            E = [e for e in eps if e["algo"] == algo and e["outcome"] == oc]
            if not E:
                continue
            q1, q3 = np.percentile([e["length"] for e in E], [25, 75])
            med = np.median([e["p0_success"] for e in E])
            for e in E:
                ok_len = q1 <= e["length"] <= q3
                ok_p = e["p0_success"] >= med if oc == "success" else e["p0_success"] <= med
                ok_route = e["route"] == e["modal_route"] if oc == "success" else True
                if ok_len and ok_p and ok_route:
                    cands.append(e)
        for e in pick(cands, 3, used):
            sel.append(dict(e, kind=kind))
    succ = sorted([e for e in eps if e["outcome"] == "success"], key=lambda e: e["p_min"])
    # every capture has the same one-step capture probability (0.05: a slip towards the ghost), so that key cannot rank
    # them; a surprising capture is one whose agent was most likely to succeed from that start (highest p0)
    fail = sorted([e for e in eps if e["outcome"] == "caught"], key=lambda e: (-e["p0_success"], -e["p_last"]))
    for pool, kind in [(succ, "surprising success"), (fail, "surprising failure")]:
        got = []
        for algo in ["qlearning", "ppo"]:          # the most extreme case of each algorithm
            for e in pool:
                if e["algo"] == algo and (e["algo"], e["seed"]) not in used:
                    got.append(dict(e, kind=kind)); used.add((e["algo"], e["seed"])); break
        sel.extend(got)

    # ---- reference yardsticks: optimal play (value iteration policy) under the same 50-step limit
    opt_pol = lambda pos, ph: np.eye(5)[int(np.argmax(Qstar[(pos, ph)]))]
    po_opt = policy_outcomes(env, opt_pol)
    # ---- annotate decisions
    for e in sel:
        po = outcomes[f"{e['algo']}/{e['seed']}"]["_po"]
        model = load_model("main", e["algo"], "B", e["seed"])
        po_inf = policy_outcomes(env, agent_policy(e["algo"], model, env), max_steps=400)   # no effective time limit
        e["p0_optimal"] = po_opt["P"][env.max_steps][(env.start, e["start_phase"])]
        stakes = []
        for i, st in enumerate(e["steps"]):
            pos, ph = (st[0], st[1]), st[2]
            left = env.max_steps - i
            qs, qf = po["Qs"][left][(pos, ph)], po["Qf"][left][(pos, ph)]
            stakes.append(float(qs.max() - qs.min()))
        order = list(np.argsort(-np.array(stakes), kind="stable"))
        last = len(e["steps"]) - 1
        top = sorted(order[:3])
        if last not in top:
            top = sorted(order[:2] + [last])
        dec = []
        for i in top:
            st = e["steps"][i]
            pos, ph = (st[0], st[1]), st[2]
            left = env.max_steps - i
            qs, qf = po["Qs"][left][(pos, ph)], po["Qf"][left][(pos, ph)]
            qs_inf = po_inf["Qs"][400][(pos, ph)]
            qs_opt = po_opt["Qs"][left][(pos, ph)]
            a, ex, slipped = st[3], st[4], bool(st[5])
            scores = st[7:]
            np_, nph, oc = env.transition(pos, ph, ex)
            blocked = [ACTIONS[b] for b in range(5) if b > 0 and env.transition(pos, ph, b)[0] == pos]
            alt = int(np.argmax(np.where(np.arange(5) == a, -1, qs)))
            qstar = Qstar[(pos, ph)]
            dec.append({
                "step": i, "pos": pos, "phase": ph, "ghost": env.ghost_cells(ph)[0], "ghost_next": env.ghost_cells(ph + 1)[0],
                "blocked": blocked, "scores": dict(zip(ACTIONS, np.round(scores, 3).tolist())),
                "score_kind": "Q-values" if e["algo"] == "qlearning" else "policy probabilities",
                "chosen": ACTIONS[a], "executed": ACTIONS[ex], "slipped": slipped,
                "next_pos": np_, "step_outcome": oc or ("timeout" if i == env.max_steps - 1 else "continue"),
                "p_success_by_action": dict(zip(ACTIONS, np.round(qs, 3).tolist())),
                "p_capture_by_action": dict(zip(ACTIONS, np.round(qf, 3).tolist())),
                "alternative": ACTIONS[alt], "alt_p_success": round(float(qs[alt]), 3), "alt_p_capture": round(float(qf[alt]), 3),
                "chosen_p_success": round(float(qs[a]), 3), "chosen_p_capture": round(float(qf[a]), 3),
                "optimal_action_dp": ACTIONS[int(np.argmax(qstar))],
                "dp_values": dict(zip(ACTIONS, np.round(qstar, 3).tolist())),
                "stakes": round(stakes[i], 3),
                "p_success_no_time_limit_by_action": dict(zip(ACTIONS, np.round(qs_inf, 3).tolist())),
                "p_success_then_optimal_by_action": dict(zip(ACTIONS, np.round(qs_opt, 3).tolist())),
                "best_achievable_here": round(float(qs_opt.max()), 3),
                "judgement": judge(qs, a, slipped, oc, qs_inf),
            })
        e["decisions"] = dec
        e["path"] = [(st[0], st[1]) for st in e["steps"]] + [tuple(env.transition((e["steps"][-1][0], e["steps"][-1][1]),
                                                                                    e["steps"][-1][2], e["steps"][-1][4])[0])]
        e["slips"] = int(sum(st[5] for st in e["steps"]))
        e["source"] = f"runs/main/{e['algo']}_B_s{e['seed']}_traces.json.gz [B/greedy, episode seed {e['ep_seed']}]"
    for e in sel:
        e.pop("_po", None)
        e.pop("steps_full", None)
    dump({"rule": __doc__, "selected": sel}, RESULTS / "part4_episodes.json")
    for e in sel:
        print(e["kind"], NAME[e["algo"]], e["seed"], e["ep_seed"], e["outcome"], e["length"], e["route"],
              f"p0={e['p0_success']:.3f} pmin={e['p_min']:.3f} pcatch={e['p_catch_last']:.3f}", "slips", e["slips"])
        for d in e["decisions"]:
            print("   ", d["step"], d["pos"], d["phase"], d["chosen"], "->", d["executed"], d["slipped"], d["step_outcome"],
                  "Ps", d["chosen_p_success"], "alt", d["alternative"], d["alt_p_success"], d["judgement"])
    fig_episodes(sel, env)


def judge(qs, a, slipped, oc, qs_inf):
    """Judged against the agent's own continuation (one-step deviation). 'poor' needs a gap of >= 0.05; if the gap
    vanishes without the 50-step limit, the action is poor only because of the time limit (which the agent cannot see)."""
    gap = float(qs.max() - qs[a])
    gap_inf = float(qs_inf.max() - qs_inf[a])
    slip = "; unlucky slip" if (slipped and oc == "caught") else ("; slipped" if slipped else "")
    if gap >= 0.05 and gap_inf < 0.05:
        return f"poor only under the time limit (+{gap:.3f})" + slip
    if gap >= 0.05:
        return f"poor (+{gap:.3f})" + slip
    if gap >= 0.01:
        return f"near-best (-{gap:.3f})" + slip
    return "best" + slip


def fig_episodes(sel, env):
    fig, axes = plt.subplots(2, 5, figsize=(7.4, 2.9))
    for ax, e in zip(axes.flat, sel):
        ax.imshow(np.where(env.wall, 0.15, 0.97), cmap="gray", vmin=0, vmax=1)
        for (r, c) in set(env.patrols[0]):
            ax.add_patch(plt.Rectangle((c - .5, r - .5), 1, 1, color="#f4a6a6", alpha=.5))
        P = np.array(e["path"], float)
        ax.plot(P[:, 1], P[:, 0], color=COL[e["algo"]], lw=1.4, marker="o", ms=1.8)
        ax.scatter(P[-1, 1], P[-1, 0], s=25, marker="x" if e["outcome"] != "success" else "o",
                   color="#9b1c1c" if e["outcome"] != "success" else "#1a7f37", zorder=3)
        for d in e["decisions"]:
            ax.text(d["pos"][1], d["pos"][0] - 0.38, str(d["step"]), fontsize=7.5, ha="center", color=INK2, weight="bold")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlim(0.4, 9.6); ax.set_ylim(5.6, 0.4)
        ax.set_title(f"E{sel.index(e) + 1} {e['kind'].replace('typical ', 'typ. ').replace('surprising ', 'surpr. ')}\n"
                     f"{NAME[e['algo']]} s{e['seed']}, {e['length']} steps", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(FIGURES / "episodes.pdf")
    fig.savefig(FIGURES / "episodes.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
