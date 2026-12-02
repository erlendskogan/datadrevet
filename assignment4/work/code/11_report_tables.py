"""LaTeX tables for the evidence brief and the prediction annotations (all numbers read from results/*.json).

Output: report/tables/{tuning,episodes,episodes_index,predictions,confirm,diagnostic}.tex
"""
from __future__ import annotations

import json

from common import RESULTS, ROOT

T = ROOT / "report" / "tables"
NAME = {"qlearning": "Q-learning", "ppo": "PPO"}
AB = {"NOOP": "S", "UP": "U", "RIGHT": "R", "DOWN": "D", "LEFT": "L"}   # S = stay (NOOP)

# Hand-written analysis per selected episode (Part 4). Indexed E1..E10 in selection order.
ANALYSIS = {
    1: "Crossed well; a slip left it on the crossing for one step (14% capture risk). Best actions throughout: "
       "the success hid a real risk.",
    2: "Near-deterministic long-route policy (UP 0.99; start success probability 0.99). Four slips cost time, not "
       "safety: the behaviour wanted under uncertainty.",
    3: "A first-step slip put it in the short corridor; it stepped back (LEFT 0.92) to the long route, so the "
       "preference holds beyond one fixed sequence.",
    4: "Lingered beside the crossing (UP into the wall; near-best, -0.047, from a stale estimate); then a correct RIGHT "
       "slipped into the ghost (5% chance). Its route starts at 0.79 where 1.00 is achievable.",
    5: "The poor choice was the route (RIGHT at the start: 0.76 vs UP 0.83); the capture itself came from a 5% slip "
       "while waiting.",
    6: "Same pattern as E5: waiting beside the crossing risks a 5% slip into the ghost every step; stepping back would "
       "barely help (0.77 vs 0.74).",
    7: "Oscillated beside the goal for 20+ steps (NOOP 0.96 vs DOWN 0.29); a slip delivered it at step 49. Poor only "
       "because of the 50-step limit, which the agent cannot observe. Counted as an ordinary success.",
    8: "A first-step slip put it in a rarely visited cell; it pushed into a wall for about 40 steps (poor only under "
       "the time limit) and succeeded on the last allowed step.",
    9: "Q-learning's most promising start (0.84) still failed: three best actions, then a slip DOWN on the crossing (5%) "
       "into the ghost's lane. The final step was bad luck; the short route was not (1.00 achievable).",
    10: "A long-route PPO agent (start 0.97) was pushed into the short corridor by two slips; off its usual route it "
        "lingered beside the crossing until a slip took it in. Luck exposed weak behaviour in rarely visited states.",
}


def f(x, nd=2):
    return "--" if x is None else f"{x:.{nd}f}"


def tuning():
    t = json.load(open(RESULTS / "tuning.json"))
    lines = []
    for algo in ["qlearning", "ppo"]:
        keys = list(t["grids"][algo].keys())
        for i, r in enumerate(t["table"][algo]):
            mark = "$\\star$" if i == t["chosen"][algo]["index"] else ""
            cfg = ", ".join(f"{k.replace('_', ' ')}={r['config'][k]:g}" for k in keys)
            lines.append(f"{NAME[algo]} & {i} & {cfg} & {f(r['mean_success'])} & "
                         f"{' / '.join(f(x) for x in r['val_success'])} & {f(r['mean_auc'])} & {mark} \\\\")
        lines.append("\\midrule")
    (T / "tuning.tex").write_text("\n".join(lines[:-1]) + "\n")


def episodes():
    d = json.load(open(RESULTS / "part4_episodes.json"))["selected"]
    out, idx = [], []
    for i, e in enumerate(d, 1):
        head = (f"\\multicolumn{{5}}{{@{{}}p{{\\linewidth}}@{{}}}}{{\\textbf{{E{i} -- {e['kind']}}}: {NAME[e['algo']]} seed "
                f"{e['seed']}, test episode {e['ep_seed']}, start phase {e['start_phase']}; {e['outcome']} after "
                f"{e['length']} steps on the {e['route']} route; {e['slips']} slip{'' if e['slips'] == 1 else 's'}; success probability of its own "
                f"policy at the start {e['p0_success']:.2f} (optimal play: {e['p0_optimal']:.2f}), lowest along the way {e['p_min']:.2f}.}} \\\\")
        out.append(head)
        out.append("\\nopagebreak")
        for x in e["decisions"]:
            sc = " ".join(f"{AB[k]}{v:.2f}" for k, v in x["scores"].items())
            ps = " ".join(f"{AB[k]}{v:.2f}" for k, v in x["p_success_by_action"].items())
            state = (f"t{x['step']}: P$({x['pos'][0]},{x['pos'][1]})$, ghost $({x['ghost'][0]},{x['ghost'][1]})"
                     f"\\to({x['ghost_next'][0]},{x['ghost_next'][1]})$" +
                     (f"; walls: {','.join(AB[b] for b in x['blocked'])}" if x["blocked"] else ""))
            chosen = (f"{AB[x['chosen']]} ({'Q' if e['algo'] == 'qlearning' else '$\\pi$'}: {sc})")
            trans = (f"executed {AB[x['executed']]}{' (slip)' if x['slipped'] else ''} $\\to$ "
                     f"$({x['next_pos'][0]},{x['next_pos'][1]})$, {x['step_outcome']}")
            alt = (f"{AB[x['alternative']]}: P(succ) {x['alt_p_success']:.2f} vs {x['chosen_p_success']:.2f}; "
                   f"P(caught) {x['alt_p_capture']:.2f} vs {x['chosen_p_capture']:.2f}" +
                   (f"; best achievable here {x['best_achievable_here']:.2f}" if x['best_achievable_here'] < 0.995 else ""))
            # what remains uncertain for this decision: does the comparison depend on how the agent plays afterwards?
            qo = x["p_success_then_optimal_by_action"]
            own_gap = x["alt_p_success"] - x["chosen_p_success"]
            opt_gap = qo[x["alternative"]] - qo[x["chosen"]]
            alt += (f"; uncertain: with optimal play afterwards {qo[x['alternative']]:.2f} vs {qo[x['chosen']]:.2f}"
                    if abs(opt_gap - own_gap) >= 0.05 else "; robust to later play")
            out.append(f"{state} & {chosen} & {trans} & {alt} & {x['judgement']} \\\\")
        out.append(f"\\multicolumn{{5}}{{@{{}}p{{\\linewidth}}@{{}}}}{{\\emph{{Analysis.}} {ANALYSIS[i].replace(chr(37), chr(92) + chr(37))}}} \\\\")
        out.append("\\midrule")
        idx.append(f"E{i} & {e['kind']} & {NAME[e['algo']]} s{e['seed']} & {e['ep_seed']} & {e['outcome']} & "
                   f"{e['length']} & {e['route']} & {e['p0_success']:.2f} & {e['p_min']:.2f} \\\\")
    (T / "episodes.tex").write_text("\n".join(out[:-1]) + "\n")
    (T / "episodes_index.tex").write_text("\n".join(idx) + "\n")


def predictions():
    c = json.load(open(RESULTS / "prediction_checks.json"))
    lines = []
    for k, v in c.items():
        verdict = v["verdict"]
        if "q_half" in v:
            verdict += f" (Q-learning half: {v['q_half']}; PPO half: {v['ppo_half']})"
        lines.append(f"{k} & {v['claim'].replace('>=', '$\\geq$').replace('<=', '$\\leq$').replace('+-', '$\\pm$').replace('%', '\\%').replace('_', ' ')} & {verdict} \\\\")
    (T / "predictions.tex").write_text("\n".join(lines) + "\n")


def confirm():
    c = json.load(open(RESULTS / "confirm.json"))
    lines = []
    for n, lab in [("q_tuned", "Q-learning, tuned"), ("q_eps0.3", "Q-learning, constant $\\varepsilon$ 0.3"),
                   ("q_q0opt", "Q-learning, optimistic $Q_0=1$"), ("ppo_tuned", "PPO, tuned"),
                   ("ppo_ent0.1", "PPO, entropy 0.1")]:
        d = c[n]
        g, d1, d2 = d["greedy"], d["greedy@unseen_flip"], d["greedy@unseen_rot"]
        lines.append(f"{lab} & {f(g['success']['mean'], 3)} ({f(g['success']['sd'], 3)}) & [{f(g['success']['ci'][0], 3)}, "
                     f"{f(g['success']['ci'][1], 3)}] & {f(g['failure']['mean'], 3)} & {f(g['timeout']['mean'], 3)} & "
                     f"{f(g['route_long']['mean'])} & {f(g['len_success']['mean'], 1)} & {f(d1['success']['mean'])} & "
                     f"{f(d1['failure']['mean'])} & {f(d2['success']['mean'])} ({f(d2['success']['sd'])}) \\\\")
    (T / "confirm.tex").write_text("\n".join(lines) + "\n")


def diagnostic():
    d = json.load(open(RESULTS / "diagnostic.json"))
    st = json.load(open(RESULTS / "stats.json"))
    g = st["diag_Q_vs_own_policy_value_summary"]
    lines = [f"Q-learning (main runs) & {f(d['q_long_mean'])} (3/10) & {f(d['q_success_mean'])} & "
             f"{f(d['mean_dQ_start_UP_short_seeds'])} & {f(d['mean_dQ_start_RIGHT_all'])} & "
             f"{f(d['mean_post_decay_long_short_seeds'], 3)} & {g['greedy_action_min']:+.2f} to {g['greedy_action_max']:+.2f} \\\\",
             f"Double Q-learning & {f(d['doubleq_long_mean'])} (2/10) & {f(d['doubleq_success_mean'])} & n/c & n/c & n/c & n/c \\\\"]
    pw = json.load(open(RESULTS / "diagnostic_power.json"))
    for name, k in (("Q-learning, power extension (seeds 200--279)", "qlearning"),
                    ("Double Q-learning, power extension (seeds 200--279)", "double_q")):
        x = pw[k]
        lines.append(f"{name} & {f(x['mean_long_share'])} ({x['long_seeds']}/{x['n']}) & {f(x['success'])} & "
                     f"n/c & n/c & n/c & n/c \\\\")
    cp = json.load(open(RESULTS / "coverage_probe.json"))
    n_long = sum(x >= 0.5 for x in cp["q0opt"]["route_long"])
    lines.append(f"Optimistic $Q_0=1$ (coverage probe, seeds 0--4) & {cp['mean_long']:.2f} ({n_long}/5) & "
                 f"{sum(cp['q0opt']['success'])/5:.2f} & n/c & n/c & n/c & n/c \\\\")
    (T / "diagnostic.tex").write_text("\n".join(lines) + "\n")


def outcome_distribution():
    d = json.load(open(RESULTS / "part4_outcome_distribution.json"))
    lines = []
    for algo in ["qlearning", "ppo"]:
        for oc in ["success", "caught", "timeout"]:
            x = d[f"{algo}/{oc}"]
            if not x["n"]:
                continue
            lq, pq = x["len_q"], x["p0_q"]
            r = x["routes"]
            lines.append(f"{NAME[algo]} & {oc} & {x['n']} & {lq[2]:.0f} [{lq[1]:.0f}, {lq[3]:.0f}] & "
                         f"{pq[2]:.2f} [{pq[1]:.2f}, {pq[3]:.2f}] & {r['short']} / {r['long']} / {r['mixed'] + r['none']} \\\\")
    (T / "outcome_distribution.tex").write_text("\n".join(lines) + "\n")


def probe():
    p = json.load(open(RESULTS / "entropy_probe.json"))
    p2 = json.load(open(RESULTS / "entropy_probe2.json"))
    lines = []
    rows = [("B", "0.1 constant (Part 3)", p["constant_0.1"]), ("B", "0.1 until 30k, then 0 (probe 1)", p["annealed"]),
            ("C", "0.003 (tuned, seeds 0--4)", p2["tuned_C_seeds0_4"]), ("C", "0.1 constant (probe 2)", p2["ent0.1_C"])]
    for st, lab, x in rows:
        lines.append(f"{st} & {lab} & {sum(x['success'])/5:.2f} & {sum(x['failure'])/5:.3f} & {sum(x['timeout'])/5:.3f} & "
                     f"{sum(x['route_long'])/5:.2f} & {min(x['success']):.2f} \\\\")
    (T / "probe.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    for fn in (tuning, episodes, predictions, confirm, diagnostic, outcome_distribution, probe):
        fn()
    print("tables written")
