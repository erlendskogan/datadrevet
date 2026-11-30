"""Statistics added after the first review round (all read-only on existing runs).

- B: difference in mean success between algorithms with a bootstrap CI over seeds; SD with/without the looping seed;
  Levene test of equal variances.
- C vs B: change in failure rate with bootstrap CIs.
- Part 3 noise: tuned PPO on seeds 0-4 vs 5-9.
- Diagnostic: Fisher test of long-route seed counts (Q vs Double Q); learned start values against the agent's OWN
  policy value Q^pi (the correct comparator for overestimation), next to Q - Q*.
- Confirmation: failure-rate differences (PPO entropy 0.1 minus each alternative) with bootstrap CIs.
Output: results/stats.json
"""
import json

import numpy as np
from scipy import stats

from analysis_lib import load_model, load_runs
from common import GAMMA, RESULTS, dump, env_kwargs
from dp import policy_q_values, value_iteration
from mazeenv import MazeEnv

rng = np.random.default_rng(0)


def boot_diff(a, b, n=20_000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return [float(a.mean() - b.mean()), *map(float, np.quantile(d, [0.025, 0.975]))]


S = json.load(open(RESULTS / "part2_summary.json"))
ps = lambda k, m: S[k]["per_seed"][m]
out = {}
q, p = ps("qlearning/B", "success"), ps("ppo/B", "success")
out["B_success_diff_q_minus_ppo"] = boot_diff(q, p)
out["B_sd"] = {"q": float(np.std(q, ddof=1)), "ppo": float(np.std(p, ddof=1)),
               "ppo_without_seed0": float(np.std(p[1:], ddof=1)), "levene_p": float(stats.levene(q, p).pvalue)}
out["C_minus_B_failure"] = {a: boot_diff(ps(f"{a}/C", "failure"), ps(f"{a}/B", "failure")) for a in ["qlearning", "ppo"]}
out["ppo_tuned_B_seeds0_4_vs_5_9"] = [float(np.mean(p[:5])), float(np.mean(p[5:]))]

d = json.load(open(RESULTS / "diagnostic.json"))
nq = sum(a["heldout_long"] >= 0.5 for a in d["audit"])
nd = sum(x["long"] >= 0.5 for x in d["doubleq_per_seed"])
out["diag_fisher_long_seeds"] = {"q": nq, "doubleq": nd, "p": float(stats.fisher_exact([[nq, 10 - nq], [nd, 10 - nd]]).pvalue)}
env = MazeEnv(**env_kwargs("B"))
_, Qstar = value_iteration(env, GAMMA)
rows = []
for r in load_runs("main", "qlearning", "B"):
    m = load_model("main", "qlearning", "B", r["seed"])

    def pol(pos, ph, Q=m["Q"]):
        qq = Q[env.state_id(pos, ph)]
        best = np.flatnonzero(qq == qq.max())
        v = np.zeros(5)
        v[best] = 1 / len(best)
        return v

    Qpi = policy_q_values(env, pol, GAMMA)
    rows.append({"seed": r["seed"], "long": r["final"]["greedy"]["route_long"],
                 "Q_minus_Qpi_start_greedy": float(np.mean([m["Q"][env.state_id(env.start, ph)].max()
                                                             - Qpi[(env.start, ph)][int(np.argmax(m["Q"][env.state_id(env.start, ph)]))]
                                                             for ph in range(4)])),
                 "Q_minus_Qpi_start_RIGHT": float(np.mean([m["Q"][env.state_id(env.start, ph), 2] - Qpi[(env.start, ph)][2] for ph in range(4)])),
                 "Q_minus_Qpi_start_UP": float(np.mean([m["Q"][env.state_id(env.start, ph), 1] - Qpi[(env.start, ph)][1] for ph in range(4)])),
                 "Q_minus_Qstar_start_RIGHT": float(np.mean([m["Q"][env.state_id(env.start, ph), 2] - Qstar[(env.start, ph)][2] for ph in range(4)]))})
out["diag_Q_vs_own_policy_value"] = rows
g = [x["Q_minus_Qpi_start_greedy"] for x in rows]
out["diag_Q_vs_own_policy_value_summary"] = {"greedy_action_min": float(min(g)), "greedy_action_max": float(max(g)),
                                             "greedy_action_mean": float(np.mean(g))}


def fails(algo, tag):
    return [r["final"]["greedy"]["failure"] for r in load_runs("confirm", algo, "B", tag)]


fe = fails("ppo", "ppo-ent0p1")
out["confirm_failure_diff_ent0p1_minus"] = {"ppo_tuned": boot_diff(fe, fails("ppo", "ppo-tuned")),
                                            "q_tuned": boot_diff(fe, fails("qlearning", "q-tuned")),
                                            "q_eps0.3": boot_diff(fe, fails("qlearning", "q-eps0p3"))}


def paired(a, b, n=20_000):
    """Paired by training seed (both arms share the seed list and the same test episodes)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    bs = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return [float(d.mean()), *map(float, np.quantile(bs, [0.025, 0.975])),
            float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else None]


fo = fails("qlearning", "q-q0opt")
out["confirm_failure_diff_q0opt_minus_ent0p1_paired"] = paired(fo, fe)
out["confirm_failure_diff_q0opt_minus_ent0p1_unpaired"] = boot_diff(fo, fe)
qo = load_runs("confirm", "qlearning", "B", "q-q0opt")
ts = [c["t"] for c in qo[0]["curve"]]
mc = np.mean([[c["success"] for c in r["curve"]] for r in qo], 0)
out["q0opt_mean_curve"] = dict(zip(map(str, ts), mc.round(3).tolist()))
out["q0opt_first_t_mean_curve_ge_0.9"] = next((t for t, v in zip(ts, mc) if v >= 0.9), None)
out["confirm_failure_diff_ent0p1_minus_paired"] = {"ppo_tuned": paired(fe, fails("ppo", "ppo-tuned")),
                                                   "q_tuned": paired(fe, fails("qlearning", "q-tuned")),
                                                   "q_eps0.3": paired(fe, fails("qlearning", "q-eps0p3"))}
envC = MazeEnv(**env_kwargs("C"))
_, QC = value_iteration(envC, GAMMA)
out["optimal_start_gap_C_right_minus_up"] = float(np.mean([QC[(envC.start, ph)][2] - QC[(envC.start, ph)][1] for ph in range(4)]))
import glob, gzip
_runs = [p for p in glob.glob(str(RESULTS.parent / "runs" / "*" / "*.json.gz")) if not p.endswith("_traces.json.gz")]
_cpu = 0.0
for _p in _runs:
    with gzip.open(_p, "rt") as _f:
        _cpu += json.load(_f)["cpu_s_total"]
out["n_runs"] = len(_runs)
out["cpu_hours_total"] = _cpu / 3600
dump(out, RESULTS / "stats.json")
print(json.dumps({k: v for k, v in out.items() if k != "diag_Q_vs_own_policy_value"}, indent=1))
