"""Score every frozen Part 1 prediction (predictions/prediction_sheet.pdf) with exactly the tests written there.

Input: runs/main, results/part2_summary.json, results/part3_summary.json, results/timing.json
Output: results/prediction_checks.json, report/tables/predictions.tex
"""
from __future__ import annotations

import json

import numpy as np
from scipy.stats import spearmanr

from analysis_lib import load_model, load_runs, load_traces, ppo_probs, train_window
from common import RESULTS, ROOT, TRAIN_SEEDS, dump
from mazeenv import ACTIONS, MazeEnv

S = json.load(open(RESULTS / "part2_summary.json"))
M = json.load(open(RESULTS / "part3_summary.json"))
T = json.load(open(RESULTS / "timing.json"))
m = lambda a, c, k: S[f"{a}/{c}"][k]["mean"]
ps = lambda a, c, k: S[f"{a}/{c}"]["per_seed"][k]
checks = {}


def verdict(cond, untestable=False):
    return "untestable" if untestable else ("supported" if cond else "contradicted")


def add(key, claim, cond, evidence, untestable=False):
    checks[key] = {"claim": claim, "verdict": verdict(cond, untestable), "evidence": evidence}


def curve(a, s):
    return S["_curves"][f"{a}/{s}"]


# ---------------- P1
c25 = {(a, s): curve(a, s)["success_mean"][curve(a, s)["t"].index(25_000)] for a in ["qlearning", "ppo"] for s in "AB"}
add("P1a", "At 25k, Q-learning mean curve success >= PPO + 0.2 in A and B",
    all(c25[("qlearning", s)] >= c25[("ppo", s)] + 0.2 for s in "AB"),
    {f"{a}/{s}": round(v, 3) for (a, s), v in c25.items()})


def reach(a, s, thr=0.9):
    c = curve(a, s)
    for t, v in zip(c["t"], c["success_mean"]):
        if v >= thr:
            return t
    return 100_001


r_q, r_p = reach("qlearning", "A"), reach("ppo", "A")
add("P1b", "In A, Q-learning's mean curve reaches 0.9 at an earlier checkpoint than PPO's", r_q < r_p,
    {"qlearning": r_q, "ppo": r_p, "note": "100001 = never within 100k"})

# ---------------- P2
sd_q, sd_p = S["qlearning/B"]["success"]["sd"], S["ppo/B"]["success"]["sd"]
add("P2a", "B: PPO SD of held-out success >= 2x Q-learning's", sd_p >= 2 * sd_q, {"sd_q": sd_q, "sd_ppo": sd_p})
add("P2b", "B: PPO SD >= Q-learning SD + 0.03", sd_p >= sd_q + 0.03, {"sd_q": sd_q, "sd_ppo": sd_p})
ls, ss = ps("ppo", "B", "route_long"), ps("ppo", "B", "route_short")
add("P2c", "B: >=1 PPO seed mostly short (>=0.7) and >=1 mostly long (>=0.7)",
    max(ss) >= 0.7 and max(ls) >= 0.7, {"ppo_long_per_seed": ls, "ppo_short_per_seed": ss})

# ---------------- P3
add("P3a", "A: short share >= 0.9 for both", all(m(a, "A", "route_short") >= 0.9 for a in ["qlearning", "ppo"]),
    {a: m(a, "A", "route_short") for a in ["qlearning", "ppo"]})
add("P3b", "B: Q-learning long share >= 0.6", m("qlearning", "B", "route_long") >= 0.6, m("qlearning", "B", "route_long"))
add("P3c", "B: PPO long share <= 0.4", m("ppo", "B", "route_long") <= 0.4, m("ppo", "B", "route_long"))
add("P3d", "B: PPO failure >= Q-learning failure + 0.05",
    m("ppo", "B", "failure") >= m("qlearning", "B", "failure") + 0.05,
    {a: m(a, "B", "failure") for a in ["qlearning", "ppo"]})

# ---------------- P4
qB, qC = m("qlearning", "B", "success"), m("qlearning", "C", "success")
add("P4a", "Q-learning success in C in [0.80,0.90] and <= B - 0.05", 0.8 <= qC <= 0.9 and qC <= qB - 0.05, {"B": qB, "C": qC})
add("P4b", "Q-learning failure C >= B + 0.08", m("qlearning", "C", "failure") >= m("qlearning", "B", "failure") + 0.08,
    {"B": m("qlearning", "B", "failure"), "C": m("qlearning", "C", "failure")})
add("P4c", "Q-learning long share in C <= 0.2", m("qlearning", "C", "route_long") <= 0.2, m("qlearning", "C", "route_long"))
add("P4d", "Q-learning successful-episode length C <= B - 2",
    m("qlearning", "C", "len_success") <= m("qlearning", "B", "len_success") - 2,
    {"B": m("qlearning", "B", "len_success"), "C": m("qlearning", "C", "len_success")})
pB, pC = m("ppo", "B", "success"), m("ppo", "C", "success")
add("P4e", "PPO |success C - B| < 0.05 and successful length shorter in C",
    abs(pC - pB) < 0.05 and m("ppo", "C", "len_success") < m("ppo", "B", "len_success"),
    {"success_B": pB, "success_C": pC, "len_B": m("ppo", "B", "len_success"), "len_C": m("ppo", "C", "len_success")})

# ---------------- P5
p5a = {}
for a in ["qlearning", "ppo"]:
    runs = load_runs("main", a, "B")
    tr = [train_window(r, key="return") for r in runs]
    ho = [r["final"]["greedy"]["success"] for r in runs]
    if len(set(ho)) == 1:
        p5a[a] = {"rho": None, "untestable": True}
    else:
        p5a[a] = {"rho": float(spearmanr(tr, ho).statistic), "train_return": tr, "heldout": ho}
unt = any(v.get("untestable") for v in p5a.values())
add("P5a", "B: Spearman(training return last 10k, held-out success) < 0.5 for each algorithm",
    all(v["rho"] < 0.5 for v in p5a.values() if v["rho"] is not None), p5a, untestable=all(v.get("untestable") for v in p5a.values()))
mism = {}
for s in "ABC":
    tr = {a: S[f"{a}/{s}"]["train_return_last10k"]["mean"] for a in ["qlearning", "ppo"]}
    ho = {a: m(a, s, "success") for a in ["qlearning", "ppo"]}
    best_tr = max(tr, key=tr.get)
    best_ho = max(ho, key=ho.get)
    mism[s] = {"train_return": tr, "heldout_success": ho,
               "mismatch": abs(ho["qlearning"] - ho["ppo"]) >= 0.01 and best_tr != best_ho}
add("P5b", "In >=1 of A,B,C the algorithm with higher training return is not the one with higher held-out success",
    any(v["mismatch"] for v in mism.values()), mism)
# sanity: Q training success < greedy held-out success
add("P5-sanity", "(sanity) Q-learning training success (last 10k) < greedy held-out success, B",
    S["qlearning/B"]["train_success_last10k"]["mean"] < qB, {"train": S["qlearning/B"]["train_success_last10k"]["mean"], "heldout": qB})

# ---------------- P6 (mind-changers)
add("P6i", "(mind-changer) PPO B success within 0.02 of Q-learning's, SD no larger",
    abs(pB - qB) <= 0.02 and sd_p <= sd_q, {"ppo": pB, "q": qB, "sd_ppo": sd_p, "sd_q": sd_q,
                                            "note": "PPO above Q-learning by more than 0.02 also counts as 'competitive'"})
add("P6ii", "(mind-changer) Q-learning mean curve success in A < 0.9 at 25k", c25[("qlearning", "A")] < 0.9, c25[("qlearning", "A")])
add("P6iii", "(mind-changer) PPO >= 0.8 success on both unseen maps", m("ppo", "D1", "success") >= 0.8 and m("ppo", "D2", "success") >= 0.8,
    {"D1": m("ppo", "D1", "success"), "D2": m("ppo", "D2", "success")})

# ---------------- P7
qD1 = m("qlearning", "D1", "success")
qshort = m("qlearning", "B", "route_short")
long_seeds = [i for i, v in enumerate(ps("qlearning", "B", "route_long")) if v >= 0.5]
to_long = [ps("qlearning", "D1", "timeout")[i] for i in long_seeds]
add("P7a", "Q D1 success within +-0.15 of 0.87 x B short share; long-route seeds time out >= 90% on D1",
    abs(qD1 - 0.87 * qshort) <= 0.15 and all(t >= 0.9 for t in to_long),
    {"D1_success": qD1, "pred": 0.87 * qshort, "long_seeds": long_seeds, "their_D1_timeout": to_long,
     "second_half_untestable": len(long_seeds) == 0})
add("P7b", "Q D2 success <= 0.1 and timeouts >= 0.9", m("qlearning", "D2", "success") <= 0.1 and m("qlearning", "D2", "timeout") >= 0.9,
    {"success": m("qlearning", "D2", "success"), "timeout": m("qlearning", "D2", "timeout")})
add("P7c", "PPO D1 success <= PPO B success - 0.2", m("ppo", "D1", "success") <= pB - 0.2, {"B": pB, "D1": m("ppo", "D1", "success")})
add("P7d", "PPO D2 success <= 0.3 and > Q D2", m("ppo", "D2", "success") <= 0.3 and m("ppo", "D2", "success") > m("qlearning", "D2", "success"),
    {"ppo": m("ppo", "D2", "success"), "q": m("qlearning", "D2", "success")})

# ---------------- P8
add("P8", "PPO training wall-clock >= 10x Q-learning's", T["ratio_ppo_over_q"] >= 10,
    {"ratio": T["ratio_ppo_over_q"], "q_s": T["qlearning"]["mean_train_wall_s"], "ppo_s": T["ppo"]["mean_train_wall_s"]})

# ---------------- M1-M5 (Part 3)
V = M["variants"]
B0 = M["baseline"]


def var(inv, algo, pred):
    return [v for v in V if v["investigation"] == inv and v["algo"] == algo and pred(v)]


mean = lambda d, k: d[k]["mean"]
c03 = var("exploration", "qlearning", lambda v: v["label"] == "constant 0.3")[0]
f10 = var("exploration", "qlearning", lambda v: v["config"]["eps_kind"] == "linear" and v["config"]["eps_frac"] == 0.1)[0]
f90 = var("exploration", "qlearning", lambda v: v["config"]["eps_kind"] == "linear" and v["config"]["eps_frac"] == 0.9)[0]
add("M1a", "Constant eps=0.3: Q greedy long share >= tuned", mean(c03, "route_long") >= mean(B0["qlearning"], "route_long"),
    {"const0.3": mean(c03, "route_long"), "tuned": mean(B0["qlearning"], "route_long")})
add("M1b", "10% decay long share < 90% decay long share", mean(f10, "route_long") < mean(f90, "route_long"),
    {"10%": mean(f10, "route_long"), "90%": mean(f90, "route_long"),
     "note": "tuned config already decays over 10%; the 'fast' variant is identical to the tuned one" if
     B0["qlearning"]["config"]["eps_frac"] == 0.1 else ""})
m2 = {}
for algo in ["qlearning", "ppo"]:
    g9 = var("horizon", algo, lambda v: v["config"]["gamma"] == 0.9)[0]
    base_long = mean(B0[algo], "route_long")
    long_ok = (mean(g9, "route_long") <= base_long - 0.3) if base_long >= 0.3 else (mean(g9, "route_long") <= 0.05)
    m2[algo] = {"fail_0.9": mean(g9, "failure"), "fail_0.99": mean(B0[algo], "failure"), "long_0.9": mean(g9, "route_long"),
                "long_0.99": base_long, "ok": bool(long_ok and mean(g9, "failure") > mean(B0[algo], "failure"))}
add("M2", "gamma=0.9: higher failure and much lower long share, both algorithms", all(v["ok"] for v in m2.values()), m2)
e0 = [d for d in var("entropy", "ppo", lambda v: True) + [B0["ppo"]] if d["config"]["ent_coef"] == 0.0][0]
e3 = [d for d in var("entropy", "ppo", lambda v: True) + [B0["ppo"]] if d["config"]["ent_coef"] == 0.03][0]
e10 = [d for d in var("entropy", "ppo", lambda v: True) + [B0["ppo"]] if d["config"]["ent_coef"] == 0.1][0]
add("M3a", "ent 0.03 and 0.1 each give higher long share than 0",
    mean(e3, "route_long") > mean(e0, "route_long") and mean(e10, "route_long") > mean(e0, "route_long"),
    {"0": mean(e0, "route_long"), "0.03": mean(e3, "route_long"), "0.1": mean(e10, "route_long")})
add("M3b", "ent 0.1 lowers argmax success by <= 0.05 but sampled success by > 0.05 (vs tuned)",
    mean(B0["ppo"], "success") - mean(e10, "success") <= 0.05 and
    mean(B0["ppo"], "sampled_success") - mean(e10, "sampled_success") > 0.05,
    {"argmax_tuned": mean(B0["ppo"], "success"), "argmax_0.1": mean(e10, "success"),
     "sampled_tuned": mean(B0["ppo"], "sampled_success"), "sampled_0.1": mean(e10, "sampled_success")})
lr_all = var("update_size", "ppo", lambda v: True) + [B0["ppo"]]
lr2 = [d for d in lr_all if d["config"]["lr"] == 1e-2][0]
lr4 = [d for d in lr_all if d["config"]["lr"] == 1e-4][0]
reach4 = [max([c for c in curves], default=0) for curves in lr4["curves"]]
mean_curve4 = np.mean(np.array(lr4["curves"]), 0)
add("M4a", "PPO lr=1e-2 larger SD of held-out success than tuned", lr2["success"]["sd"] > B0["ppo"]["success"]["sd"],
    {"sd_1e-2": lr2["success"]["sd"], "sd_tuned": B0["ppo"]["success"]["sd"]})
add("M4b", "PPO lr=1e-4 mean curve has not reached 0.9 by 100k", mean_curve4.max() < 0.9, {"max_mean_curve": float(mean_curve4.max())})
qa = var("update_size", "qlearning", lambda v: True) + [B0["qlearning"]]
a8 = [d for d in qa if d["config"]["alpha"] == 0.8][0]
a1 = [d for d in qa if d["config"]["alpha"] == 0.1][0]
add("M4c", "Q alpha=0.8 lower B success than alpha=0.1", mean(a8, "success") < mean(a1, "success"),
    {"0.8": mean(a8, "success"), "0.1": mean(a1, "success")})
ep = var("data_reuse", "ppo", lambda v: True) + [B0["ppo"]]
ep1 = [d for d in ep if d["config"]["n_epochs"] == 1][0]
ep10 = [d for d in ep if d["config"]["n_epochs"] == 10][0]
ep40 = [d for d in ep if d["config"]["n_epochs"] == 40][0]
add("M5a", "1 epoch lower curve success at 25k than 10", mean(ep1, "curve25k") < mean(ep10, "curve25k"),
    {"1": mean(ep1, "curve25k"), "10": mean(ep10, "curve25k")})
add("M5b", "40 epochs: higher clip fraction and larger success SD than 10",
    mean(ep40, "clipfrac") > mean(ep10, "clipfrac") and ep40["success"]["sd"] > ep10["success"]["sd"],
    {"clip_40": mean(ep40, "clipfrac"), "clip_10": mean(ep10, "clipfrac"), "sd_40": ep40["success"]["sd"], "sd_10": ep10["success"]["sd"]})


# ---------------- States S1-S3
def q_state(setting, sid):
    rows = []
    for s in TRAIN_SEEDS:
        mdl = load_model("main", "qlearning", setting, s)
        q, n = mdl["Q"][sid], mdl["N"][sid]
        best = set(np.flatnonzero(q == q.max()).tolist())
        rows.append({"seed": s, "Q": np.round(q, 4).tolist(), "N": n.tolist(), "testable": int(n.sum()) >= 50,
                     "argmax_set": sorted(ACTIONS[i] for i in best)})
    return rows


def ppo_state(setting, maze, pos, phase):
    env = MazeEnv(maze)
    f = env.features(pos, phase)
    rows = []
    for s in TRAIN_SEEDS:
        net = load_model("main", "ppo", setting, s)
        p, v = ppo_probs(net, f)
        rows.append({"seed": s, "probs": dict(zip(ACTIONS, np.round(p, 4).tolist())), "top": ACTIONS[int(np.argmax(p))],
                     "value": float(v)})
    return rows


env = MazeEnv("train")
s1q = q_state("B", env.state_id((3, 4), 2))
s1p = ppo_state("B", "train", (3, 4), 2)
tq = [r for r in s1q if r["testable"]]
add("S1", "Q: LEFT in >=70% of testable seeds; PPO: RIGHT top in >=6/10",
    (len(tq) > 0 and np.mean([r["argmax_set"] == ["LEFT"] for r in tq]) >= 0.7) and sum(r["top"] == "RIGHT" for r in s1p) >= 6,
    {"q": s1q, "ppo": s1p, "q_testable": len(tq),
     "q_left_share": float(np.mean([r["argmax_set"] == ["LEFT"] for r in tq])) if tq else None,
     "ppo_right_count": sum(r["top"] == "RIGHT" for r in s1p)}, untestable=False)
checks["S1"]["q_half"] = verdict(len(tq) > 0 and np.mean([r["argmax_set"] == ["LEFT"] for r in tq]) >= 0.7, untestable=len(tq) == 0)
checks["S1"]["ppo_half"] = verdict(sum(r["top"] == "RIGHT" for r in s1p) >= 6)

s2q = q_state("A", env.state_id((3, 4), 3))
s2p = ppo_state("A", "train", (3, 4), 3)
tq2 = [r for r in s2q if r["testable"]]
q_ok = len(tq2) > 0 and not any("RIGHT" in r["argmax_set"] for r in tq2)
p_ok = sum(r["probs"]["RIGHT"] >= 0.2 for r in s2p) >= 3
add("S2", "Q: RIGHT in no testable seed (control); PPO: P(RIGHT) >= 0.2 in >= 3/10", q_ok and p_ok,
    {"q": s2q, "ppo": s2p, "q_testable": len(tq2), "ppo_count_p_right_ge_0.2": sum(r["probs"]["RIGHT"] >= 0.2 for r in s2p)})
checks["S2"]["q_half"] = verdict(q_ok, untestable=len(tq2) == 0)
checks["S2"]["ppo_half"] = verdict(p_ok)

s3p = ppo_state("B", "unseen_rot", (3, 9), 2)
first = []
for s in TRAIN_SEEDS:
    tr = load_traces("main", "qlearning", "B", s)["unseen_rot/greedy"]
    acts = [ep["steps"][0][3] for ep in tr if ep["start_phase"] == 2]
    cnt = np.bincount(acts, minlength=5)
    first.append({"seed": s, "n": len(acts), "shares": dict(zip(ACTIONS, np.round(cnt / max(1, len(acts)), 3).tolist())),
                  "max_share": float(cnt.max() / max(1, len(acts)))})
q_ok = all(r["max_share"] <= 0.4 for r in first)
nd = sum(r["top"] == "DOWN" for r in s3p)
nl = sum(r["top"] == "LEFT" for r in s3p)
p_ok = nd >= 5 and nl <= 3
add("S3", "Q: no first action > 0.4 share (control); PPO: DOWN top in >=5/10 and LEFT in <=3/10", q_ok and p_ok,
    {"q_first_actions": first, "ppo": s3p, "ppo_down": nd, "ppo_left": nl})
checks["S3"]["q_half"] = verdict(q_ok)
checks["S3"]["ppo_half"] = verdict(p_ok)

dump(checks, RESULTS / "prediction_checks.json")
for k, v in checks.items():
    print(f"{k:10s} {v['verdict']:13s} {v['claim']}")
