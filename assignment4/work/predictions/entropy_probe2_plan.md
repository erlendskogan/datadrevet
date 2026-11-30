# Entropy probe 2 (discriminating test): plan written before the runs

## Why a second probe
Probe 1 (`entropy_probe_plan.md`) annealed the bonus in Setting B. But in B the long route is optimal even without the
bonus, so both explanations predicted what we saw. Probe 1 could not tell them apart (pointed out in review).

## Explanations
- **X1, keep sampling.** The bonus only keeps actions diverse, so the agent learns the reward-optimal route.
- **X2, objective shift.** The bonus changes what is optimal, towards routes where the agent's own randomness is
  harmless, which is the long route.

## Probe
Setting C (step penalty −0.04), where the reward-optimal route is the short one (value iteration: 0.85 success,
short route). PPO with the tuned configuration, but a constant entropy coefficient of 0.1. Seeds 0–4, 100k
interactions, the same 200 test episodes.

Reference: tuned PPO in C (`runs/main`, seeds 0–4), whose long share is 0.00.

## Decision rule
| Result for mean long-route share in the held-out episodes | Verdict |
|---|---|
| ≥ 0.5 | X2 favoured (the bonus changes the objective) |
| ≤ 0.2 | X1 favoured (the agent follows the reward) |
| in between | Inconclusive |
Written 2026-11-11T11:13:10+01:00; runs/probe has no *_C_* files: 0
