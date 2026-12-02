# Low-budget test of the "below about 70k interactions" branch: plan written before any of its runs

Written 2026-12-02T12:59:43+01:00. No run of this test exists (`runs/low_budget/` does not exist).

The uncertainty recommendation says: optimistic Q-learning, but PPO with entropy 0.1 if the training budget is below
about 70k interactions. That branch rests only on success on 50 curve episodes at the 25k checkpoint of 100k-budget
runs; failure rates at low budgets were never measured, although the situation says failures matter most.

## Design

- Agents: PPO, tuned configuration with `ent_coef: 0.1`; Q-learning, tuned configuration with `q_init: 1.0` and
  the same absolute ε decay as before (1 → 0.05 over the first 10k interactions; `eps_frac` = 10,000 / budget).
- Training budgets 25,000 and 50,000 interactions (runs end there). Setting B.
- Fresh training seeds 500–519 (20 per agent and budget, shared). Fresh evaluation episodes 60000–60199 (200 per
  agent), greedy / highest-probability actions, frozen parameters. Rates per agent, then averaged over agents.

## Decision rule (fixed now)

- The branch "PPO with entropy 0.1 below about 70k" is **kept** iff, at the 25k budget, PPO's mean success is at
  least 0.80 **and** its mean failure (capture) rate is at most 0.05.
- Otherwise the branch is **replaced** by "below about 70k interactions, neither agent is adequately supported".

Reported, not part of the rule: success, failure, timeout, worst seed and seeds below 0.9 success for both agents
at both budgets.

## Script and output

`code/18_low_budget.py` → `runs/low_budget/`, `results/low_budget.json`.
