# D3 test of the transfer fallback: plan written before the evaluation

Written 2026-12-02T12:11:11+01:00. The recommendation for operation after an environment change is "none is adequately supported; if
one must be used, PPO with entropy 0.1 (supervised)". The pre-registered D3 test (`final_round_plan.md`, T3) used
only the tuned Setting-B agents, so the fallback itself was never evaluated on D3. No agent below has been evaluated
on D3 at this point.

## Design

- Agents (all already trained in Setting B, frozen, no further training):
  - PPO with entropy 0.1: confirmation seeds 10–19 (`runs/confirm`) and final-test seeds 300–339
    (`runs/final_round`), 50 agents;
  - optimistic Q-learning (Q0 = 1): the same 50 seeds from the same run groups.
- Map D3 ("unseen_new", defined in `code/16_final_round.py`), slip 0.2, greedy / highest-probability actions,
  test episodes 10000–10199 (200 per agent). Rates are per agent, then averaged over agents.

## Decision rule (fixed now)

- The fallback **PPO with entropy 0.1 is kept** in the transfer column iff its mean D3 success is at least 0.5
  **and** at least 0.1 above optimistic Q-learning's mean.
- Otherwise the fallback is **withdrawn**: the column states that no tested configuration transfers to D3 and
  recommends none, without a fallback.

## Predictions

(a) optimistic Q-learning mean D3 success ≤ 0.10; (b) PPO with entropy 0.1 mean D3 success < 0.5.

## Also computed (descriptive, no rule)

Success of optimal play on D3 under the same 200 episodes (greedy on Q* from value iteration); per-group looping
counts in `runs/diag_power` (seeds with at least 20% timeouts); like-for-like start-value gaps Q − Q* for UP and
RIGHT in the 10 main Q-learning B agents (all seeds and short-route seeds).

## Script and output

`code/17_d3_fallback.py` → `results/d3_fallback.json`.
