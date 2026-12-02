# Final round: three pre-registered tests (plan written before any of their runs)

Written 2026-12-02T11:39:06+01:00. None of the runs below exists at this point (`runs/final_round/` does not exist; the D3
map has been solved with value iteration only, no agent has been evaluated on it). Software: Python 3.14.4,
NumPy 2.4.3, PyTorch 2.15.0 CPU; a stored Q-learning run and a stored PPO run (confirmation, entropy 0.1, seed 11)
were re-trained on this machine before writing this plan and reproduced their episodes exactly.

## T1 (Part 6): which agent fails less under uncertainty?

The confirmation run left optimistic Q-learning and PPO with entropy 0.1 tied on failures with 10 seeds each
(0/10 vs 1/10 seeds with failure above 0.05), and the recommendation was decided by cost. The situation asks about
failures, so we test failures with more seeds.

- Agents: Q-learning, tuned configuration with `q_init: 1.0`; PPO, tuned configuration with `ent_coef: 0.1`.
  Setting B, 100k interactions, greedy / highest-probability evaluation with frozen parameters.
- Fresh training seeds 300–339 (40 per agent, shared). Fresh evaluation episodes 50000–50199 (200 per agent).
  Neither list is used anywhere else.
- Primary measure: per-agent failure (capture) rate. d = mean over seeds of (failure_Q − failure_PPO), paired by
  seed; 95% bootstrap CI over seeds (20,000 resamples); Wilcoxon signed-rank p also reported.
- **Rule:** optimistic Q-learning fails less iff the CI upper end < 0; PPO fails less iff the CI lower end > 0;
  otherwise the failure rates are tied.
- **Consequence (fixed now):** if PPO fails less, the recommendation for repeated operation in uncertainty changes to
  PPO with entropy 0.1. Otherwise it stays optimistic Q-learning (if tied, cost decides, as before).
- Reported, not part of the rule: success, timeout, long-route share, worst seed, seeds with failure > 0.05 (Fisher
  exact test), share of failed seeds (success < 0.9) with Wilson 95% CIs.

## T2 (Part 3): does reward coverage predict tuned Q-learning's route on fresh seeds?

The post-hoc analysis (`code/14_route_origin.py`) found that the route on which exploration reaches the fruit more
often during the first 10k interactions predicts the final route (70 of 76 agents), while the route entered more
often does not (38 of 90). This tests that claim out of sample.

- Agent: tuned Q-learning, Setting B, 100k interactions. Fresh training seeds 400–479 (80 agents). Final route from
  the held-out test episodes 10000–10199: long if the long-route share is at least 0.5.
- Predictor R (reward coverage): the route (short or long) with more successful training episodes ending by
  interaction 10,000 (a success counts for a route if its episode label is that route). Ties are excluded.
- Predictor E (entries): the route with more training episodes that entered it by interaction 10,000 (label equal to
  the route or "mixed"). Ties excluded.
- **Rule:** reward coverage is **supported** iff accuracy(R) ≥ 0.80 among non-tied agents **and**
  accuracy(R) − accuracy(E) ≥ 0.20; **contradicted** iff accuracy(R) < 0.65; otherwise **inconclusive**.

## T3 (Part 2, Setting D): a genuinely new layout

D1 and D2 are symmetries of the training map. D3 ("unseen_new") is a different layout of the same size (7×11), the
same action set, the same observation formats and the same ghost period (4); it is defined in
`code/16_final_round.py` without changing `mazeenv.py`:

    ###########
    #S...######
    #.##.....##
    #.##.###.##
    #.##.###.G#
    #........##
    ###########
    ghost: back and forth over (2,6), (2,7), (2,8)

Start (1,1), goal (4,9); three routes (11 steps via the ghost's corridor on row 2; 13 steps via column 4 or column
1 and row 5). Optimal play with slip 0.2 succeeds in 0.9975 of 400 simulated episodes (value iteration, γ = 0.99).

- Agents: the 20 Setting-B agents of the main runs (seeds 0–9 per algorithm), frozen, no further training; slip 0.2;
  greedy / highest-probability actions; test episodes 10000–10199.
- Sanity check (not a prediction): the same evaluation code applied to D2 must reproduce the stored
  `greedy@unseen_rot` success of every agent exactly.
- **Predictions:** (a) Q-learning mean success ≤ 0.10; (b) PPO mean success > Q-learning mean success;
  (c) PPO mean success < 0.70. Each is scored supported or contradicted.

## Script and output

`code/16_final_round.py` → `runs/final_round/`, `results/final_round.json`.
