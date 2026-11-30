# Coverage probe: plan written before the runs

## Claim under test
The brief's post-hoc account says that within 100k interactions, Q-learning learns the route its exploration
visits most ("coverage").

## Probe
Optimistic initialisation Q0 = 1.0 (the maximum return). Untried actions then look attractive, so the greedy
policy itself explores systematically, including the long route. Everything else is the tuned Q-learning
configuration: alpha 0.05, epsilon linear 1→0.05 over 10k, gamma 0.99. Setting B, seeds 0–4, 100k interactions,
the same 200 test episodes. Reference: tuned Q-learning on seeds 0–4 (`runs/main`, long share 0.20).

## Decision rule
| Result for mean held-out long-route share | Verdict |
|---|---|
| ≥ 0.5 | Coverage supported (broader exploration changes the learned route) |
| ≤ 0.25 | Coverage not supported |
| In between | Inconclusive |
Written 2026-11-11T11:19:04+01:00; no coverage-probe runs exist: 0
