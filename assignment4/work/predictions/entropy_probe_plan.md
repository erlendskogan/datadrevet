# Part 3 follow-up probe: why does an entropy bonus of 0.1 help PPO? Plan written before the runs

Written 2026-11-11T11:05:33+01:00. No annealing runs exist yet.

## Two explanations

- **E1, exploration.** The bonus keeps the safe route sampled until its value is learned. Once the route is learned,
  the bonus is no longer needed.
- **E2, changed objective.** The bonus changes what is optimal. A policy that must stay random prefers the route where
  its own random actions are harmless, which is the long route. Take away the bonus and the preference goes with it.

## Probe

PPO, tuned configuration, entropy coefficient 0.1 for the first 30k interactions, then 0 for the rest. Setting B,
seeds 0–4, budget 100k, the same 200 test episodes. We compare with the constant-0.1 runs from Part 3 (runs/mech).

## Decision rule

| Outcome of the annealed runs | Verdict |
|---|---|
| Mean long-route share ≥ 0.8 **and** mean success ≥ 0.95 | E1 favoured (early diversity is enough) |
| Mean long-route share ≤ 0.5 | E2 favoured (ongoing bonus needed) |
| Anything else | Inconclusive |
