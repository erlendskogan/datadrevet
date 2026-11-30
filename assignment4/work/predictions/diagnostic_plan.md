# Part 3 diagnostic: plan written before the diagnostic was run

Written 2026-11-11T10:19:30+01:00. Main (Part 2) results exist at this point; the diagnostic runs and the value audit do not.

## The case that does not fit

Prediction P3(b) said that in Setting B, Q-learning's off-policy max backups would carry the safe long route's value back to
the start, giving a long-route share of at least 0.6. Observed: mean long share 0.30. 7 of 10 seeds take the short route in
almost every episode, and 3 seeds take the long route in every episode.

## Two competing explanations

- **H1, maximisation bias.** The max over noisy estimates near the crossing inflates the short route's values (the slip makes
  targets noisy), so the greedy policy over-values crossing. This is a property of the Q-learning target.
- **H2, exploration ended before the long route's value had propagated (stale values).** The tuned epsilon decays to 0.05
  within the first 10k interactions. The 12-step long route needs its value backed up step by step from the goal. Once the
  greedy policy commits to the short route, the long-route states are rarely visited, and their Q-values stay
  underestimated. This is a property of the exploration schedule and the update count, not of the max operator.

## Diagnostic: one intervention plus one audit

1. **Double Q-learning** (van Hasselt 2010) with the tuned configuration (alpha, epsilon schedule, gamma, budget), Setting B,
   training seeds 0–9 and the same 200 held-out episodes. It removes the maximisation bias and keeps the exploration
   identical.
2. **Value audit** of the 10 main Q-learning B agents. No new training. For each:
   - learned minus optimal Q at the start state, averaged over the 4 ghost phases, for UP (long) and for RIGHT (short);
   - the long-route share of training episodes after the epsilon decay (interactions > 10k).

## Decision rule (fixed now)

- **H1 supported** iff Double Q raises the mean long share by at least 0.3 over Q-learning (10 vs 10 seeds), **and** the
  short-route values are overestimated: mean of Q(start,RIGHT) − Q*(start,RIGHT) > +0.02.
- **H2 supported** iff Double Q changes the mean long share by less than 0.15, **and**, for the short-route seeds (long share
  < 0.5):
  - Q(start,UP) − Q*(start,UP) < −0.05 on average;
  - their post-decay long-route share of training episodes is below 0.05.
- Anything else is **inconclusive**. We report it as such.
