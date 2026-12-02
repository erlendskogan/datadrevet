# Part 3 diagnostic, power extension: plan written before any of its runs

Written 2026-12-02T10:48:34+01:00. Revision note: a first version (SHA-256 02757b5c…, 2026-12-02T10:47:58+01:00) used 60 seeds per
group and the rule "d ≥ 0.3 and p < 0.05". Before any run, a simulation showed that this rule detects a true d of 0.3
only about half the time (an observed d must exceed the true one), not "roughly 0.9" as that version said. It was
replaced by this version; no run of this extension existed at either time (`runs/diag_power/` did not exist).

The original diagnostic (`diagnostic_plan.md`, 10 vs 10 seeds) returned H2, but its only intervention, Double
Q-learning, could not discriminate (3/10 vs 2/10 long-route seeds, Fisher p = 1.0). This extension repeats that
intervention with enough seeds to detect the effect size the original rule was built around (a long-share increase
of 0.3).

## Design (one factor changed: the Q-learning target)

- Q-learning, tuned configuration (`results/tuning.json`), and Double Q-learning with the same configuration plus
  `double: True`. Nothing else changes.
- Setting B, 100k interactions per run.
- Fresh training seeds 200–279 (80 per algorithm, shared by both). They are used nowhere else.
- Evaluation: the usual 200 held-out test episodes (10000–10199), greedy actions, frozen parameters. No result from this
  extension is used to choose or tune any configuration.

## Measures

- A seed is a **long-route seed** if its held-out long-route share is at least 0.5.
- **d** = (share of long-route seeds under Double Q) − (share under Q-learning).
- 95% CI for d: Newcombe's hybrid score interval (Wilson intervals per group). Fisher exact test on the 2×2 table,
  one-sided (alternative: Double Q has more long-route seeds); the two-sided p is also reported.
- Also reported, not part of the rule: mean success, failure and timeout per agent; mean long share.

## Decision rule (fixed now)

- **Maximisation bias drives the route choice (H1 supported)** iff one-sided Fisher p < 0.05 **and** d ≥ 0.15.
- **Maximisation bias does not drive it by 0.3 or more (consistent with H2)** iff the upper end of the 95% CI for d
  is below 0.3 (0.3 is the effect size in `diagnostic_plan.md`).
- Anything else is **inconclusive**, and is reported as such.

Simulated operating characteristics (3,000 draws, Q-learning long share 0.3, 80 seeds per group): if Double Q
raises the share by 0.3, the rule returns H1 in 97% of draws; if it changes nothing, it returns "consistent with
H2" in 98%; if it raises it by 0.1, H1 in 27% and "consistent with H2" in 73%. The original 10 vs 10 design detects a
0.3 increase in about 25% of draws.

## Script and output

`code/09f_diagnostic_power.py` → `runs/diag_power/`, `results/diagnostic_power.json`.
