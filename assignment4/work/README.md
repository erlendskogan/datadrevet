# IT3212 Assignment 4, Group 50: Q-learning vs PPO on MiniMsPacMan

MiniMsPacMan is a grid abstraction of MsPacMan (our option). Ms Pac-Man must reach the fruit while one ghost patrols a
lane across the short route. Settings A–D follow the brief. The environment, the representations and the plan are
described in `predictions/prediction_sheet.pdf`, which was frozen before any training.

## Reproduce

Requirements: `requirements.txt` (Python 3.13–3.14, NumPy 2.4.3, PyTorch 2.10–2.15 CPU, SciPy 1.17–1.18, Matplotlib 3.10.8), and pdflatex
for the PDFs. For example: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && PATH=$PWD/.venv/bin:$PATH bash run_all.sh`.

```bash
bash run_all.sh          # every run, table, figure and PDF; about 45-50 min on a 12-thread CPU
```

The **main experiment alone** is `cd code && python3 01_tune.py && python3 02_main.py && python3 04_part2.py`.

## Deliverables

| Brief item | File |
|---|---|
| 1. Executable scripts | `code/` (run order in `run_all.sh`) |
| 2. Experiment records | `runs/<group>/<algo>_<setting>_s<seed>[_tag].json.gz`, one per trained agent: config, environment, seed, software versions, every training episode, learning curve, held-out per-episode outcomes. Also `_model.npz` (Q-table with update counts, or PPO weights) and, for `runs/main`, `_traces.json.gz` (every evaluation step with Q-values or action probabilities). Logs: `results/*.log`. |
| 3. Prediction sheets | `predictions/prediction_sheet.pdf` (the version submitted for Part 1 on Canvas: frozen, with only its AI-assistance paragraph corrected on 12 Nov; SHA-256 in `predictions/FROZEN.txt`, figures kept in `predictions/frozen_figures/`), `predictions/annotations.pdf`, pre-registered plans with SHA-256 files: `predictions/diagnostic_plan.md` (Part 3 diagnostic), `entropy_probe_plan.md`, `entropy_probe2_plan.md`, `coverage_probe_plan.md`, `diagnostic_power_plan.md` (power extension of the diagnostic, 2 Dec), `final_round_plan.md` (three final tests, 2 Dec), `d3_fallback_plan.md` (D3 test of the transfer fallback, 2 Dec), `low_budget_plan.md` (low-budget test, 2 Dec) |
| 4. Evidence brief | `report/evidence_brief.pdf` (submitted separately as `IT3212_A4_Group50_evidence_brief.pdf`) (body ≤ 2,000 words; `report/wordcount.py`) |
| 5. Review record | `report/review_record.pdf` (submitted separately as `IT3212_A4_Group50_review_record.pdf`); minutes of the team meeting, 30 November 2026: `report/review_minutes_2026-11-30_NO.pdf` (Norwegian) |
| AI assistance | `AI_assistance.md` |

## Scripts

| Script | Purpose | Output |
|---|---|---|
| `mazeenv.py` | environment; maps `train`, `unseen_flip` (D1), `unseen_rot` (D2) | |
| `agents.py` | tabular Q-learning (and Double Q), PPO | |
| `runlib.py` | training loop, learning-curve and held-out evaluation, logging | |
| `common.py` | settings, budget, seed lists (fixed before training) | |
| `dp.py` | value iteration and exact policy evaluation (calibration, Part 4) | |
| `00_env_reference.py`, `00b_state_figures.py` | calibration, map and state figures | `results/env_reference.json`, `pred_states_dp.json` |
| `00c_verify_qlearning.py` | correctness check of Q-learning against Q* | `results/verify_qlearning.json` |
| `01_tune.py` | same search allowance per algorithm (validation episodes only) | `results/tuning.json`, `runs/tune` |
| `02_main.py` | Part 2: A, B, C × 10 seeds × 2 algorithms; D = B agents on the unseen maps | `runs/main` |
| `03_mechanisms.py` | Part 3: 29 one-factor variants × 5 seeds | `runs/mech`, `results/mech_index.json` |
| `05_timing.py` | runtime, one run at a time | `results/timing.json` |
| `09_diagnostic.py` | Part 3 diagnostic (Double Q plus value audit) | `runs/diag`, `results/diagnostic.json` |
| `09b_slow_decay_audit.py` | value audit of the exploration variants (slow-decay anomaly) | `results/slow_decay_audit.json` |
| `09c_entropy_probe.py` | entropy annealing probe (pre-registered) | `runs/probe`, `results/entropy_probe.json` |
| `09d_entropy_probe2.py` | discriminating entropy probe in Setting C (pre-registered) | `runs/probe`, `results/entropy_probe2.json` |
| `09e_coverage_probe.py` | coverage probe: Q-learning with optimistic Q0 (pre-registered); loop check | `runs/coverage`, `results/coverage_probe.json` |
| `09f_diagnostic_power.py` | power extension of the diagnostic: Q-learning vs Double Q, fresh seeds 200–279 (pre-registered; run under Python 3.14.4, stored runs reproduce exactly) | `runs/diag_power`, `results/diagnostic_power.json` |
| `12_stats.py` | CIs, variance tests, Q vs own-policy value | `results/stats.json` |
| `13_review_update_counts.py` | Part 5 review check (post hoc): route shares while ε decays, update counts, Q − Q* and Q(RIGHT) − Q(UP) at the start, optimistic vs tuned Q-learning; long-route end counts of the slow-decay variant | `results/review_update_counts.json` |
| `10_confirm.py` | confirmation on fresh seeds 10–19 and episodes 40000–40199 | `runs/confirm`, `results/confirm.json` |
| `15_long_budget.py` | budget check (post hoc): Q-learning tuned (seeds 0–9) and optimistic Q0 = 1 (seeds 10–19) at 400k interactions, same 10k ε decay | `runs/long_budget`, `results/long_budget.json` |
| `14_route_origin.py` | route origin of tuned Q-learning (entered vs reached the fruit in the first 10k), Q* at the start by γ, confirmation seed counts, Fisher test for Setting A (post hoc) | `results/route_origin.json` |
| `16_final_round.py` | three pre-registered tests (`predictions/final_round_plan.md`): T1 optimistic Q vs PPO entropy 0.1, 40 fresh seeds 300–339, episodes 50000–50199; T2 reward coverage on fresh seeds 400–479; T3 new layout D3 for the Setting-B agents | `runs/final_round`, `results/final_round.json` |
| `17_d3_fallback.py` | pre-registered D3 test of the transfer fallback (`predictions/d3_fallback_plan.md`); optimal play on D3; looping counts; like-for-like start-value gaps | `results/d3_fallback.json` |
| `18_low_budget.py` | pre-registered low-budget test (`predictions/low_budget_plan.md`): PPO entropy 0.1 vs optimistic Q at 25k and 50k interactions, seeds 500–519, episodes 60000–60199 | `runs/low_budget`, `results/low_budget.json` |
| `04_part2.py`, `06_part3.py` | tables and figures | `results/part2_summary.json`, `part2_per_seed.csv`, `part3_summary.json`, `figures/` |
| `07_predictions.py` | scores every frozen prediction | `results/prediction_checks.json` |
| `08_episodes.py` | Part 4 selection and annotation | `results/part4_episodes.json`, `part4_outcome_distribution.json` |
| `11_report_tables.py` | LaTeX tables | `report/tables/` |

## File timestamps

All files that existed before 2 December 2026 carry the modification time of a later git checkout (2 Dec, 10:33), so
the order of plan and runs for the November pre-registrations rests on each plan's "Written" line, its SHA-256 file and
the git history (first commit 30 Nov), not on file times. The plans written on 2 December (`diagnostic_power_plan.md`,
`final_round_plan.md`, `d3_fallback_plan.md`, `low_budget_plan.md`) precede their run and result files by their file times.

## Seeds

- Training: 0–9 (main), 0–4 (Part 3 and the probes), 10–19 (confirmation), 200–279 (diagnostic power extension), 300–339, 400–479 and 500–519 (final pre-registered tests)
- Tuning: 100–102
- Validation episodes: 20000–20099
- Curve episodes: 30000–30049
- Test episodes: 10000–10199
- Confirmation episodes: 40000–40199
- Final-test episodes: 50000–50199 (T1), 60000–60199 (low-budget test)
- Q-learning check: 900–902

## Hardware and software

AMD Ryzen 5 7535U (12 threads), no GPU, Linux 6.17. Python 3.13.7, NumPy 2.4.3, PyTorch 2.10.0 (one thread per run),
SciPy 1.17.1, Matplotlib 3.10.8. Runs execute 11 at a time, except `05_timing.py`.

Added on 2 December 2026 (`09f`, `14`–`18`): AMD Ryzen 7 5800X (16 threads), Linux 7.0, Python 3.14.4,
NumPy 2.4.3, SciPy 1.18.1, PyTorch 2.15.0 (CPU). Re-running stored Q-learning and PPO runs on this machine reproduced their
episodes exactly.
