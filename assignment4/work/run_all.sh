#!/usr/bin/env bash
# Reproduce every result of IT3212 Assignment 4 (Group 50). About 45-50 minutes on a 12-thread CPU.
# Usage: bash run_all.sh   (from assignment4/work/, with a Python that has requirements.txt installed,
#        e.g. python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && PATH=$PWD/.venv/bin:$PATH bash run_all.sh)
set -euo pipefail
cd "$(dirname "$0")/code"
python3 00_env_reference.py     # environment checks + value-iteration calibration, map figure
python3 00b_state_figures.py    # the three prediction states (Part 1)
cp ../predictions/frozen_figures/maps.pdf ../predictions/frozen_figures/pred_states.pdf ../figures/  # keep the frozen bytes (hashes in FROZEN.txt)
python3 00c_verify_qlearning.py # correctness check: Q-learning -> Q* with uniform exploration (~3 min)
python3 01_tune.py              # equal hyperparameter-search allowance (~6 min)
python3 02_main.py              # Part 2: Settings A, B, C (+ D evaluation of B agents) (~5 min)
python3 03_mechanisms.py        # Part 3: one factor at a time, 5 seeds each (~8 min)
python3 05_timing.py            # runtime, one run at a time - run with nothing else on the machine (~2 min)
python3 09_diagnostic.py        # Part 3 diagnostic (pre-registered in predictions/diagnostic_plan.md)
python3 09b_slow_decay_audit.py  # value audit of the exploration variants (case that does not fit H2)
python3 09c_entropy_probe.py    # entropy annealing probe (pre-registered in predictions/entropy_probe_plan.md)
python3 09d_entropy_probe2.py   # discriminating entropy probe in C (predictions/entropy_probe2_plan.md)
python3 09e_coverage_probe.py   # coverage probe, optimistic Q0 (predictions/coverage_probe_plan.md)
python3 09f_diagnostic_power.py  # power extension of the diagnostic, 80+80 fresh seeds (predictions/diagnostic_power_plan.md)
python3 10_confirm.py           # confirmation on fresh seeds (~4 min)
python3 04_part2.py             # Part 2 tables and figures
python3 15_long_budget.py       # budget check: Q-learning at 400k interactions (post hoc, ~1 min)
python3 14_route_origin.py      # where tuned Q-learning's route comes from; Q* by gamma; seed counts (post hoc)
python3 16_final_round.py       # three pre-registered tests: 40-seed failure test, reward coverage, new layout D3 (~6 min)
python3 17_d3_fallback.py       # pre-registered D3 test of the transfer fallback + descriptive checks (~2 min)
python3 18_low_budget.py        # pre-registered low-budget test of the <70k branch (~2 min)
python3 06_part3.py             # Part 3 tables and figures
python3 07_predictions.py       # score the frozen predictions
python3 08_episodes.py          # Part 4 episode selection and annotation
python3 12_stats.py             # CIs, variance tests, Q vs own-policy value (added after review)
python3 13_review_update_counts.py  # Part 5 review check: when do optimistic and tuned Q-learning diverge?
python3 11_report_tables.py     # remaining LaTeX tables
cd ../report
python3 wordcount.py evidence_brief
for f in evidence_brief review_record; do pdflatex -interaction=nonstopmode $f.tex >/dev/null; pdflatex -interaction=nonstopmode $f.tex >/dev/null; done
cd ../predictions && pdflatex -interaction=nonstopmode annotations.tex >/dev/null && pdflatex -interaction=nonstopmode annotations.tex >/dev/null
echo "done"
