# Reviewer disagreements and how they were resolved

Internal working log. It is not part of the submission. Three reviewer roles were used: **L** = the course lecturer
(the rubric), **R** = a sceptical RL researcher (validity) and **G** = a busy grader (readability, findability).
Earlier rounds used a rubric grader (**E**) and a fact-checker (**F**).

**Hard constraint:** the brief may have at most 2,000 words, counting body text, appendix prose and episode analyses.
Tables and captions are free. Rule of thumb when reviewers pull in opposite directions:

| Request | How it is handled |
|---|---|
| "Expand" (detail, justification) | Goes into tables or captions |
| "More concrete" | A number replaces an adjective |
| "Condense" | Applies to the body text |

## Round 1 (three parallel reviewers)

| # | Topic | Pulls one way | Pulls the other way | Resolution |
|---|---|---|---|---|
| 1 | Why a grid abstraction | E (earlier): add it to the body [EXPAND] | R: move it to a caption to save words [CONDENSE] | Moved to the map-figure caption, next to the figure. Visible, costs no words. |
| 2 | Part 6 uncertainty, evidence 2 | E: add Q-learning's best variant for fairness [EXPAND]; R: add paired CIs [CONCRETE] | G: "slash pairs make the reader decode", wants it shorter [CONDENSE] | One line of failure differences with CIs against all three alternatives. The full numbers stay in Table 8. |
| 3 | Part 3 per-seed figure | G: hard to read, drop it [CONDENSE] | R and L: noise and multiplicity are central, so per-seed spread matters [EXPAND] | Kept, made larger and more readable, moved to the appendix. |
| 4 | Diagnostic verdict | E, F (earlier): "H2 supported" with three signals is good | R: weak comparator; only Double Q discriminates, and it is underpowered (Fisher p = 1.0) | The rule's verdict is still reported, plus an explicit statement that it is weak. Added Q − Q^π (the right comparator), which shows no overestimation. The coverage account is labelled post hoc. |
| 5 | Part 4 "bad luck" | E and L: the "poor vs unlucky" decomposition is a strength, keep it | R: the yardstick (own continuation) cannot see a bad route choice; E7/E8 are time-limit artefacts | Three yardsticks in the table (own policy, without time limit, optimal play). E9/E10 now read "final step bad luck, route not"; E7/E8 now read "poor only under the time limit". |
| 6 | Entropy mechanism | L: fine as is | R: stated causally, missing a competing explanation [EXPAND], needs an experiment | Competing explanation E2 added. A small pre-registered probe was run (E1 favoured), and its results are in a table. |
| 7 | Part 3 conclusions ("best") | E: liked clear winners [CONCRETE] | R: 28 comparisons at 5 seeds, so it is noise [FIX] | Caption: "differences below about 0.25 are within seed noise". Text: "highest within noise". Only entropy 0.1 was confirmed. |
| 8 | B: "PPO's SD is twice Q-learning's" | E: P2 is supported, so say it | R: caused by one looping seed; Levene p = 0.21 | Both are kept: "twice … but only because of the looping seed (without it 0.09; p = 0.21)". The verdict on the frozen prediction does not change. |
| 9 | Part 4 selection rule | G and L: show the distribution behind "typical" [EXPAND] | Word budget | New free table (Table 5) with medians and IQR. The rule moved from the body to its caption. |
| 10 | Demo, evidence 2 | E (earlier): Q-values in S2 are good evidence | L: "exact outcome probabilities" exist for both agents, so they do not separate them | Replaced by PPO's late failures in A (a live demo could fail), with Q-values as the explanation. |
| 11 | Review-record guide | — | L: "3a anbefales" steers the team's judgement | Changed to neutral wording ("3a, 3b eller deres egen; skriv hvorfor"). |

## Things all reviewers said should NOT be changed
- The "supported iff" format and the freeze record; the confirmation run on fresh seeds; "None is adequately
  supported" for transfer.
- The capture decomposition (390 captures); the three limitations; the four principles; the no-universal-winner
  statement.
- Table 2 and the learning-curve caption (smoothing and evaluation frequency).
- The red DRAFT box and the [TEAM] fields in the review record (no fabricated peer feedback).

## Round 2 (same reviewers re-checking)

Scores in round 2:

| Reviewer | Result |
|---|---|
| L | 142/150 |
| R | P2 17, P3 15, P4 17, P6 26 |
| G | P2 19, P3 19, P4 18, P5 27, P6 24 (28 once the table is moved) |

| # | Topic | Pulls one way | Pulls the other way | Resolution |
|---|---|---|---|---|
| 12 | Entropy probe 1 | L: good, keep it | R: does not discriminate, since the long route is optimal in B anyway | R is right. Pre-registered **probe 2** in C, where the reward favours the short route: long share 0.01, so X1 is favoured. Probe 1 is kept and labelled non-discriminating. |
| 13 | Part 6 uncertainty, evidence 2 | R: add paired CIs [CONCRETE] | G: three CIs in one cell is unreadable [CONDENSE] | The cell now reads "lowest failure of 4 candidates; all paired CIs exclude 0 (Table 8)". The numbers are in the Table 8 caption. |
| 14 | "Best" in Part 3 | E (earlier): wanted clear winners | L and R: contradicts the noise threshold | Changed to "scores highest"; the trailing disclaimer sentence was removed. |
| 15 | Noise threshold | L: one threshold (0.25) does not fit Q-learning (SD 0.09) | — | Caption now gives separate thresholds: PPO about 0.25, Q-learning about 0.1. |
| 16 | "H1 unlikely" | L: accepted | R: a bias of ≤0.02 could still flip a 0.017 gap | Text: "no overestimation above 0.02, though a bias that small cannot be excluded at a 0.017 route gap". |
| 17 | E1/E2 naming | — | G: clashes with episodes E1–E10 | Renamed X1/X2 in the brief; the caption maps them to E1/E2 in the plan file, which cannot be edited. |
| 18 | Table 6 floating to the last page | G and L: hard to find | — | `[H]` placement plus a pointer sentence; it is now on page 7. |
| 19 | Figure 6 labels | G: still small and rotated | — | Labels are now horizontal, with two-line names. |

## Round 3 (three fresh reviewers)

Scores: full-rubric grader 139/150. Methods reviewer P2 17, P3 16, P4 15, P6 21 (before the round-3 fixes). The
consistency checker found the documents "largely consistent", with 19 minor items.

| # | Topic | Pulls one way | Pulls the other way | Resolution |
|---|---|---|---|---|
| 20 | Coverage account | Earlier reviewers: keep it labelled "post hoc, untested" | Grader: test it [CONCRETE] | Pre-registered optimistic-Q0 probe: 5/5 long. Confirmed on fresh seeds; the text now says "supported". |
| 21 | Recommendation 2 | Earlier rounds: PPO with entropy 0.1 | Methods reviewer: our own change condition is now triggered | Changed to optimistic Q-learning, with PPO kept for budgets under 70k. The failure tie (p = 0.75) is stated openly. |
| 22 | Probe 2 "favours X1" | R (round 2) asked for probe 2 | Methods reviewer: it bounds the shift (<0.044) but does not exclude a smaller one | Text: "rules out a shift larger than 0.044; a smaller one could still decide B". |
| 23 | H1 hedge | R (round 2): bias ≤0.02 cannot be excluded | Methods reviewer: too timid, since UP is under-valued by 0.46 | Combined: "start values within ±0.03 while UP is under-valued by 0.46: staleness, not overestimation". |
| 24 | Surprising failures | Earlier: one-step capture probability | Grader: degenerate (all 0.05) | Highest start success probability; E9/E10 re-selected and the revision disclosed. |
| 25 | Over- vs under-explained | Grader: Part 3 hedging is repeated three times (over-explained); "why entropy over 20 epochs" is under-explained | — | Hedges merged into one sentence. The epochs question is moot, because the recommendation changed. |

## Part 5 finalisation (30 Nov 2026): reviewer conflicts and resolutions

| Conflict | Resolution |
|---|---|
| Methods reviewer: the update-count check shows Q0 = 1 *does* give more coverage (60k vs 22k), while the first-draft wording said "not explored more". | Reframed everywhere: elimination is *how* optimism produces coverage (not ε-phase coverage). "Even's mechanism is supported, not 'not explored more'". |
| Compliance reviewer: add AI labels and caveats (more words) vs. the 1,000-word limit. | Labels kept; cut role-free detail, compressed the AI "next time" lessons and the action list. The record stays under 1,000 words (pdftotext). |
| Grader: biggest remaining lever is a human follow-up on 5.2/5.4 vs. "never fabricate team feedback". | Not written on the team's behalf; flagged to the user as an optional real follow-up. |
| Brief at the 2,000-word limit vs. adding the review result. | Word-neutral rewording; three phrases shortened; 1,995 words. |
