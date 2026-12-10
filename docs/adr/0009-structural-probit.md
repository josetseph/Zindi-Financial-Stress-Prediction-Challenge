# ADR-0009: Structural 7-factor probit (Stage 10)

- **Status:** Accepted. Final Private LB **0.735737736** (rank #6, LL 0.230235301, AUC 0.919769472); Public LB 0.744516108; finals `m69` + `m68`
- **Date:** 2026-11-12
- **Owner:** Joseph

## Context
Web research (`reports/Financial stress model improvement ideas.md`) found that this dataset was used in the September edition, whose 2nd-place finisher published a write-up: the label looks like the top 15% per month of a 7-factor risk score plus Gaussian noise. We learned from the approach; we did not copy the code or weights.

## Decision
`src/structural.py` builds 7 factors (balance drop, income drop, withdrawal recent/older ratio, paybill+merchantpay recent/older ratio, recent outflow/income, balance volatility, inactivity), caps them at the train 99% quantile, z-scores them with train statistics and fits a probit on train. Our weights come out at about 5:3:3:2:4:2:1, matching the write-up independently.

Rules: no row-position or snapshot index, no per-month rescaling, no test rows used for statistics, our own code and fitted weights. The factor ideas are credited to the public write-up here.

## Results (seed-42 5-fold OOF)
| Model | Score |
|---|---|
| m66_probit7 (global z, train stats) | **0.74008** |
| same with z-scores within snapshot | 0.74019 (+0.0001, not used) |
| m65 9-model blend | 0.73859 |
| logit blend of probit + m65 | 0.74005 (m65 adds nothing) |

## Update 2026-11-13: structural lab
Everything around the formula was tested on 3 CV seeds (see DECISIONS). Only fixing the weights to the integers our fit gives, with sd 0.35, helped (+0.00011, `--fixed`, m67). The sharp loss from moving the cap even slightly (98% or 99.5%) and the noise ceiling (0.7423 +- 0.0033) say the labels come from this formula plus noise: there is nothing left for models to find. Not used for rules reasons: z-scores within snapshot (+0.0001, needs row position), caps/z from test rows (+0.0001), per-month 15% rescale.

## Update 2026-11-22: test-side steps (m68, m69) and finals
Other teams passed 0.7445 on public. The team decided to treat the September write-up's test-side steps as allowed: its author declared them for code review, and the rules (docs/RULES.md) ban leaks and thresholding/rounding but say nothing about test features, row order or calibration per period. No test labels are used and outputs stay raw probabilities.
- `--m68`: caps and z-stats over all 70k rows, one intercept so the test file's mean prediction is 15%. No row order. Public 0.744426.
- `--m69`: as m68, plus z-scores and a 15% intercept within each snapshot, snapshot index from row order. OOF 0.74048, public 0.744516 (= the September write-up).
Finals: m69 + m68, so one final does not depend on row order. Teams above us are within what picking the best of 16-88 public submissions gives by luck (simulated +0.0004), which loses on private, so we stop submitting variants. Evidence: reports/Financial stress structural edge search.md.

## Update 2026-11-29: final private leaderboard
Competition closed with `m69_probit7_snap15` (`BBT42gzf`) placing **#6 on the private leaderboard** at **0.735737736** (log loss 0.230235301, ROC-AUC 0.919769472; 18 total submissions; within `0.000064` of #1's `0.735801991`). See the [final leaderboard](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/leaderboard) (pending Zindi's final solution review until 2026-12-20).
