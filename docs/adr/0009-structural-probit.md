# ADR-0009: Structural 7-factor probit (Stage 10)

- **Status:** Accepted. Public LB 0.744345575 (LL 0.22386, AUC 0.92522), #3 on 2026-11-13; finals m66 + m65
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
