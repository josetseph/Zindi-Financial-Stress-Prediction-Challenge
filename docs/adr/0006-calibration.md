# ADR-0006: Calibration (Stage 5)

- **Status:** Accepted
- **Date:** 2026-11-03
- **Author:** josetseph

## Context
Logloss is 60% of the score, so miscalibrated probabilities would cost points. `src/calibrate.py <run>` prints a decile reliability table and the **nested** score of each calibrator (the calibrator is cross-fitted on the OOF with 5 folds, seed 0, so the score isn't optimistic).

## Results (nested OOF score)
| Run | none | temperature | Platt | beta | isotonic |
|---|---|---|---|---|---|
| feat_v1 (LGBM) | **0.72995** | 0.72989 | 0.72994 | 0.72993 | 0.72949 |
| m42_cat | 0.73288 | 0.73288 | 0.73294 | **0.73298** | 0.73202 |
| m41_xgb | **0.72913** | 0.72909 | 0.72913 | 0.72913 | 0.72843 |
| m44_mlp | 0.68781 | 0.68805 | 0.68803 | **0.68810** | 0.68665 |

Reliability: for every GBM, the predicted and actual rates match within ~0.01–0.02 in each decile, e.g. top decile CatBoost 0.772 vs 0.772. Low deciles are slightly over-predicted (0.005 vs 0.002), which costs very little logloss.

## Decision
- **No calibration for the GBM finals.** They're already calibrated (binary logloss objective, no class weights). The best gain is +0.0001, which is noise, and isotonic regression **hurts** (−0.0005 to −0.0009).
- If a blend is built (Stage 6), fit it as a **logistic regression on logits** (Platt-style stacking), which calibrates the blend in the same step (5.5).
- `src/calibrate.py <run> --method beta` is available if a future model is miscalibrated. It writes `<run>_cal.csv` + `_cal_oof.npy` (nested OOF).

## Consequences
- The remaining logloss gains have to come from better ranking or features, not post-processing.
- Rule kept: never round or threshold. The only clipping is to [1e-6, 1−1e-6] inside `calibrate.py`.
