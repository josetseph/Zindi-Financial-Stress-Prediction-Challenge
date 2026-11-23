# ADR-0002: Validation & modelling rules

- **Status:** Accepted (final, Stage 1 closed 2026-10-26)
- **Date:** 2026-10-20, finalised 2026-10-26
- **Authors:** josetseph, Alice

## Context
The positive rate is 15%. 60% of the score is logloss, which rewards honest (calibrated) probabilities. Stage 1 checked whether a plain stratified K-fold is honest for this data (`src/stage1_checks.py`):
- **Repeat customers: the original check was wrong (corrected 2026-11-10).** It looked for shifted months and found none, but the same customer profile does recur: 10,000 profiles appear 7 times each, 4 in train and 3 in test, matched exactly on `arpu age gender region smartphone segment earning_pattern x_90_d_activity_rate`. Monthly values within a profile do not line up over time, and labels are nearly independent across a profile's rows (sibling AUC 0.5085). One-row-per-customer folds scored 0.73414 against 0.73525 for random folds in a single-seed LightGBM check, so we kept random stratified folds. Customer linkage is not used in submissions.
- **Train/test split: random.** Adversarial validation AUC is 0.501, with no drifting features.
- **Seed noise** (baseline_lgb, 5-fold, seeds 42/43/44): score 0.71399 / 0.71500 / 0.71471. Mean 0.71457, std 0.0005, range 0.001.
- **10-fold** (seed 42): score 0.71645, +0.0025 over 5-fold, because each fold's model trains on more data. That reflects the scheme, not the model, so 5-fold and 10-fold numbers are **not comparable**.

## Decision
- **CV:** `StratifiedKFold(5, shuffle=True, random_state=42)` via `src/cv.py` (`run_cv`). Every model script uses it, so all OOF files share the same folds and can be blended.
- **Compare on `score`** (the LB formula), with logloss and AUC as supporting numbers.
- **Acceptance rule:** a change is a candidate if it beats its parent by **> 0.001 score on seed 42**. For gains under 0.003, confirm on the **mean of seeds 42/43/44** (`--seed`) before merging.
- **Final models** may be retrained with 10 folds or on full data. Compare them only against other 10-fold runs.
- **No class weighting or resampling:** use raw probabilities and calibrate afterwards (Stage 5).

## Consequences
- Screening costs one ~1–2 min run per idea. Only promising ideas pay for 3 seeds.
- CV↔LB: the baseline is 0.714 on CV and 0.720 on the LB. Keep logging both, and re-check agreement after every ~5 submissions.
