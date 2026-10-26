# Plan: stages & experiments

**Rule:** every experiment changes one thing against a named parent run, gets logged in `DECISIONS.md` and is judged on **OOF logloss first, AUC second**. Run a change on 3 seeds before accepting a gain below ~0.001 logloss as real. Only submit runs that improve CV, and use the LB to check that CV and LB agree, never to tune.

## Stage 0: Setup & baseline ✅
- [x] Repo skeleton, uv env, baseline LGBM (OOF ll 0.2474 / AUC 0.9086)
- [x] First LB submission of `baseline_lgb` → record the CV vs LB gap (CV score 0.7139, LB 0.7203)
- [ ] Teammates: clone, `uv sync`, put the data in `data/`, reproduce the baseline number exactly

## Stage 1: Validation & metric — owner: Alice
Do this before anyone tunes anything. The rest of the team relies on its CV scheme and score function. Full brief: [`docs/tasks/stage1_alice.md`](tasks/stage1_alice.md).
- [x] 1.1 Reproduce the baseline (OOF ll 0.24738 / AUC 0.90863). Alice: 0.24743 / 0.90861, see ADR-0001
- [x] 1.2 Metric probe: deduce the LB score formula → `score()` helper. `0.6 + 0.4·AUC − 1.0084·LogLoss`, higher is better, see ADR-0003
- [ ] 1.3 Repeat-customer check → GroupKFold if groups exist
- [ ] 1.4 Adversarial validation (train vs test)
- [ ] 1.5 CV scheme choice (5 vs 10 folds, repeated K-fold)
- [ ] 1.6 First real LB submission + CV↔LB tracking

## Stage 2: EDA (feeds the Stage 3 ideas)
- [ ] Univariate target rate and AUC per raw column. Find the strongest raw signals
- [ ] Distributions: zeros, heavy tails, odd constant values, rounding artefacts (synthetic-data clues)
- [ ] How the target relates to balance trend, withdraw/deposit ratio and activity decline
- [ ] Interactions with segment and earning_pattern (does stress mean something different for each?)
- [ ] Hidden structure in the IDs? (Check only. Don't exploit it if it's a leak; that breaks the rules.)

## Stage 3: Feature engineering (ablate one group at a time)
- [ ] Raw only vs raw + current features (is the engineered set actually helping?)
- [ ] Per type: mean/std/min/max, last-vs-history ratios, slope, months-since-last-active, number of active months
- [ ] Per-transaction averages: total_value / volume, highest / total (lumpiness)
- [ ] Flows: inflow−outflow, cumulative net flow, cash-out share (withdraw / inflow), P2P dependence (received / total inflow)
- [ ] Balance: min, drawdown (max→m1), volatility, balance / outflow coverage months, months with a balance drop
- [ ] Diversity: counterparties per volume, trend in counterparty count
- [ ] Normalising by arpu / segment (relative instead of absolute amounts)
- [ ] Group-relative features: value vs segment/region median
- [ ] Log transforms (for linear models and NNs)
- [ ] Feature selection: drop zero/negative-importance features, permutation importance, null-importance test

## Stage 4: Models (each one on the best feature set)
- [ ] LightGBM tuning (Optuna is allowed; it's hyperparameter search, not AutoML): leaves, min_child, lr, regularisation, colsample
- [ ] XGBoost
- [ ] CatBoost (native categoricals, often better calibrated)
- [ ] Logistic regression on log/standardised features (a calibrated, diverse model)
- [ ] MLP / TabM-style NN on quantile-transformed features
- [ ] Objective variants: binary vs focal (focal likely hurts logloss; test it anyway)
- [ ] Seed averaging (5 seeds) for each final model

## Stage 5: Calibration (60% of the score is logloss)
- [ ] Check the reliability curve on OOF
- [ ] Platt / temperature scaling / isotonic fitted on OOF, then compare OOF logloss (nested CV to avoid optimism)
- [ ] Clip the extremes to [1e-4, 1−1e-4] for safety only, without rounding

## Stage 6: Ensembling
- [ ] Simple average vs rank-average (rank averaging breaks calibration, so recalibrate afterwards)
- [ ] Weighted blend fitted on OOF (scipy minimise logloss)
- [ ] Stacking: LR meta-model on OOF predictions
- [ ] Check the correlation between OOF predictions (only diverse models help)

## Stage 7: Final selection & code review prep
- [ ] Pick 2 finals: (a) best CV, (b) a robust/diverse blend. Don't just take the best public LB
- [ ] Clean repro script: one command from raw data to submission, fixed seeds, pinned `uv.lock`
- [ ] README write-up for Zindi code review

## Suggested split (4 people)
| Person | Owns |
|---|---|
| Alice | Stage 1 (validation, metric probe, repeat customers) → then calibration/ensembling |
| Joseph | Stage 2–3 features: flows, balance |
| Germain | Stage 3 features: trends, ratios, selection |
| Liza | Stage 4 models: CatBoost/XGB/NN + tuning |
