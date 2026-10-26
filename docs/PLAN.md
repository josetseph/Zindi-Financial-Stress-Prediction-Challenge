# Plan: stages & experiments

**Rule:** every experiment changes one thing against a named parent run, gets logged in `DECISIONS.md` and is judged on **OOF logloss first, AUC second**. Run a change on 3 seeds before accepting a gain below ~0.001 logloss as real. Only submit runs that improve CV, and use the LB to check that CV and LB agree, never to tune.

## Stage 0: Setup & baseline ✅
- [x] Repo skeleton, uv env, baseline LGBM (OOF ll 0.2474 / AUC 0.9086)
- [x] First LB submission of `baseline_lgb` → record the CV vs LB gap (CV score 0.7139, LB 0.7203)
- [ ] Teammates: clone, `uv sync`, put the data in `data/`, reproduce the baseline number exactly

## Stage 1: Validation & metric — owner: Alice ✅ (closed 2026-10-26, see ADR-0002)
Do this before anyone tunes anything. The rest of the team relies on its CV scheme and score function. Full brief: [`docs/tasks/stage1_alice.md`](tasks/stage1_alice.md).
- [x] 1.1 Reproduce the baseline (OOF ll 0.24738 / AUC 0.90863). Alice: 0.24743 / 0.90861, see ADR-0001
- [x] 1.2 Metric probe: deduce the LB score formula → `score()` helper. `0.6 + 0.4·AUC − 1.0084·LogLoss`, higher is better, see ADR-0003
- [x] 1.3 Repeat-customer check: none found (exact + fuzzy). Stratified K-fold stays
- [x] 1.4 Adversarial validation: AUC 0.501, random split
- [x] 1.5 CV scheme: 5-fold seed 42. Gains > 0.001 score, confirm small ones on seeds 42/43/44
- [x] 1.6 First real LB submission (CV 0.714 vs LB 0.720). Tracking continues in DECISIONS.md

## Stage 2: EDA — owner: Joseph ✅ (`src/eda.py`, findings in ADR-0004)
- [x] Univariate AUC per raw column: max 0.573, so the signal is in combinations
- [x] Distributions: no negatives or NaNs, 2-decimal money. Counterparties > volume in 10–31% of rows (synthetic data, no signal)
- [x] Target vs balance trend, out/in ratio, inflow decline: strong (10%→25%, 24%→8.5%, 23%→9% across quintiles)
- [x] segment × earning_pattern: segment matters (0.13–0.19), earning_pattern doesn't
- [x] ID structure: none (AUC 0.508)

## Stage 3: Feature engineering — owner: Joseph ✅ v1 (ADR-0004)
- [x] Raw only vs engineered: 0.678 vs 0.714. Engineered features matter
- [x] **Recent (m1–3) vs older (m4–6) windows for every type × stat + balance + flows: +0.0155 → feat_v1**
- [x] Drop raw m-columns: same score, 167 instead of 341 features
- [x] Rejected (noise): month-over-month ratios, ticket size/lumpiness, activity/recency, composition, other window splits, ARPU/segment-relative
- [ ] Feature selection on feat_v1 (null importance / permutation): maybe later, low expected gain
- [ ] Retry rejected groups for linear/NN models (with Liza)

## Stage 4: Models (each one on the best feature set) — owner: Liza
- [ ] LightGBM tuning (Optuna is allowed; it's hyperparameter search, not AutoML): leaves, min_child, lr, regularisation, colsample
- [ ] XGBoost
- [ ] CatBoost (native categoricals, often better calibrated)
- [ ] Logistic regression on log/standardised features (a calibrated, diverse model)
- [ ] MLP / TabM-style NN on quantile-transformed features
- [ ] Objective variants: binary vs focal (focal likely hurts logloss; test it anyway)
- [ ] Seed averaging (5 seeds) for each final model

## Stage 5: Calibration (60% of the score is logloss) — owner: Liza
- [ ] Check the reliability curve on OOF
- [ ] Platt / temperature scaling / isotonic fitted on OOF, then compare OOF logloss (nested CV to avoid optimism)
- [ ] Clip the extremes to [1e-4, 1−1e-4] for safety only, without rounding

## Stage 6: Ensembling — owner: Germain
- [ ] Simple average vs rank-average (rank averaging breaks calibration, so recalibrate afterwards)
- [ ] Weighted blend fitted on OOF (scipy minimise logloss)
- [ ] Stacking: LR meta-model on OOF predictions
- [ ] Check the correlation between OOF predictions (only diverse models help)

## Stage 7: Final selection & code review prep — owner: Germain
- [ ] Pick 2 finals: (a) best CV, (b) a robust/diverse blend. Don't just take the best public LB
- [ ] Clean repro script: one command from raw data to submission, fixed seeds, pinned `uv.lock`
- [ ] README write-up for Zindi code review

## Team & ownership
Joseph reviews every stage before it merges. Rule: nothing merges into `main` without a row in the DECISIONS.md experiment table that he can rerun.

| Person | Owns | Brief |
|---|---|---|
| Joseph | Stages 2–3: EDA & features (+ reviews every stage) | – |
| Alice | Stage 1 ✅ (done) | [stage1](tasks/stage1_alice.md) |
| Liza | Stages 4–5: models & calibration | [stage4_5](tasks/stage4_5_liza.md) |
| Germain | Stages 6–7: ensembling, final selection, reproducible pipeline | – |
