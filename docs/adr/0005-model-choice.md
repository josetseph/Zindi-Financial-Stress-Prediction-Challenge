# ADR-0005: Model choice (Stage 4)

- **Status:** Accepted
- **Date:** 2026-11-03
- **Author:** josetseph (Stages 4–5 taken over from Liza)

## Context
Parent run: `feat_v1` (LightGBM, 167 features). Seed 42 score 0.72995, 3-seed mean 0.73017, LB 0.73543. All runs use 5-fold seed 42 via `src/cv.py` unless noted. Score = LB formula.

## Experiments
| # | Run | Model | Score (seed 42) | Notes |
|---|---|---|---|---|
| 4.1 | m41_xgb | XGBoost hist, lr 0.02, depth 6 | 0.72913 | −0.0008 vs LGBM |
| 4.2 | m42_cat | CatBoost, depth 6, native cats | **0.73288** | +0.0029, best untuned family |
| 4.3 | m43_lr | Logistic regression, quantile-normal features | 0.66180 | weak |
| 4.4 | m44_mlp | MLP 128-64, 3 seeds averaged | 0.68781 | weak |
| 4.5 | tune lgb | Optuna, 50 trials, lr 0.05 | 0.73178 (search) | best num_leaves = 7, the lower bound |
| 4.5 | m45_lgb_nl7/5/4 | tuned, lr 0.02, num_leaves 7/5/4 | 0.73188 / **0.73208** / 0.73159 | shallow trees win |
| 4.5 | m45_lgb_s42/43/44 | tuned LGBM (num_leaves 5) in `train.py` | 0.73218 / 0.73145 / 0.73158 | **mean 0.73174 (+0.0016)** |
| 4.6 | tune cat | Optuna, 50 trials, lr 0.08 | 0.73294 (search) | best depth 4; top 8 trials all depth 3–5 |
| 4.6 | m46_cat_s42/43/44 | tuned CatBoost, lr 0.03 | 0.73299 / 0.73287 / 0.73321 | **mean 0.73302**. Tuning ≈ +0.0001 over defaults, but faster |
| 4.7 | – | objective variants | not run | `xentropy` is identical to `binary` for 0/1 labels. Focal loss trades calibration for ranking, and logloss is 60% of the score |
| 4.8 | m48_lgb_bag5 | tuned LGBM, 5 seeds per fold | 0.73222 | +0.00004, no gain |
| 4.8 | m48_cat_bag5 | tuned CatBoost, 5 seeds per fold | **0.73348** | +0.0005. **Best single run** |
| 4.9 | m49_cat_lr01 | tuned CatBoost, lr 0.01 | 0.73314 | +0.00015 vs lr 0.03 (noise), 3× slower, so lr 0.03 stays |

**OOF correlation (logits):** CatBoost / LGBM / XGB 0.989–0.994. MLP 0.89, LR 0.85.
**Nested logistic stack** (cross-fitted on OOF): cat 0.73362, cat+lgb 0.73368, cat+lgb+xgb 0.73369, all five 0.73368. **Blending adds ≤ 0.0001.**

## Decision
- **Primary model: CatBoost** (`src/train_cat.py`, tuned, depth 4), with **5-seed bagging** for finals: `uv run python src/train_cat.py <run> --bag 5`.
- **Secondary: tuned LightGBM** (`src/train.py`, num_leaves 5), as a backup final and a blend partner.
- XGBoost, logistic regression and MLP are kept as scripts, but they don't improve anything on their own or in a blend.
- Shallow trees (LGBM 5 leaves, CatBoost depth 4) beat deep ones. The label looks like a function of a few interacting window quantities (see ADR-0004).

## Consequences
- **Stage 6 (Germain) has a small ceiling:** the GBMs are 0.99 correlated, and stacking gives at most +0.0001. More diversity would have to come from different *features* for the second model, e.g. the rejected groups `avg, share, act, win2` (ADR-0004), not different algorithms.
- `train.py` now holds the tuned params. **`feat_v1` was produced by the old params** (num_leaves 31). To reproduce it, check out commit `11ded81`.
- Expected LB for m48_cat_bag5 is about 0.7335 + 0.0055 (stable CV→LB gap) ≈ **0.739**.
