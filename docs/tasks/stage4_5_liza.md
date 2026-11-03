# Stages 4–5 brief: Models & calibration (owner: Liza)

> **Completed 2026-11-03 by Joseph** (Liza unavailable). Results: [ADR-0005](../adr/0005-model-choice.md) and [ADR-0006](../adr/0006-calibration.md).

**Goal:** find the model(s) and probability calibration that maximise our `score`, and leave behind OOF files that Germain can blend in Stage 6.
**Branch:** one per experiment, e.g. `liza/catboost`, `liza/calibration`. Open a PR to `main`; Joseph reviews before merge.
**Score:** `score = 0.6 + 0.4·AUC − 1.0084·LogLoss`, where higher is better. Logloss counts ~2.5× more than AUC per unit, so **well-calibrated probabilities matter most**.

## 0. Setup (≈15 min)
1. Accept the GitHub invite, then download the data from Zindi into `data/` (see README → "Getting the data").
2. Set up the environment and run the baseline:
   ```bash
   git clone https://github.com/josetseph/Zindi-Financial-Stress-Prediction-Challenge.git
   cd Zindi-Financial-Stress-Prediction-Challenge
   uv sync                                   # Python 3.12 + lightgbm, xgboost, catboost, optuna, sklearn
   uv run python src/train.py feat_v1        # expect: logloss≈0.2351 auc≈0.9175 score≈0.72995
   ```
3. Your machine may differ from Joseph's 0.72995 in the 5th decimal (ADR-0001). **Compare against your own `feat_v1` number.** Features are now v1 ([ADR-0004](../adr/0004-feature-set-v1.md)), and `feat_v1` (LightGBM) is your parent run.
4. Read first:
   - [ADR-0002](../adr/0002-validation-and-modelling-rules.md): CV and acceptance rules
   - [ADR-0003](../adr/0003-metric-probe-constant-submissions.md): the metric
   - `docs/KNOWLEDGE.md`

## Rules (from Stage 1, ADR-0002)
- **Always use `run_cv` from `src/cv.py`.** It fixes the folds (5-fold stratified, seed 42), prints logloss/AUC/score and writes `submissions/<run>.csv` and `submissions/<run>_oof.npy`. Same folds for every model is what makes Stage 6 blending possible.
- **Noise floor:** seed-to-seed std ≈ 0.0005. A change counts only if it beats its parent by **> 0.001 score** on seed 42. For gains < 0.003, confirm on the **mean of `--seed 42/43/44`**.
- **No class weights, `scale_pos_weight`, SMOTE or other resampling.** They distort probabilities and wreck logloss.
- **No AutoML** (competition rule). Optuna for hyperparameter search is fine.
- **Set every seed.** Results must be exactly reproducible for Zindi's code review.
- **Log every run** in the `docs/DECISIONS.md` experiment table, failures included, with the git commit. Features will keep changing (Joseph, Stage 3), so a model comparison only holds on the same feature commit.
- **Submissions:** the team shares 10/day. Use at most **3/day**, only for runs that improve CV, and log the public LB in the table.

## How to add a model
Copy `src/train.py` to `src/train_<model>.py` and replace only `fit_predict`:
```python
def fit_predict(Xa, ya, Xb, yb, Xt, seed):
    m = ...fit on (Xa, ya), early-stop on (Xb, yb) if supported...
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]
```
`X` from `load()` is a pandas frame: 162 numeric columns plus 5 `category` columns (`gender, region, smartphone, segment, earning_pattern`). Per library:
- **XGBoost:** `XGBClassifier(tree_method="hist", enable_categorical=True, early_stopping_rounds=200, eval_metric="logloss", random_state=seed)`
- **CatBoost:** `cat_features=[the 5 names]`. Convert those columns with `.astype(str)` first. Use `eval_set=(Xb, yb)`, `early_stopping_rounds=200`, `random_seed=seed`, `verbose=0`.
- **Linear / NN:** one-hot the 5 categoricals, `np.log1p` the raw money/volume columns (≥ 0). The engineered `*_slope` and `*_net_flow` columns can be negative, so use a signed log `sign(x)·log1p(|x|)` or `QuantileTransformer` on everything, then `StandardScaler`. Fit transforms on `Xa` only.

## Stage 4: Models
| # | Experiment | Parent | Notes |
|---|---|---|---|
| 4.1 | XGBoost, sensible defaults | feat_v1 | lr 0.02, depth 6, subsample 0.8, colsample 0.5 |
| 4.2 | CatBoost, defaults + native categoricals | feat_v1 | Often the best-calibrated GBM out of the box |
| 4.3 | Logistic regression on log/standardised features | – | Weak alone but diverse, and good for blending |
| 4.4 | MLP (sklearn `MLPClassifier`, or a small PyTorch MLP) on quantile-transformed features | – | Diversity for Stage 6. Seed-average it, since NNs are noisy |
| 4.5 | LightGBM tuning with Optuna | feat_v1 | Tune `num_leaves, min_child_samples, learning_rate, colsample_bytree, subsample, reg_alpha, reg_lambda, min_split_gain`. Objective = `run_cv` score. ~50–100 trials |
| 4.6 | Tuning the best of XGB/CatBoost the same way | 4.1/4.2 | |
| 4.7 | Objective variants: plain binary vs `focal` / `cross_entropy` (LGBM `xentropy`) | best GBM | Expect focal to hurt logloss. Test once and log it |
| 4.8 | Seed averaging: 5 model seeds inside each fold | best of each family | Usually a small, reliable logloss gain |
| 4.9 | Learning rate 0.01 + more trees for the final versions | tuned models | Slow, so only for finalists |

Tuning warnings:
- Optuna tuned on seed-42 folds overfits those folds. **Re-score the best params on seeds 43/44.** If the gain shrinks below 0.001, it was noise.
- Keep early stopping inside `fit_predict`, on the validation fold. Never touch the test set.

**Deliverable:** one `src/train_<model>.py` per family. Tuned params go in the script, not a separate config. Each run gets a row in the experiment table. One ADR, "Model choice", says which families go to Stage 6 and why.

## Stage 5: Calibration (start once 4.1–4.3 exist)
Logloss is 60% of the score, so a good ranker with miscalibrated probabilities leaves points on the table.
| # | Experiment | Notes |
|---|---|---|
| 5.1 | Reliability check | Bin the OOF predictions into ~20 quantiles. Plot mean predicted vs actual rate per model and note over/under-confidence |
| 5.2 | Platt scaling (logistic on logit(p)) | Fit on OOF, applied to the test predictions |
| 5.3 | Temperature / beta calibration (logistic on `logit(p)` with or without an intercept, or on `log p, log(1−p)`) | 1–3 parameters, hard to overfit |
| 5.4 | Isotonic regression | Flexible but can overfit. Compare honestly (below) |
| 5.5 | Calibrate per model **before** blending vs once **after** blending | Coordinate with Germain |

**Evaluate calibration honestly:** fitting a calibrator on the full OOF and scoring that same OOF is optimistic. Use `cross_val_predict(calibrator, oof_logit, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))` to get calibrated OOFs, score those, then fit on the full OOF and apply to the test predictions. Clip the final probabilities to `[1e-6, 1-1e-6]` for numerical safety only. **Never round or threshold** (competition rule).

**Deliverable:** `src/calibrate.py <run>`, which reads `submissions/<run>_oof.npy` and `<run>.csv` and writes `submissions/<run>_cal.csv` + `_cal_oof.npy`. Also an ADR, "Calibration method".

## Hand-off to Germain (Stage 6)
For every model you consider final:
- `submissions/<run>_oof.npy` and `submissions/<run>.csv` (raw, plus `_cal` versions if calibrated)
- An experiment-table row with run name, commit, seed(s) and score
- A short note in your Model choice ADR: which runs to blend, and how correlated their OOFs are (`np.corrcoef`)

## Done when
- [x] XGBoost, CatBoost, linear and NN results logged against feat_v1
- [x] Best GBM tuned and confirmed on 3 seeds
- [x] Calibration method chosen with an honest (nested) OOF score and an ADR
- [x] Hand-off files and notes ready for Germain
- [x] Every run logged in DECISIONS.md, every submission's LB recorded
