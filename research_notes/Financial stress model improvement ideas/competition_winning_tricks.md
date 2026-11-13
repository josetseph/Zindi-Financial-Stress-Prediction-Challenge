# Competition-winning tricks for tabular binary classification (LogLoss/AUC), 2019-2026

Scope note: Kaggle discussion pages (kaggle.com/competitions/.../discussion/...) did not render through the fetch tool, so the primary 1st-place write-ups for AMEX (#348111), Home Credit (#64821) and IEEE could not be read directly. Findings below come from NVIDIA blog posts (written by or about the winners) and secondary summaries that quote the write-ups. Items recalled from memory without a fetched source are kept under Inferences or Gaps and marked "unverified".

## 1. Feature tricks on monthly-aggregate / transaction data (AMEX, Home Credit, IEEE, Zindi)

### Takeaway
On statement- or month-level data, the standard winning set is per-customer aggregates (mean/std/min/max/last), last-vs-first diff and ratio features, and count/frequency encodings. Two bigger levers are reported with numbers: entity-level aggregation keys (IEEE "UID", +0.011 AUC) and nested per-source models whose OOF scores become features (Home Credit 5th place). A team that already has many window features is most likely missing the second kind: features that are model outputs.

### Cited Findings
- AMEX Default Prediction (2022), general practice among top solutions: per-customer mean, std, min, max and last-statement value for continuous columns, plus last-minus-first differences and ratios. For categoricals: occurrence counts, last value and frequency encoding — [BulletTech AMEX summary](https://bullettech.github.io/BulletTech/Main_Course/Machine_Learning/2022-08-30-AMEX-Kaggle-Summary)
- AMEX 2nd place (JuneHomes): statistical aggregates (mean, std, min, max, latest bill). Hand-made features after noise removal "gave limited results". They selected features with LightGBM importance and then iterative permutation importance, validated by CV AUC, and trained separate models for customers with fewer bills. Stacking had minimal impact, and seeds had little effect — [AMEX summary (realvincentyuan)](https://realvincentyuan.github.io/Spacecraft/amex-default-prediction-kaggle-competition-summary/index.html), which cites [Kaggle discussion 347637](https://www.kaggle.com/competitions/amex-default-prediction/discussion/347637)
- AMEX 1st place write-up ([discussion 348111](https://www.kaggle.com/competitions/amex-default-prediction/discussion/348111)) is described as "highly complex" but vague, with no detail on techniques — [BulletTech](https://bullettech.github.io/BulletTech/Main_Course/Machine_Learning/2022-08-30-AMEX-Kaggle-Summary); [realvincentyuan](https://realvincentyuan.github.io/Spacecraft/amex-default-prediction-kaggle-competition-summary/index.html)
- AMEX 11th place: "LightGBM with meta features" ([discussion 347786](https://www.kaggle.com/competitions/amex-default-prediction/discussion/347786)), with no further detail in the summary — [BulletTech](https://bullettech.github.io/BulletTech/Main_Course/Machine_Learning/2022-08-30-AMEX-Kaggle-Summary)
- AMEX, NVIDIA top-10 team: an autoregressive RNN generated synthetic profiles for the missing future months, which were joined to the last observed profile. XGBoost AMEX metric went from 0.7797 to 0.7830 (+0.003), which the authors say "could move a solution hundreds of places" — [NVIDIA blog](https://developer.nvidia.com/blog/predicting-credit-defaults-using-time-series-models-with-recursive-neural-networks-and-xgboost/)
- IEEE-CIS Fraud (2019) 1st place: built a client UID from card1 + addr1 + D1 (D1 normalised by transaction day). They did not train on the raw UID; they used aggregates over it (mean/std of TransactionAmt, D9 per card1, card1_addr1, UID) plus frequency encodings. Adding the UID aggregates raised local validation AUC from 0.9363 to 0.9472 (+0.011). Feature selection used single-feature models and dropped 19 of 242 features that scored no better than AUC 0.5 — [NVIDIA blog (Deotte)](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution)
- IEEE 1st place: the UID script was used for EDA, validation and post-processing, not as a direct model input, because 68.2% of users did not appear in the private set — [Korean summary of the 1st place post (secondary)](https://eda-ai-lab.tistory.com/448)
- Home Credit Default Risk (2018) 5th place (deepsense.ai, 1st on public LB, about 0.001 AUC behind the winner on private): generated more than 10,000 candidate features and kept the 2,000 best by importance. Dropping about 8,000 features improved CV. Their "nested models" were weak models trained on each single source table (AUCs 0.54-0.63), turned into per-customer features such as "max default score on a single behaviour" and "count of behaviours with score > 0.2". The final model used about 40-50 such features plus one feature from a Conv1D+BiLSTM over a monthly "user image" (up to 96 months). Each was described as a "significant improvement", with no separate number given — [deepsense.ai](https://deepsense.ai/wait-so-loans-need-to-be-repaid-the-home-credit-risk-prediction-competition-on-kaggle/)
- Home Credit 2nd place (ikiri_DS): NN hidden layers used as features, fed into an MLP — [search snippet of speakerdeck slides](https://speakerdeck.com/hoxomaxwell/home-credit-default-risk-2nd-place-solutions) (slides not fetched)
- NVIDIA Grandmasters playbook: generate hundreds to thousands of features, e.g. all pairwise combinations of categorical columns (8 columns -> 28 new categoricals), with groupby/aggregation/encoding. Credited for 1st places in the Kaggle Backpack and Insurance playground competitions, with no gain number — [NVIDIA playbook](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data)

### Inferences
- **Nested per-transaction-type models** fit this data well. For each of the 7 mobile-money transaction types, train a small GBDT on only that type's 6 monthly columns (out-of-fold), then feed the 7 OOF scores, plus max, min and count above a threshold, into the main models. This is the Home Credit "max default score on a single behaviour" trick. It is cheap to test and differs from adding more window features.
- **Entity/group aggregation (UID-style):** if the profile fields define natural groups (region x occupation x age band, etc.), group-mean and group-deviation features of the transaction aggregates ("this user's amount minus the mean of their peer group") are the analogue of IEEE's UID aggregates. Compute them on train+test combined (unsupervised, no target, so no leak).
- **Sequence-model OOF as a feature** (deepsense's BiLSTM, AMEX GRU/Transformer): a small GRU/1D-CNN over the 6x7 monthly matrix, used as an OOF feature or blend member, adds a different inductive bias from the GBDTs. With only 6 timesteps the gain is likely small.
- **Separate models for sparse/short-history users** (AMEX 2nd): if many users have mostly-zero months, a segment-specific model or a segment indicator may help. The team's "zero-aware features" may already cover this.

### Gaps
- The AMEX 1st place feature list could not be retrieved (Kaggle page not renderable; secondary sources say it was vague).
- Unverified (from memory): AMEX top solutions used "last minus mean", "last minus lag-1" diffs and per-feature rank-within-statement-date features. Not confirmed by any fetched source.
- No winning Zindi credit/loan-default solution with documented techniques was found. The search returned competition pages (Xente, Loan Default Prediction, African Credit Scoring, DSN) and a 2nd-place DSN repo ([github.com/Iambusayor/DSN-Kowope](https://github.com/Iambusayor/DSN-Kowope)), whose contents were not read.
- Home Credit 1st place write-up ([discussion 64821](https://www.kaggle.com/competitions/home-credit-default-risk/discussion/64821)) and the Home Credit Credit Risk Model Stability (2024) 1st place could not be retrieved.

## 2. Training tricks (DART, distillation, focal/label smoothing, monotone constraints, weighting, low LR)

### Takeaway
The only training tricks with documented use at the top in these sources are (a) GBDT-to-NN knowledge distillation on OOF soft labels (AMEX 15th) and (b) multi-seed averaging (+0.003 MAP@3 in a playground competition). The team already does both. DART appears in AMEX public notebooks (CV 0.7977), but no fetched source quantifies its gain over gbdt.

### Cited Findings
- AMEX 15th place (Chris Deotte): Transformer trained with LightGBM knowledge distillation using LightGBM OOF predictions as soft targets, test pseudo-labels, nested CV, seed blending, then a 50/50 blend of LightGBM and Transformer. No gain numbers stated — [realvincentyuan](https://realvincentyuan.github.io/Spacecraft/amex-default-prediction-kaggle-competition-summary/index.html); [discussion 347641](https://www.kaggle.com/competitions/amex-default-prediction/discussion/347641)
- AMEX public "LightGBM DART" notebook reported CV 0.7977, against about 0.793 for the XGBoost starter. These are different feature sets, so this is not a controlled DART comparison — [realvincentyuan](https://realvincentyuan.github.io/Spacecraft/amex-default-prediction-kaggle-competition-summary/index.html)
- Home Credit 5th: LightGBM won after heavy tuning. Feature fraction and L2 regularisation were the most important parameters, with 5-fold bagging — [deepsense.ai](https://deepsense.ai/wait-so-loans-need-to-be-repaid-the-home-credit-risk-prediction-competition-on-kaggle/)
- Seed averaging: a 100-seed XGBoost ensemble scored about 0.379 MAP@3 against about 0.376 for an average single seed (Predicting Optimal Fertilizers). Full-data refit gave an additional, unquantified LB bump — [NVIDIA playbook](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data)
- Pseudo-labels: use soft labels, and with k-fold compute k sets so validation rows never see labels from models trained on them — [NVIDIA playbook](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data)

### Inferences
- **Focal loss and label smoothing** move predictions away from calibrated probabilities. With a LogLoss term weighted about 2.5x the AUC term (1.0084 vs 0.4), they are unlikely to help unless a calibration layer follows, and the team says it is already well calibrated. Low priority.
- **DART for LightGBM** is the most-cited training-mode change in AMEX public kernels. It is a cheap single test: LightGBM `boosting='dart'`, drop_rate around 0.1, fixed iteration count (no early stopping with DART). Try it as an additional blend member rather than a replacement.
- **Monotone constraints** on obviously directional features (e.g. a balance-drop indicator) mainly reduce variance on small data. At 40k rows that could give a small gain in the 1e-4 to 1e-3 range. No fetched competition source reports a number.
- **Feature-fraction / L2 as the main levers** (Home Credit 5th) suggests checking that `colsample_bytree` is low enough (0.1-0.3) on wide engineered sets. Wide feature sets with low colsample are a typical source of diversity between seeds.

### Gaps
- No fetched source reports measured effects of focal loss, label smoothing, adversarial reweighting or rank-transformed targets in a top credit-risk solution.
- No controlled DART vs gbdt comparison found.

## 3. Post-processing for a LogLoss + AUC combined metric

### Takeaway
No fetched winner write-up reports a calibration or post-processing gain for a LogLoss+AUC metric. The only documented post-processing win is IEEE's "average predictions over the same entity", which applies only when duplicate or linked entities exist across rows.

### Cited Findings
- IEEE-CIS 1st place: each transaction's prediction was replaced with the mean prediction over its UID (same client). The final result was 0.9459 private LB (1st), with no isolated gain given — [NVIDIA blog](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution)

### Inferences
- **Metric arithmetic:** in 0.6 + 0.4*AUC - 1.0084*LogLoss, 0.001 of LogLoss is worth about 0.0025 of AUC. Any monotone transform (temperature, Platt, power, isotonic) leaves AUC unchanged and can only improve LogLoss, so the free lever is a monotone calibration layer fitted on OOF predictions. Since the team blends in logit space with an intercept, they already have global Platt scaling. What remains:
  - **Segment-wise temperature**, e.g. separate logit slope/intercept for users with zero activity vs active users, or per profile-category bucket. Fit on OOF with nested CV so the gain is honest.
  - **Spline or isotonic on the blended logit** as a check. If the OOF LogLoss gain is under 1e-4, the blend is already calibrated.
- **Rank blending** helps AUC but destroys probability scale. Here it would only work as a two-stage approach (rank-average for ordering, then isotonic map back to probabilities), and the LogLoss weight makes this a likely net loss. Not recommended.
- **Clipping** to [1e-4, 1-1e-4] guards against catastrophic single-row LogLoss. Cheap insurance if not already done.
- **Entity averaging (IEEE):** if the test set has duplicate or linked users (same phone or profile fingerprint), averaging their predictions is the documented trick. Probably not applicable to one-row-per-user data.

### Gaps
- No primary source found with measured gains for per-segment temperature scaling, or for logit vs probability averaging, in a top LogLoss solution.

## 4. Denoising of amounts (AMEX noise/rounding)

### Takeaway
AMEX features are widely reported to have had small uniform noise added, which the community removed by recovering integer-like values (Raddar's "integer dtypes" dataset). The AMEX 2nd place team said hand-made features built after noise removal gave "limited results", and none of the fetched sources quantifies a gain. Treat denoising as a diagnostic to run on this data, not a proven win.

### Cited Findings
- AMEX features were stored at reduced precision ("from 64 bit to 16 bit", most as float16) — [AMEX EDA notebook (unofficial)](https://idsts2670.github.io/assets/jupyter/amex-eda.ipynb.html)
- AMEX 2nd place: "manual features after noise removal" gave limited results — [realvincentyuan](https://realvincentyuan.github.io/Spacecraft/amex-default-prediction-kaggle-competition-summary/index.html)
- Many AMEX competitors converted floats to integers (also for memory) and used parquet/feather — [BulletTech](https://bullettech.github.io/BulletTech/Main_Course/Machine_Learning/2022-08-30-AMEX-Kaggle-Summary)

### Inferences
- A 20-minute check for this dataset: for each amount column, look at the histogram of `x mod 1`, `x mod 10`, `x mod 100` and of the fractional part. Check the share of exact round numbers (multiples of 5/10/50/100 in local currency) by target. Round-number transactions (e.g. airtime top-ups in fixed denominations) can carry behaviour signal, so `is_round_100`, `frac_part` and "count of months with round amounts" are cheap features. If amounts look jittered (smooth fractional-part distribution where integers are expected), round them before computing ratios and diffs. Noise inflates ratio features near zero.
- Monthly aggregates are sums of many transactions, so added noise (if any) is less likely to be recoverable than in AMEX's per-statement fields.

### Gaps
- Unverified (from memory): AMEX noise was uniform on [0, 0.01], and Raddar's dataset recovered integers by `floor(x*100)` per column. No fetched source confirms the exact noise distribution, and no source quantifies the LB gain from denoising.

## 5. Ensemble selection: hill-climbing, stacking, CV-split diversity

### Takeaway
Grandmaster practice from 2024-2025 is greedy hill-climbing on OOF (start from the best model, add with weights, keep only improvements) and multi-level stacking where level 2 sees OOF predictions plus their mean and std. Feature-diverse and target-formulation-diverse level-1 models matter more than the blending method. In credit risk (AMEX 2nd), stacking was reported to add little.

### Cited Findings
- Hill climbing: start with the strongest model and greedily add others with weights, keeping only blends that improve validation. Won Predict Calorie Expenditure with XGB + CatBoost + NN + linear models. No gain number — [NVIDIA playbook](https://developer.nvidia.com/blog/the-kaggle-grandmasters-playbook-7-battle-tested-modeling-techniques-for-tabular-data)
- Stacking (Deotte, April 2025 Playground, 1st): 75 level-1 models chosen from about 500 experiments by forward selection. Diversity came from different algorithms (GBDT, NN, SVR, KNN) and different target formulations (raw target, ratio, residual from linear regression, predicting a missing feature). Level-2 inputs were OOF predictions, optionally the original features, plus engineered OOF stats: std across models ("confidence") and mean ("consensus"). The level-2 GBDT/NN outputs were averaged. CV RMSE 11.54, private 11.44. No comparison to a simple blend given — [NVIDIA stacking post](https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-a-kaggle-competition-with-stacking-using-cuml/)
- A first-place LLM-agent solution used a four-level stack of 150 models selected from 850 — [NVIDIA search snippet](https://developer.nvidia.com/blog/winning-a-kaggle-competition-with-generative-ai-assisted-coding/) (not fetched in full)
- AMEX 2nd place: stacking had minimal impact — [realvincentyuan](https://realvincentyuan.github.io/Spacecraft/amex-default-prediction-kaggle-competition-summary/index.html)
- Home Credit 5th: model outputs (nested models, NN) were fed as features into the final LightGBM rather than blended — [deepsense.ai](https://deepsense.ai/wait-so-loans-need-to-be-repaid-the-home-credit-risk-prediction-competition-on-kaggle/)
- Bo Dong (Kaggle GM, via NVIDIA): using hill climbing and stacking together is fine but needs great care to avoid overfitting — [NVIDIA search snippet](https://developer.nvidia.com/blog/?p=100614) (not fetched)

### Inferences
- The team's nonnegative logit blend with intercept is essentially a constrained linear stacker. The untried pieces from these sources are:
  1. **Level-2 extra inputs:** cross-model std of logits ("disagreement") and a few top raw features, fed to a shallow, heavily regularised GBDT or logistic-with-interactions stacker trained with nested CV. Disagreement-aware stacking is the specific novelty in the Deotte 2025 recipe.
  2. **Target-formulation diversity:** level-1 models trained on alternative targets, e.g. a regressor on a related continuous quantity, or a model that predicts a missing-heavy feature (Deotte predicted the missing `Episode_Length`). These give decorrelated errors more cheaply than more seeds.
  3. **Different CV splits per model family:** the team saw no gain from 10-fold, which suggests the remaining variance is model-level rather than split-level.
- At 40k rows a level-2 GBDT overfits easily. Use 5x repeated nested CV and accept only if the gain exceeds about 2x the seed-to-seed SD of the metric.

### Gaps
- No fetched source quantifies stacking vs weighted average for a LogLoss metric on credit data.
- Caruana-style selection with replacement (vs greedy weight hill-climbing) was not compared in any fetched source.
