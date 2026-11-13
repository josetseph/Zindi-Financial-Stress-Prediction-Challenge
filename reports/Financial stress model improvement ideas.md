# One rules question outweighs every modelling idea

The largest lever found online is not a new model. It is a public second-place solution from the September edition of this same challenge, and **it runs on byte-for-byte our data**. It is a fixed 7-factor latent score, z-scored within each monthly snapshot, passed through a probit link, with each month's intercept solved so the mean prediction is exactly 15%. With the published weights it scores **0.7405 on our train**, against our blend's out-of-fold 0.7386. In September it scored **0.744516 public** on its own, which is almost exactly the current leader's 0.74443 ([2nd-place repo](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place)). Our 0.0026 gap to first place is the right size to be explained by that recipe. Our own measurements put public-LB noise at sd 0.0005-0.0008, so places #3-#9 sit within noise of us and only #1 is clearly ahead. Using the recipe is a rules decision, not a modelling one: it reuses another competitor's published weights, it needs a snapshot index taken from row position (ADR-0008 already ruled customer and wave features a DQ risk), and it rescales each month to exactly 15%. **We recommend asking the Zindi organisers before using any part of it.** Without that route, the literature offers only small, cheap tests. Each is worth roughly 0 to +0.0005, none is likely to close 0.0026 alone, and most of the obvious ideas are already on our "tried and failed" list.

## The 7-factor probit almost certainly explains the leader's lead

The September write-up documents what looks like the label generator: "latent = S + N(0, 0.35^2), independently for every row; label = top 15% of the latent per month" ([final_model_mz.py](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/final_model_mz.py)). The seven factors are:

| Factor | Definition | Weight |
|---|---|---|
| F0 balance drop | max(1 − (mean bal recent + 1)/(mean bal older + 1), 0), on `daily_avg_bal` | 5 |
| F1 income drop | same formula on income (received + deposit + transfer_from_bank) | 3 |
| F2 withdrawal ratio | (mean withdraw recent + 1)/(mean withdraw older + 1) | 3 |
| F3 discretionary ratio | same formula on paybill + merchantpay | 2 |
| F4 outflow/income | (sum recent outflow + 1)/(sum recent income + 1) | 4 |
| F5 balance volatility | std of the six monthly balances | 2 |
| F6 inactivity | 1 − x_90_d_activity_rate | 1 |

Recent means months 1-3 and older means months 4-6. Each factor is capped at its 99% quantile over all 70k rows and then z-scored within its snapshot month. The score is S = Σw·z/20 and the prediction is P = Φ(c_month + S/0.35). The author reports that every perturbation he tried scored worse: other caps, other sigmas, logistic or t noise. He found "no curvature, no profile effect, no customer effect across months" ([DOCUMENTATION.md](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/docs/DOCUMENTATION.md)).

We checked this locally. Customers form contiguous blocks of 4 train rows and 3 test rows, and each train snapshot has exactly 1,500 positives. A re-implementation of the published formula reproduces the write-up's train score to seven digits (0.7404748, LL 0.226702, AUC 0.922704). Labels enter only through the metric, so this is effectively an out-of-sample number.

The factors are not new to us. Our ADR-0004 already found the signal in recent-versus-older balance, inflow, out/in ratio and withdrawals. What we lack is the **per-snapshot normalisation** and the **per-month 15% intercept**. Adding a small, heavily regularised LightGBM residual on top was worth only **+0.00009** in September (validation 0.7404748 → 0.7405629). So machine learning on top of the structure is close to the noise floor. One documented trap is worth acting on whatever we decide: the `m5_deposit_*` count columns looked strong in every train month but did not hold in the test months, and dropping them improved both public and private scores (0.744625 → 0.744678 public) ([DOCUMENTATION.md §10](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/docs/DOCUMENTATION.md)).

## The team must decide three rules questions before touching it

The recipe has three parts, and each carries its own risk.

**(a) Published weights and code.** The weights and code are another competitor's published work. The repo notes that "under Zindi's rules, copyright in prize-winning code is assigned to Zindi" ([repo README](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place)). Our own rules forbid sharing code outside the team, and we found no ruling either way on reusing prior-edition public solutions. Fitting our own probit weights on the seven factors, with our own code, is much safer than copying the published weights. Whether the idea itself counts as fair public knowledge is still Zindi's call.

**(b) Snapshot index from row position.** The per-month z-score needs to know which snapshot (0-6) each row belongs to. The only source for that is the row's position inside its customer block. ADR-0008 recorded "Customer and wave features: not used, DQ risk", and this is the same kind of information. It also relies on unlabelled test rows transductively. This is the part that matters most, because it is where most of the gain lives.

**(c) Rescaling each month to exactly 15%.** Re-solving each test month's intercept so its mean prediction is 0.15 is post-processing. Zindi has warned about post-processing "leaderboard hacking" before, in the African Credit Scoring Challenge ([discussion 24848](https://zindi.africa/competitions/african-credit-scoring-challenge/discussions/24848)). The strongest argument for allowing it: the September solution used both per-snapshot ranks and the 15% calibration, and it was accepted and placed. The argument against: that was a different edition, and a Beginner Track result may not have been reviewed closely.

**Recommendation.** Before any submission, send the organisers one specific question: *"May we (1) derive each row's observation-month index from its position within a customer's rows and normalise features within month, and (2) apply a published prior-edition solution's model form or weights?"* While we wait, one diagnostic is safe to run: score the structural model on train with **global** z-scores instead of per-snapshot z-scores. If most of the 0.7405 survives without the snapshot index, we can submit an own-fit global version (rank 1 below) with low rules risk. If the score collapses, the gain depends entirely on the questions above.

## Ten cheap tests rank by expected gain, none above +0.001

The tests below avoid the snapshot index. Expected gains are our judgement, not measured numbers. Our adoption bar is +0.001 confirmed across seeds, so most will fail it.

| # | Idea | Source | Expected gain | Cost | Rules risk |
|---|---|---|---|---|---|
| 1 | Own-fit structural score: the 7 factors, capped at the 99th percentile and z-scored **globally**, with probit weights fitted by us inside the folds. Used as a feature and as a blend member | [2nd-place doc](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/docs/DOCUMENTATION.md); latent-score generator framework ([Kennedy](https://cer.business-school.ed.ac.uk/wp-content/uploads/sites/55/2017/03/Kennedy-Paper-A-Framework-for-Generating-Data.pdf)) | 0 to +0.002; unknown until the global-vs-snapshot diagnostic | Hours, CPU | Low to medium: our code, but a published idea |
| 2 | Drop `m5_deposit_*` counts, and test dropping the m2/m3 merchant-pay columns. CV cannot show this (the pattern held in every train month), so it needs one LB submission | [DOCUMENTATION.md §10](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/docs/DOCUMENTATION.md) | ~+0.00005 public (September) | One retrain | None |
| 3 | Nested per-transaction-type models: a small out-of-fold GBDT on each type's 6 monthly columns, with scores, max and count above a threshold fed **into base models** (not boosted from the blend) | Home Credit 5th place ([deepsense.ai](https://deepsense.ai/wait-so-loans-need-to-be-repaid-the-home-credit-risk-prediction-competition-on-kaggle/)) | 0 to +0.0005 | Half a day, CPU | None |
| 4 | Winsorise ratio and contrast features at the 99% quantile computed on train+test, matching the generator | [final_model_mz.py](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/final_model_mz.py) | 0 to +0.0003 (`dgp` may already cover it) | 1 h | None |
| 5 | LightGBM DART as an extra blend member (fixed rounds, drop_rate ~0.1) | AMEX public kernels ([summary](https://realvincentyuan.github.io/Spacecraft/amex-default-prediction-kaggle-competition-summary/index.html)) | 0 to +0.0002 | Hours, CPU | None |
| 6 | Monotone constraints on balance drop, income drop and outflow/income in CatBoost/LightGBM | Our inference; no source quantifies it | 0 to +0.0002 | 1 h | None |
| 7 | Binned numerics as categoricals with out-of-fold target/count encoding; round-amount and digit features | Playground winners ([S6E2](https://www.kaggle.com/competitions/playground-series-s6e2/writeups/1st-place-solution-diversity-selection-and-t), [Deotte/NVIDIA](https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-kaggle-competition-with-feature-engineering-using-nvidia-cudf-pandas/)) | 0 to +0.0002; designed for CTGAN data, a poor match for a probit generator | Half a day | None |
| 8 | Level-2 stacker given cross-model logit std ("disagreement"), or a Caruana hill-climb with replacement, under nested CV | [NVIDIA stacking post](https://developer.nvidia.com/blog/grandmaster-pro-tip-winning-first-place-in-a-kaggle-competition-with-stacking-using-cuml/) | ≤ +0.0001; our logistic stack already gave ≤ +0.0001 | Hours | None |
| 9 | TabPFN-3.5 on all 40k rows and all features, as a blend member | [TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895) | ≤ +0.0002 | **Needs a cloud GPU** | **Medium: weights are non-commercial**; whether a prize submission counts as commercial is unresolved |
| 10 | Mitra-v2 fine-tune and bag (Apache-2.0; 256-feature budget, 16k class-balanced support rows) | [Mitra-v2 report](https://arxiv.org/pdf/2609.04540) | ≤ +0.0002 | **Needs a cloud GPU** | Low: open weights |

Foundation models rank low, and the recent-methods notes need correcting here. TabICLv2's 0.74407 was a seed-42 **fold-0** score. Fold 0 runs high, and our current recipe scores **0.74814 on that same fold**, so TabICL was weaker than our recipe. It is not evidence that foundation models suit this data. The TabPFN-3.5 report itself concedes that foundation models "fall behind tuned conventional models on grouped or temporal splits" and on many-feature tables ([TabPFN-3.5 report](https://arxiv.org/pdf/2609.17895)), and this data is both. Our hardware is an 8-core Apple Silicon Mac with no CUDA GPU, so items 9 and 10 need rented GPU time. ModernNCA ([arXiv 2407.03257](https://arxiv.org/html/2407.03257)) is retrieval-based like TabR, which already failed, so it is left off the table.

Some ideas do not fit this metric at all. In 0.6 + 0.4·AUC − 1.0084·LogLoss, the LogLoss term dominates: 0.001 of LogLoss is worth about 0.0025 of AUC. **Rank-averaging** throws away the probability scale. **Focal loss** and **label smoothing** distort calibration, which is the quantity the metric rewards most. Skip all three.

## Most of the obvious ideas are already tested and closed

These came up in the online research but our own experiments already settled them. They are listed so nobody re-runs them.

| Idea | Our result |
|---|---|
| Sibling-relative / profile-deviation features (row vs same-profile rows) | LightGBM 0.73286 → 0.73245 |
| Customer and wave features | Not used: DQ risk, and direct tests showed no benefit |
| Residual scans of m64 (single features, category × feature) | No miscalibration beyond a calibrated null |
| Boosting from the blend's logits (all 780 features; 228 targeted consistency / counterparty / timing features) | −0.00003 to −0.00015 |
| Blind scan of 154k feature-pair ratios and differences | Within the null; the apparent +0.0019 was a selection leak (−0.006 nested) |
| Pseudo-labels | No gain |
| Full refit, 10-fold CV | No gain |
| TabPFN v2 (CPU, subsample), RealMLP, TabICL v2, TabM, TabR | Fold-0 blend change within 0.0002; TabR −0.00004 |
| Per-wave prior alignment | +0.00002, noise |
| Composite-metric blending | 0.73670 vs 0.73676 |
| Calibration: Platt, beta, temperature, isotonic | ≤ +0.0001; isotonic −0.0005 to −0.0009 |
| Logistic stack over cat/lgb/xgb/mlp/lr | ≤ +0.0001 |
| Zero-aware features, segment interactions, EBM and EBM-taught nets | Adopted in m64; further distillation variants exhausted (best addition +0.00024) |
| DeepSets, contrastive profile embedding, DAE, pairwise AUC loss, change-point features | No usable gain |

## Conclusion

Without the snapshot route we have probably reached the ceiling. The September author found only +0.00009 of learnable signal beyond the structural model. Our own residual and pair scans found nothing beyond a calibrated null. The only public method scoring near the leader works because it reproduces the generator's per-month normalisation and quota. So the expected value of more modelling is small next to the value of a clear answer from Zindi.

The global-versus-per-snapshot diagnostic takes about an hour and should run first. It tells us whether a low-risk own-fit structural member can recover part of the gap, or whether the whole 0.0026 depends on the snapshot index. If Zindi says no, or does not answer, the right play is items 1-4 and the m5-deposit drop, accepting that we are likely within noise of every place except first.
