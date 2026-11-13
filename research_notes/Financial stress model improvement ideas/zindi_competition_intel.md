# Zindi Financial Stress Prediction Challenge: public competition intel

Research date: 2026-11-12. Everything below comes from public pages, plus one local check against `data/Train.csv` (marked LOCAL CHECK).

## Q1. What do public sources say about this challenge (data provider, how the data was built, hints)?

### Takeaway
The challenge runs as repeated "Beginner Track" editions on Zindi (August, September and October 2026 editions are documented). The dataset this team has is **byte-for-byte the same dataset as the September edition**. The September 2nd-place solution publicly documents what looks like the label generator: a 7-factor structural probit, with the top 15% per monthly snapshot labelled positive. The team's data reproduces that write-up's score exactly.

### Cited Findings
- A September-edition 2nd-place write-up exists: "Financial Stress Prediction Challenge (September Edition)", Beginner Track, user Abdo_VDL. It scored 0.744624874 public and 0.735747898 private. Its metric is `0.6*(1 - logloss/0.595) + 0.4*AUC`, which is the same as the team's `0.6 + 0.4*AUC - 1.0084*LL`. — [GitHub: AbderrahmaneTB/financial-stress-prediction-2nd-place](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place) (README and docs/DOCUMENTATION.md)
- **Data structure, per that write-up:** Train is 40,000 x 184 and Test is 30,000 x 183. The 8 profile columns (arpu, age, gender, region, smartphone, segment, earning_pattern, x_90_d_activity_rate) are constant per customer, so they identify 10,000 customers. Each customer has 4 contiguous rows in Train (snapshots 0-3, in date order) and 3 in Test (snapshots 4-6). **Every training snapshot has exactly 1,500 positives (15%).** — [DOCUMENTATION.md](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/docs/DOCUMENTATION.md)
- An August-edition repo independently found the same structure: "the pair of arpu and x_90_d_activity_rate reconstructs 10,000 latent profile groups, each with 4 training rows and 3 test rows". It used group-disjoint folds and scored 0.7217 public. — [GitHub: khalwaniev/financial-stress-prediction](https://github.com/khalwaniev/financial-stress-prediction)
- **The claimed generator**, quoted from the 2nd-place code docstring: "latent = S + N(0, 0.35^2), independently for every row; label = top 15% of the latent per month". The seven factors are listed below. Recent means M1-M3 (M1 is the most recent month) and older means M4-M6. — [final_model_mz.py](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/final_model_mz.py)
  - F0 balance drop = max(1 - (mean bal recent + 1)/(mean bal older + 1), 0), using `daily_avg_bal`
  - F1 income drop = same formula, where income = received + deposit + transfer_from_bank (`_total_value`)
  - F2 withdrawal ratio = (mean withdraw recent + 1)/(mean withdraw older + 1)
  - F3 discretionary ratio = same formula on paybill + merchantpay
  - F4 outflow/income = (sum recent outflow + 1)/(sum recent income + 1), where outflow = withdraw + paybill + merchantpay + mm_send
  - F5 balance volatility = std of the six monthly `daily_avg_bal`
  - F6 inactivity = 1 - x_90_d_activity_rate
  - Each factor is capped at its 99% quantile over all 70k rows, then z-scored **within its snapshot month**. S = (5z0 + 3z1 + 3z2 + 2z3 + 4z4 + 2z5 + 1z6)/20 and P = Phi(c_month + S/0.35). c_month is solved (brentq) so each month's mean is exactly 0.15.
- The author reports that every perturbation of this model fits worse on validation: caps on train only (-0.000073), caps per snapshot (-0.000318), caps at 98.9%/99.1% (-0.00022/-0.00030), sigma 0.33/0.37 (-0.00039/-0.00028), logistic noise (-0.0007), t(5) noise (-0.0015). He also found "no curvature, no profile effect, no customer effect across months". — [DOCUMENTATION.md section 10](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/docs/DOCUMENTATION.md); [final_model_mz.py docstring](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/final_model_mz.py)
- The strongest single factors are balance drop, income drop and outflow/income, each with a univariate AUC of about 0.72. The other four have AUCs of 0.51-0.58. The largest train/test KS distance is 0.011. — [DOCUMENTATION.md](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/docs/DOCUMENTATION.md)
- **LOCAL CHECK (done during this research):** Grouping the team's Train+Test by the 8 profile columns gives exactly 10,000 customers, contiguous blocks of 4 train and 3 test rows, and exactly 1,500 positives in each of snapshots 0-3. I re-implemented the published formula myself rather than running the downloaded script. With fixed weights, sigma 0.35 and the per-month 15% intercept, it scores **0.7404748 (LL 0.226702, AUC 0.922704)** on the team's Train. These are the **exact** numbers the 2nd-place doc reports for "Structural probit alone" (0.7404748 / 0.226702 / 0.922704). Labels enter only through the metric, so this is effectively an out-of-sample score. Conclusion: same dataset, and the generator description holds.
- The Zindi page for the current (Nov 2026) edition and its discussion board did not surface in search. The data provider is not named in any source I found.
- A closely related earlier challenge is the AI4EAC "Liquidity Stress Early Warning Challenge" (beginner). It used the same task wording (six months of mobile money history, 30-day stress, probability output, LogLoss 60% / AUC 40%) and was restricted to students in 8 East African Community countries. Its $7,500 prize pool, its dates (28-29 Mar 2026) and its public/private split (stated as both 20/80 and 30/70) are inconsistent on the page. The page does not name the data source and does not mention synthetic data. — [Zindi: liquidity-stress-early-warning-challenge](https://zindi.world/competitions/liquidity-stress-early-warning-challenge)
- Zindi ran an AI4EAC Finance Track intro session with Credable, which it describes as a financial infrastructure platform for digital credit and savings. Search snippets suggest it relates to the liquidity-stress theme, but I could not confirm that Credable supplied the data. — [luma.com/9ehyje5s](https://luma.com/9ehyje5s); [Zindi AI4EAC finance stream](https://www.zindi.africa/ai4eac/streams/finance)

### Inferences
- The labels are almost certainly synthetic or rule-generated. A fixed 7-factor score plus Gaussian noise with sd 0.35, thresholded at exactly 15% per month, reproduces the labels with no profile or customer effects. Nobody states this officially.
- The September structural model **alone** scored 0.744516 public. The team is at 0.74180 and the leader at 0.74443, which suggests the leader is roughly at the structural-model ceiling. If this edition's public split matches September's, the team's gap of about 0.0026 is consistent with not exploiting the within-snapshot structure and 15%-per-month calibration. That assumes identical test splits, which is unverified.
- The noise floor is high. Within-month LOMO, the 2nd-place LightGBM residual added only +0.00009 over the pure structural model (better in 93% of 5,000 customer bootstraps). Large further gains from ML on top of the structure are unlikely.

### Gaps
- The current edition's Zindi overview, rules and discussion threads were not indexed, so I could not check host hints or the rules on reusing publicly posted prior-edition solutions.
- I found no 1st-place write-up for any edition.
- I found no official statement that the data is synthetic, and no named data provider.

## Q2. Who hosts it, and what won earlier editions on the same data?

### Takeaway
This is a recurring Zindi Beginner Track challenge (monthly editions on the same 40k/30k data). The only top-placed public write-up is the September 2nd place: a structural probit plus a tiny LightGBM residual, with per-month calibration to 15%.

### Cited Findings
- **2nd place, September** — [repo](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place):
  - LightGBM with `init_score = logit(P0)` learns only residual corrections.
  - Features: 177 numeric columns transformed with sign*log1p|x|, 17 one-hot categorical columns and the 7 capped factors (201 total). **Every column is converted to a percentile rank within its snapshot.**
  - Very shallow, heavily regularised trees: lr 0.02, num_leaves 7, max_depth 3, min_data_in_leaf 300, lambda_l2 50, feature_fraction 0.7, bagging 0.8.
  - Averages 5 parameter variants x 50 seeds. Tree counts come from leave-one-month-out early stopping (median 14-55 trees).
  - Final step: re-solve each test month's intercept so its mean prediction is exactly 0.15.
  - Validation is leave-one-month-out on the 4 train snapshots. The test month intercept is computed from features only.
- Scores, quoted: structural alone gives validation 0.7404748, public 0.744516, private 0.735738. Structural+LGBM gives validation 0.7405629, public 0.744625, private 0.735748. — same repo
- **Single-month overfit trap:** The LightGBM residuals mainly followed `m5_deposit_*` count columns and the month-2/3 merchant-pay columns. "The month-5 deposit pattern is strong in all training months, but it did not hold in the test months". Dropping the four m5 deposit columns improved both public (0.744678) and private (0.735802). Ranks beat z-scores slightly, and removing profile columns was roughly neutral. — [DOCUMENTATION.md section 10](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place/blob/main/docs/DOCUMENTATION.md)
- Lower-ranked public repos on the same data:
  - khalwaniev (August edition): XGB+CatBoost+LGBM equal blend, about 1,100 temporal features, beta calibration, ROC-AUC about 0.911, public 0.7217. — [repo](https://github.com/khalwaniev/financial-stress-prediction)
  - esalimbacyberhub: LGBM+CatBoost with a logit-space LR stacker. The stacker's intercept fixed under-calibration (mean prediction 14.0% vs 15.0%). Raw monthly values were the biggest gain. The top feature was the balance slope z-scored within segment. Isotonic calibration, XGB, LR and MLP members did not help. Public 0.7090. — [repo](https://github.com/esalimbacyberhub-lgtm/liquidity-stress-prediction)
  - abcreativeakshay (Oct 9 edition): LGBM plus about 40 balance/cashflow features plus isotonic calibration, public 0.6996. LGBM and XGB were too correlated to blend usefully. — [repo](https://github.com/abcreativeakshay/financial-stress-prediction-challenge-2026-10-09)
  - Chrisolande: a large GBDT/TabPFN/MLP stack with OOF composite of about 0.735-0.736 and no LB reported. The author noted that an earlier 0.735 was "inflated by global feature screening and direct OOF hill-climbing". — [repo](https://github.com/Chrisolande/final_submission)
- Other public repos for this challenge that I did not open: [coleRodneyMigisha](https://github.com/coleRodneyMigisha/zindi-financial-stress-prediction), [kelvin-muthama](https://github.com/kelvin-muthama/Financial-Stress-Prediction), [FranckALPHA](https://github.com/FranckALPHA/zindi), [konatesouleymane](https://github.com/konatesouleymane/financial-stress-prediction-2026), [andrewbyar](https://github.com/andrewbyar/Financial-Stress-Prediction-Mobile-Money-)

### Inferences
- Generic GBDT stacks with heavy feature engineering plateau around 0.70-0.72 public. The step change to about 0.7445 public comes from (a) per-snapshot normalisation and ranking, (b) per-month calibration to exactly 15%, and (c) a probit link on the structural score.
- Features or validation that ignore the snapshot index mix months whose normalisation differs. That is a likely reason ML-only approaches underperform.

### Gaps
- I found no 1st-place or 3rd-place solution for any edition. I don't know what beats the structural model on private.
- I don't know whether the Nov edition's public/private split equals September's. Public scores across editions may not be comparable.

## Q3. Winning approaches in related Zindi challenges (credit, mobile money, financial health)

### Takeaway
I found little transferable detail, and it is far less relevant than the same-data finding above. Related Zindi credit challenges were won by single tuned GBDTs plus winsorisation and feature engineering. Zindi has flagged post-processing "leaderboard hacking" as a disqualification concern.

### Cited Findings
- African Credit Scoring Challenge (Nov 2024 - Jan 2025, $5k): a top-3 write-up describes feature engineering plus winsorisation (capping extremes at a quantile). Zindi warned it may disqualify solutions on usability grounds and pointed to post-processing leaderboard hacking. A 32nd-place competitor said trusting CV would have given 16th. — [discussion 24848](https://zindi.africa/competitions/african-credit-scoring-challenge/discussions/24848); [24509](https://zindi.africa/competitions/african-credit-scoring-challenge/discussions/24509); [24482](https://zindi.africa/competitions/african-credit-scoring-challenge/discussions/24482) (search snippets; threads not opened in full)
- Xente Credit Scoring (2019): one winner used a single manually tuned CatBoost with feature selection on small data. — [Zindi: meet the winners](https://zindi.africa/learn/meet-the-winners-of-the-xente-credit-scoring-challenge) (search snippet)
- Mobile Money and Financial Inclusion in Tanzania (2019) and UmojaHack 2021 Financial Health are survey-based classification tasks, not transaction time series. Their winners pages exist but I did not open them. — [winners post](https://zindi.africa/learn/meet-the-winners-of-the-mobile-money-and-financial-inclusion-in-tanzania-challenge)

### Inferences
- The "capping at a quantile" idea in African Credit Scoring matches the 99%-cap step in the generator, but that is the only overlap.
- The per-month 15% recalibration is arguably post-processing. Zindi's earlier warning about post-processing means the team should check the current edition's rules. Note that the 2nd-place solution using it was accepted and placed.

### Gaps
- I did not retrieve the Expresso churn or Loan Default Prediction winners' details. They are low priority given Q1/Q2.

## Q4. Public GitHub code for this exact challenge?

### Takeaway
Yes, several repos exist. The important one is the September 2nd-place repo, which includes the full structural model (`final_model_mz.py`, about 3 s runtime) and the LightGBM residual pipeline (`best_model_r1mzf.py`, about 17 min, deterministic).

### Cited Findings
- [AbderrahmaneTB/financial-stress-prediction-2nd-place](https://github.com/AbderrahmaneTB/financial-stress-prediction-2nd-place) contains `final_model_mz.py`, `best_model_r1mzf.py`, `data_insights.py`, docs and the original submissions. It notes that "Under Zindi's rules, copyright in prize-winning code is assigned to Zindi".
- The other repos are listed under Q2.

### Inferences
- **Rules caution:** Before using this repo's code or exact weights in the current edition, check the current edition's rules on publicly available code, prior-edition solutions, and the copyright note above. The structural *insight* (snapshot index, per-month normalisation, 15% calibration) is derivable from the provided data alone. The local check above confirms this.
- I did not run the downloaded code. The local reproduction used my own re-implementation of the published formula.

### Gaps
- I did not verify the private-LB behaviour of the structural model on the current edition. Only public numbers from September exist.
