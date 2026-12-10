# Team JIGL: Financial Stress Prediction Challenge (October Edition)

Solution for submission **BBT42gzf** (`m69_probe_fullsept.csv`, submitted 22 November 2026), [private leaderboard #6](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/leaderboard) (18 total submissions; pending Zindi's final solution review until 20 December 2026). Competition page: [zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09).

## Quick start
```bash
pip install -r requirements.txt          # Python 3.12; numpy, pandas, scipy, scikit-learn only
python solution.py --data <folder with Train.csv and Test.csv> --out m69_probe_fullsept.csv
```
The script prints the train validation score and writes the submission. On our machine every prediction matches the submitted file to within 1e-15 (floating-point rounding only), so the score is identical. Reruns are byte-identical to each other, including in a fresh environment built from `requirements.txt`.

| Item | Value |
|---|---|
| Files | `solution.py` (the full pipeline, about 120 lines), `requirements.txt`, this README |
| Run time | about 2 seconds end to end (no training loop) |
| Environment | MacBook Pro 14-inch, Apple M3 (8 cores), 24 GB RAM, macOS; Python 3.12.14; CPU only, no GPU |
| Seed | `SEED = 42`. The model itself is deterministic; the seed only fixes the CV split for the validation score |
| Data | Only the competition's `Train.csv` and `Test.csv`; no external data, no pretrained models, no AutoML |

## 1. Overview and objectives
The task is to predict `liquidity_stress_next_30d`, the probability that a mobile-money customer experiences liquidity stress in the next 30 days, from a customer profile and six months of monthly transaction aggregates. The metric combines log loss (60%) and ROC-AUC (40%), so the goal is probabilities that both rank well and are well calibrated.

Instead of a black-box model, we use a structural model: a weighted sum of seven interpretable risk factors passed through a probit link. In our experiments it beat every machine-learning model we tried (gradient-boosted trees, EBMs, GAMs, neural networks and their blends): train validation score 0.74048 vs 0.73859 for our best 9-model blend.

## 2. Architecture
```
Train.csv, Test.csv
   │
   ▼
risk_factors()            7 factors per row from the monthly columns
   │
   ▼
cap at 99th percentile    computed over all train+test rows (features only)
   │
   ▼
z-score per snapshot      snapshot = the row's position within its customer block
   │
   ▼
index = z · (5,3,3,2,4,2,1)/20 / 0.35
   │
   ▼
intercept per snapshot    c chosen so the snapshot's mean prediction is 15%
   │
   ▼
Target = Φ(index + c)     raw probability, written to the submission CSV
```

## 3. Data processing (ETL)
- **Extract:** `Train.csv` (40,000 rows, with the target) and `Test.csv` (30,000 rows), read with pandas. No other source.
- **Transform:** `risk_factors()` builds seven factors from the monthly columns (`m1` = most recent month):

| # | Factor | Definition |
|---|---|---|
| 1 | Balance drop | max(1 − (mean balance m1-3 + 1)/(mean balance m4-6 + 1), 0) |
| 2 | Income drop | same, on income = received + deposit + transfer_from_bank total values |
| 3 | Withdrawal ratio | (mean withdraw m1-3 + 1)/(mean withdraw m4-6 + 1) |
| 4 | Bill ratio | same, on paybill + merchantpay total values |
| 5 | Outflow / inflow | (sum of outflow m1-3 + 1)/(sum of income m1-3 + 1); outflow = withdraw + paybill + merchantpay + mm_send |
| 6 | Balance volatility | standard deviation of the six monthly average balances |
| 7 | Inactivity | 1 − `x_90_d_activity_rate` |

Each factor is capped at its 99th percentile, computed over the features of all 70,000 rows, which tames the heavy right tails of the ratios. Each factor is then standardised within its snapshot.

- **Snapshots:** every customer appears seven times, as four consecutive rows in `Train.csv` followed by three consecutive rows in `Test.csv`, one row per monthly snapshot. The snapshot of a row is its position within that block (train row `i` → `i % 4`, test row `j` → `4 + j % 3`). We confirmed this in the training data: every train snapshot has exactly 10,000 rows and exactly 1,500 positives (15.0%); no other grouping of rows gives exact counts.
- **Load:** everything stays in memory; the only output is the submission CSV.

All processing is in `solution.py`; nothing was prepared by hand or in another program.

## 4. Data modelling
- **Model:** P(stress) = Φ((S + c)/σ), where S = Σ wₖ zₖ with w = (5, 3, 3, 2, 4, 2, 1)/20 and σ = 0.35. This is a probit model on the seven standardised factors.
- **Where the numbers come from:** we fitted the probit by maximum likelihood on the training set (5-fold cross-validation). The fitted weights came out in the proportions 5:3:3:2:4:2:1 and the fitted scale at 1/0.35. A likelihood-ratio test showed that rounding to these values is consistent with the fit (p = 0.34), and the rounded version validated better (it removes estimation noise), so the final model uses the rounded values. The intercept c is not fitted on labels. It is solved with `brentq` so that each snapshot's mean prediction equals 15%, the positive rate of every training month.
- **Validation:** 5-fold stratified cross-validation on train (`random_state=42`), scored with the leaderboard formula 0.6 + 0.4·AUC − 1.0084·LogLoss, which we derived from our own leaderboard submissions.
- **Ablation:** we varied every step one at a time, about 370 variants in total: factor windows and forms, an eighth factor, cap level and scope, scaling, weights, noise distribution and calibration. A variant had to beat this model on all four training snapshots, with a customer-level bootstrap interval above zero, to count. None did. Simulating labels from the model itself puts the real validation score at the 39th percentile, so the remaining error is consistent with label noise.
- **Credit:** the idea of seven hand-built risk factors comes from a public write-up by a top finisher of the September edition of this challenge. The code, the fitted weights and the validation are our own.

## 5. Inference
`predict()` applies the same pipeline to `Test.csv` and writes raw probabilities (no thresholding or rounding) in the `ID, Target` format of `SampleSubmission.csv`. No test labels are used. Test features are used only for the cap, the per-snapshot standardisation and the per-snapshot intercept. To score new data, run the same script on a new `Test.csv` in the same layout. The model has no trained artifact to version: its entire state is the seven weights, σ and the cap quantile, all defined as constants at the top of `solution.py`.

## 6. Performance
| Measure | Score |
|---|---|
| Train 5-fold OOF | 0.74048 (log loss 0.22670, AUC 0.92270) |
| Public leaderboard | 0.744516108 (log loss 0.223710771, AUC 0.925267005) |
| Private leaderboard | **0.735737736** (log loss 0.230235301, AUC 0.919769472), rank #6 |

For comparison, our best machine-learning blend (CatBoost, FT-Transformer, neural nets and EBMs, averaged over 10 CV seeds) scored 0.73859 OOF and 0.741801 public.

## 7. Error handling and logging
The script fails loudly rather than guessing. A missing file or column raises a pandas error that names it. `brentq` raises if no intercept gives a 15% mean, which cannot happen for finite inputs. The script prints the validation score and the output's row count and mean, so a broken run is visible at once: the mean should be 0.15 and there should be 30,000 rows.

## 8. Maintenance and monitoring
The model has about ten parameters and no training step, so retraining is not needed. If the data distribution changed, the 99% caps, the standardisation and the 15% intercept would all adapt automatically, because they are recomputed from the features at each run. Two things are worth monitoring: the monthly positive rate (the model assumes 15%) and the factor means per snapshot. If the share of stressed customers changed, `RATE` would need updating.
