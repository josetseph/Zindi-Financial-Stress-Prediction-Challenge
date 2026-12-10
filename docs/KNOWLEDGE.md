# Knowledge Base

Facts we've confirmed about the competition, data and metric. Add a date and source to each entry. If something here turns out wrong, edit it rather than leaving it in place.

## Competition
- **Task:** predict P(liquidity stress in the 30 days after the observation date) from 6 months of mobile-money history.
- **Metric (verified 2026-10-26, Alice, from 4 LB submissions):** `score = 0.6 + 0.4·AUC − 1.0084·LogLoss`. **Higher is better** (LB rank 1 ≈ 0.742). It reproduces our baseline's LB score to 6 decimals. Implemented as `score()` in `src/train.py`, which prints it after every run. Details: [ADR-0003](adr/0003-metric-probe-constant-submissions.md).
  - The leaderboard shows the LogLoss and ROC AUC behind each score: expand the team's row.
  - **Weights in practice:** −0.01 logloss ≈ +0.010 score, while +0.01 AUC ≈ +0.004 score. Logloss matters ~2.5× more per unit.
- **Public LB positive rate ≈ 15.0%** (backed out from the constant 0.15 and 0.10 submissions), the same as train.
- **Implication:** calibration matters more than ranking. Submit raw probabilities with no thresholding or rounding (this is a rule), and never clip probabilities to 0 or 1.
- **Submission:** `ID,Target`, 30,000 rows. Limits are 10/day and 200 total. **We must pick 2 final submissions** (otherwise the best 2 on the public LB are used).
- **LB split:** the overview says public 30%, the rules say 20%. Either way the public LB is small (~6–9k rows), so trust CV over LB.
- **Rules:** open-source only, **no AutoML**, only the provided data, pretrained models OK if they're open, fixed seeds required. The top 10 must submit reproducible code within 48h. Data leaks or exploits can lead to disqualification.
- **Team:** max 4. No new members in the final 5 days. Don't share code outside the team.
- **Our Zindi team: JIGL** (leader `josetseph`; members `lnaikins`, `germainemil`, `lisrice98`). Formed 2026-10-20. Final result (2026-11-29): **#6 on the private leaderboard** (`0.735737736`, LL `0.230235301`, AUC `0.919769472`; 18 total submissions; pending final review until 2026-12-20). [Leaderboard](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/leaderboard).

## Validation (ADR-0002)
- 5-fold stratified, seed 42, via `src/cv.py`. Compare runs on `score`. Final best: **m69_probit7_snap15 = 0.74048 OOF / 0.744516 public / 0.735738 private (#6)** (best ML blend: `m65_blend9_10seed` = 0.73859 OOF / 0.741801 public; Stage 4 best single GBM: `m48_cat_bag5` = 0.73348; baseline `0.71399`).

## Data (verified 2026-10-20)
- `Train.csv` 40,000 × 184, `Test.csv` 30,000 × 183. Target `liquidity_stress_next_30d`.
- **Positive rate 15.0%.** The constant-0.15 prediction has logloss ≈ 0.4227 (reference floor).
- **No missing values** and no ID overlap between train and test. No exact duplicate feature rows in train.
- Columns:
  - Profile: `arpu, age, gender, region (7), smartphone, segment (HVC/MVC/LVC), earning_pattern (Irregular/Monthly/Weekly)`
  - `x_90_d_activity_rate`
  - 7 transaction types × 6 months × 4 stats: `m{1..6}_{type}_{volume|total_value|highest_amount|<unique counterparties>}`. **m1 = most recent.**
    - Types: `paybill, merchantpay, transfer_from_bank, mm_send, received, deposit, withdraw`
    - Counterparty column names: `companies, merchants, banks, recipients, senders, agents, agents`
  - `m{1..6}_daily_avg_bal`
- Single-variable target rate: segment HVC 0.19 / LVC 0.17 / MVC 0.13. Gender, smartphone, earning_pattern and region are all ≈ flat (0.13–0.155).
- The full dictionary is in `data/data_dictionary.csv` (download it from Zindi, see README).

## Leaderboard probes
| Date | File | True logloss | True AUC | Public score |
|---|---|---|---|---|
| 2026-10-20 | SampleSubmission (all 0.5) | 0.693147 (ln 2, independent of labels) | 0.5 | **0.101028053** (rank 87) |

- Solved: see the Metric line above and ADR-0003. Joseph independently refit A, B, C and p on 2026-10-26: max residual 1e-9.

## Open questions
- [x] Exact metric formula → `0.6 + 0.4·AUC − 1.0084·LogLoss`, higher is better (see Competition above).
- [x] Same customer in several rows? **Yes, corrected 2026-11-10.** 10,000 exact profiles, 7 rows each (4 train, 3 test), but labels are almost independent across a profile's rows (sibling AUC 0.5085). Random folds kept, linkage not used in submissions. See ADR-0002.
- [x] Train/test split random? **Yes.** Adversarial AUC 0.501.
- [ ] Which of 20% / 30% is the real public LB share?

## Learnings (from experiments)
- 2026-11-07: **A single public LB score is noisy.** Subsampling our OOFs to a 20-30% public share moves one file's score by +-0.0046-0.0074, but two near-identical files differ by only +-0.0004-0.0005. Compare files on the LB; don't read much into one absolute score.
- 2026-11-07: **Selection inside the fold is what makes neural nets competitive here.** On RFE-20 the net goes 0.729 -> 0.7344, level with CatBoost. 14 of the 20 features are picked in all 5 folds: balance decline, falling inflows, rising out/in ratio, withdrawal and paybill trends.
- 2026-11-07: **Distillation gives the best single model (about 0.7357 on 5 seeds) but adds nothing to the blend.** Stronger teachers don't help. It only helps nets; CatBoost as student gains nothing.
- 2026-11-07: **The blend is the ceiling so far: about 0.737 CV.** New feature groups, shape features, stacking and residual boosting all found nothing more. HVC customers are the weak spot (AUC 0.875 vs about 0.92).
- 2026-11-07: CatBoost's `bagging_temperature`, `min_data_in_leaf` and MVS sampling have no effect with our tuned parameters: they give exactly the parent's score.
- 2026-11-03: **CatBoost (depth 4) with 5-seed bagging is the best single model: 0.73348** (+0.0035 over feat_v1). Shallow trees beat deep ones, and LGBM tuning picked 5 leaves.
- 2026-11-03: **GBMs are already calibrated.** Platt/beta/temperature ≤ +0.0001, isotonic hurts. Tree models are 0.99 correlated, so stacking with XGB/MLP/LR adds ≤ +0.0001.
- 2026-10-27: **The CV gain holds on the LB.** feat_v1 LB 0.73543 vs CV 0.72995 (gap +0.0055). Baseline LB 0.72033 vs CV 0.71399 (gap +0.0063). LB gain +0.0151 vs CV gain +0.0160. The gap is stable, so keep trusting CV.
- 2026-10-26: **The signal is in recent (m1–3) vs older (m4–6) comparisons**: balance, inflow, out/in ratio change, withdrawals. Raw columns are individually weak (AUC ≤ 0.573). The window features gave +0.0155. Other splits, ratios and normalisations add nothing. Features have plateaued at ~0.730 with LGBM (ADR-0004).
- 2026-10-26: The data is synthetic (unique counterparties > transactions in 10–31% of rows), so look for the generator's structure rather than real-world behaviour.
- 2026-10-26: **Noise floor.** Seed-to-seed std of the 5-fold score is 0.0005 (range 0.001). Treat gains < 0.001 as noise and confirm < 0.003 on 3 seeds. 10-fold scores ~0.0025 higher than 5-fold, so never compare across schemes.
- 2026-10-26: **CV and LB agree.** baseline_lgb CV: ll 0.2474 / AUC 0.9086 / score 0.7139. Public LB: ll 0.2428 / AUC 0.9128 / score 0.7203. The LB is ~0.006 higher (an easier public slice), but close enough to trust CV.
- 2026-10-20: LightGBM + basic trend/flow features gives OOF logloss 0.2474 and AUC 0.9086. The signal is strong.
