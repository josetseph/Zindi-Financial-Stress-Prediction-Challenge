# Stage 1 brief: Validation & metric (owner: Alice)

**Goal:** make sure our local CV score predicts the leaderboard score, so every later experiment can trust it.
**Branch:** `stage1-validation`. Open a PR to `main` when done.
**Blocks:** Joseph, Germain and Liza can explore in Stages 2–3, but nobody should tune or compare models seriously until 1.3–1.5 are settled.

## 0. Setup
Get the data first (see "Getting the data" in the README), then:
```bash
git clone https://github.com/josetseph/Zindi-Financial-Stress-Prediction-Challenge.git
cd Zindi-Financial-Stress-Prediction-Challenge
uv sync
uv run python src/train.py baseline_lgb
```
Read `docs/KNOWLEDGE.md` (facts so far) and `docs/DECISIONS.md` (how to log work) before starting.

## 1.1 Reproduce the baseline
- Expected output: `OOF baseline_lgb: logloss=0.24738 auc=0.90863 n_feats=275`.
- If your numbers differ, stop and tell the team. A difference means library versions or platform are causing non-determinism, which matters for Zindi code review.

## 1.2 Metric probe (2 submissions)
The score is "60% logloss + 40% AUC", but the exact formula isn't published (logloss is lower-better, AUC higher-better).
- **Already done:** SampleSubmission (all 0.5): logloss = ln 2 = 0.693147, AUC = 0.5 → public score **0.101028053**. The simple formulas don't fit (see KNOWLEDGE.md → Leaderboard probes), so a normalisation is involved.
- Submit **constant 0.15** to the LB. Expected: AUC = 0.5 and logloss ≈ 0.4227 if the test positive rate is about 15%.
- Submit **constant 0.10**. AUC is still 0.5, and logloss = −(p·ln 0.10 + (1−p)·ln 0.90), where p is the test positive rate.
- Then submit **`submissions/baseline_lgb.csv`**, which has known CV values, as a third data point.
- Fit the candidate formulas (with the 0.5 point, that's 4 data points) (e.g. `0.6*(1-ll) + 0.4*auc`, `0.6*ll + 0.4*(1-auc)`, …) to the 3 LB scores. Two constants with the same AUC also let you back out p.
- **Deliverable:** add a `score(y, p)` function in `src/train.py` that mirrors the LB and print it next to logloss/AUC. Record the formula and the test positive rate in KNOWLEDGE.md.
- Submissions are shared across the team (10/day). Note in DECISIONS.md what you used.

## 1.3 Repeat-customer check
"Each row is a customer's activity at a specific date", so the same customer may appear in several rows, a month apart.
- Concatenate train + test. For every row, build a key from the **m1..m5** columns (all 7 types × 4 stats + `daily_avg_bal`) and a key from the **m2..m6** columns. Count rows where one row's m2..m6 key equals another row's m1..m5 key (row B is row A one month later).
- Also try matching on profile fields (`age, gender, region, segment, earning_pattern, smartphone`) + `m{i}_daily_avg_bal` sequences alone, in case the transaction values got noise added.
- Check train↔train, test↔test and train↔test links separately.
- **If groups exist:** chain the links into customer IDs, switch `train.py` to `StratifiedGroupKFold`, and re-run the baseline. Expect a worse but more honest CV.
- **If train↔test links exist:** report to the team **before** building anything on them. Using a test customer's train label could count as a leak under Zindi rules (disqualification risk), so we decide together and log the decision.
- **Deliverable:** `src/check_groups.py`, findings in KNOWLEDGE.md, CV decision in DECISIONS.md.

## 1.4 Adversarial validation
- Label train = 0 and test = 1, then train LGBM with 5-fold CV using the `build()` features. Report the AUC.
- ~0.5 means train and test come from the same distribution and a random split is fine.
- Above ~0.6 means drift. List the top features by importance and check whether removing them changes the baseline CV. Consider validating on the train rows that look most like test.
- **Deliverable:** `src/adversarial.py`, AUC + top drifting features in KNOWLEDGE.md.

## 1.5 CV scheme
- Compare 5-fold, 10-fold and repeated stratified 3×5 (seeds 42/43/44) on the baseline. Report the mean and std of OOF logloss for each.
- Choose the cheapest scheme where the seed-to-seed std is well below the improvements we care about (~0.001 logloss).
- **Deliverable:** update `train.py` and log the choice and the numbers in DECISIONS.md. Add "minimum meaningful improvement = X" to KNOWLEDGE.md.

## 1.6 CV↔LB tracking
- Add a `Public LB` value for every submitted run in the DECISIONS.md experiment table.
- After ~5 submissions, check whether CV and LB move together. If they don't, flag it to the team. It usually means the CV scheme is wrong or the public LB is too small to be reliable.

## Done when
- [x] `score()` matches the LB within rounding (0.720331 vs LB 0.720330529)
- [x] CV scheme decided (ADR-0002); shared harness in `src/cv.py`
- [x] KNOWLEDGE.md open questions for metric / repeat customers / split answered
- [x] Every run and submission logged in DECISIONS.md

**Stage 1 closed 2026-10-26** (1.3–1.5 finished by Joseph, see ADR-0002).
