# ADR-0003: Metric probe with constant submissions

- **Status:** Accepted, done 2026-10-26
- **Date:** 2026-10-21
- **Author:** Alice

## Context
The LB score is "60% logloss + 40% AUC", but Zindi doesn't publish how they're combined. Logloss is lower-is-better and AUC is higher-is-better, so one of them must be transformed. We need the exact formula to build a local `score()` that matches the LB, so we don't spend submissions (10/day, shared) to check ideas.

## Decision
Submit files whose LogLoss and AUC we can predict in advance. A constant prediction makes every row tie, so AUC is exactly 0.5 and only the logloss changes. A real model adds a different AUC, which shows the AUC part of the formula.

## Results
| Submission | Who | Prediction | LogLoss | AUC | Public LB score |
|---|---|---|---|---|---|
| ApXYogy5 | Alice | `baseline_lgb.csv` (real model) | 0.24276 (shown on LB) | 0.91282 (shown on LB) | **0.720330529** |
| EwoUDoiP | Alice | constant 0.15 | ≈ 0.4227 | 0.5 | 0.373738734 |
| xNrp1ujX | Alice | constant 0.10 | ≈ 0.4349 | 0.5 | 0.361400804 |
| kapTK25J | Joseph | constant 0.5 (`SampleSubmission.csv`) | 0.6931 | 0.5 | 0.101028053 |

Fitting `score = A + B·LogLoss + C·AUC` plus the public positive rate p to all four rows gives:

```
score = 0.6 + 0.4·AUC − 1.0084·LogLoss        (p = 0.150)
```

- A = 0.6 and C = 0.4 come out exactly, which matches the published 60/40 weights. B ≈ −1.0084: the logloss part works out to 0.6·(1 − LogLoss/0.595).
- **Check:** baseline LB values → 0.6 + 0.4·0.912824981 − 1.0084·0.242759467 = 0.720331, against the LB's 0.720330529.
- **Higher is better.** The real model scores best, then constant 0.15 (the true rate), then 0.10, then 0.5.

## Consequences
- `score(logloss, auc)` lives in `src/train.py` and prints after every run, next to logloss and AUC.
- One logloss point is worth ~2.5× an AUC point, so calibration work (Stage 5) pays off most.
- The public LB positive rate is 15.0%, the same as train, so constant baselines behave the same on CV and LB.
- The 3 constant submissions are measuring tools. **Never select them as finals.** (Untick them on the Submissions page.)
- Used 3 of Alice's submissions. Joseph's earlier sample-file upload served as the 4th data point for free.
