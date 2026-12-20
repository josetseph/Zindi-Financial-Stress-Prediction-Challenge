# ADR-0004: Feature set v1 (recent-vs-older windows)

- **Status:** Accepted
- **Date:** 2026-10-26
- **Author:** josetseph

## Context
Stage 2 EDA (`src/eda.py`) found:
- **Univariate signal is weak.** The best raw column (`m3_deposit_volume`) has AUC 0.573, yet the model reaches 0.909, so the target depends on **combinations**.
- **Months 1–3 carry more signal than 4–6** (mean univariate AUC 0.526 vs 0.514).
- **Ratio and change features separate strongly.** Target rate, lowest vs highest quintile:
  - outflow/inflow m1: 10% → 25%
  - inflow m1 vs m2–6: 24% → 8.5%
  - balance m1 vs m2–6: 23% → 9%
- In the baseline, the top features were all `m1m3_vs_m4m6` ratios: balance alone had 15% of gain.
- **Profile fields are weak.**
  - segment: HVC 0.19 / LVC 0.17 / MVC 0.13, flat across earning_pattern
  - age is flat, arpu is mildly U-shaped
- **Synthetic-data clue:** in 10–31% of rows, unique counterparties > transaction count, which is impossible in real data. It carries no useful signal (received: 0.129 vs 0.160 target rate, others flat).
- **Data quality:** no negatives, no missing values, and money is rounded to 2 decimals.
- **ID structure:** ID-as-integer AUC is 0.508 and row order 0.503, so there's no exploitable structure (checked only).

## Experiments (5-fold, seed 42 unless noted; score = LB formula)
| Run | Groups | Raw cols | Feats | Score |
|---|---|---|---|---|
| e1_raw_only | – | yes | 182 | 0.67803 |
| baseline (check_old) | trend, flow | yes | 275 | 0.71399 |
| e2_no_raw | trend, flow | no | 101 | 0.71481 |
| **e3_win** | trend, flow, **win** | yes | 341 | **0.72947** (+0.0155) |
| e4_win_win2 | + month-over-month ratios | yes | 389 | 0.72903 |
| e4_win_avg | + ticket size / lumpiness | yes | 376 | 0.73022 |
| e4_win_act | + active months / recency | yes | 357 | 0.72934 |
| e4_win_share | + in/outflow composition | yes | 362 | 0.73019 |
| e5_wsplit | + other window splits (1v2–6, 12v3–6, 1v23, 12v34) | yes | 369 | 0.72938 |
| e4_win_noraw = **feat_v1** | trend, flow, win | **no** | **167** | 0.72995 |
| e5_combo_noraw | + avg, share | no | 223 | 0.73024 |
| e6_rel | + ARPU / segment-relative | no | 175 | 0.73016 |

3-seed means (42/43/44):
| Config | Mean score |
|---|---|
| baseline | 0.71457 |
| win (with raw) | 0.72987 |
| **feat_v1 (win, no raw)** | **0.73017** |
| combo, no raw | 0.73017 |

## Decision
- `DEFAULT = ("trend", "flow", "win")`, `DEFAULT_RAW = False` in `src/features.py`. **feat_v1: 167 features, 3-seed mean 0.73017 (+0.0156 over baseline).**
- **Rejected (within noise, so not worth the extra features):** `win2`, `avg`, `act`, `share`, `wsplit`, `rel`. The code stays in `features.py` so the groups can be retried with other models (`--groups`).
- The **3-vs-3-month split** is the right one: other splits add nothing, which suggests the label was generated from m1–3 vs m4–6 comparisons.

## Consequences
- **The new parent run for models is `feat_v1`, not `baseline_lgb`.** All model comparisons start from 0.72995 (seed 42).
- Features have plateaued at about 0.730 with this LGBM. More gains are more likely from models, calibration and blending (Stages 4–6), and from feature selection.
- Rejected groups may still help **diverse** models (linear/NN) or blends. They can be retried there.
