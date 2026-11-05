# ADR-0007: Feature set v2, ensembling and final selection (Stages 6–7)

- **Status:** Accepted
- **Date:** 2026-11-04
- **Owner:** Joseph (Germain's stages, done by Joseph)

## Context
`m48_cat_bag5` (CV 0.73348) scored **0.73717** on the public LB. Its CV→LB gap was +0.0037, against +0.0055–0.0063 before. The top 4 public scores are 0.7425–0.7429. The goal was to close that gap.

## What we tried (all on the seed-42 folds, logged in DECISIONS.md)
| Idea | Result | Verdict |
|---|---|---|
| Re-ablate feature groups on tuned CatBoost (the Stage 3 rejections were measured on 31-leaf LGBM) | + `avg, act, share`: +0.0008 on **each** of seeds 42/43/44 (mean 0.73381 vs 0.73302). Raw columns, `win2`, `wsplit` and all-groups don't help | Adopted as **feature set v2** (consistent on 3/3 seeds, though under the 0.001 bar; LB checks it) |
| Customer vs peers (`g_peer`: key window features vs segment / earning_pattern / region median and percentile), `g_rel` | 0.73370 / 0.73355 vs 0.73375 | ❌ |
| Is there a simple generator formula? Spline-GAM vs CatBoost on the top-k features | k=6: tie (0.664). k=10: 0.705 vs 0.715. k=16: 0.710 vs 0.728 | ❌ Additive on the top 6 only; then interactions plus a long tail. No shortcut |
| Diverse model: spline GAM on all v2 features (`train_gam.py`, C swept 3e-4…3e-2) | 0.71447 (vs LR 0.662, MLP 0.688). OOF corr with CatBoost 0.96 | Gets weight 0 in the blend |
| Stage 6 blend: logit-space non-negative weights + intercept, scored nested (`blend.py`) | Plain mean 0.73181 (weak models drag it down). Weighted **0.73421** vs CatBoost 0.73402: **+0.0002**. Weights: CatBoost 0.88, LGBM-v2 0.07, LGBM-v1 0.10 | Final B |
| Rank averaging | Not run: it destroys calibration, and logloss is 60% of the score | – |
| Full-train refit (`--full`: 100% of train, 1.2× the mean early-stopped rounds = 1091, 5 seeds) | Not CV-measurable. Test corr with the fold-average 0.9992, same mean | LB 0.73813 vs fold-average 0.73828: no gain (−0.00015, within noise). Not used |

GBM OOFs correlate at 0.99+. The only different model (GAM) is too weak to earn weight. **Ensembling ceiling ≈ +0.0002**, as Stage 5 predicted.

## Decision: finals
- **A: `m50_cat_aas_bag5.csv`.** CatBoost (ADR-0005 params), feature set v2, 5 seeds per fold. Best single model. CV 0.73402, LB 0.73828.
- **B: `m54_blend.csv`.** Weighted blend of CatBoost-v2 + LGBM-v2 + LGBM-v1. Best on both CV (0.73421) and LB (0.73877).
- Rejected: `m53_cat_aas_bag5_full.csv`, the full-train refit. LB 0.73813, and it was to be replaced by m50 if it scored lower.
- Pick finals by **CV first**; use the public LB only to catch a broken file. Never take the best public LB alone.
- CV→LB gaps: m50 +0.0043, m54 +0.0046. The LB differences between these three are under 0.001, so they don't prove any one is better.

## Reproducibility (Zindi code review)
`./reproduce.sh` goes from raw CSVs to both finals: `uv sync --frozen`, fixed seeds everywhere, about 10 min on 8 cores. Verified 2026-11-05: a full run reproduced all four submission files byte-for-byte on the same machine, including both finals. Not tested on another machine (ADR-0001).

## Consequences
- Feature set v2 = `trend,flow,win,avg,act,share`. Scripts pass it via `--groups`. `features.DEFAULT` stays v1 so older runs still reproduce.
- What's left needs new information, not more tuning: the GBMs have plateaued around CV 0.734.
