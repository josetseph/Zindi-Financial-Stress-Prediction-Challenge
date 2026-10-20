# Decisions & Change Log

Append-only and newest first. Every code change, decision or experiment gets an entry. Every experiment also gets a row in the table below, **including failures**.

## Experiment log
| Date | Who | Run name | Change vs parent | CV logloss | CV AUC | Public LB | Keep? |
|---|---|---|---|---|---|---|---|
| 2026-10-20 | josetseph | sample_submission | constant 0.5 (metric probe) | 0.69315 | 0.5 | 0.101028053 | probe |
| 2026-10-20 | josetseph | baseline_lgb | LGBM, raw + trend/flow feats (275), 5-fold strat, seed 42 | 0.24738 | 0.90863 | – | ✅ parent |

## Decisions
### 2026-10-20 — Stage 1 owner
- **Decision:** Alice owns Stage 1 (metric probe, repeat-customer check, adversarial validation, CV scheme).
- **Why:** it blocks tuning, so it needs a single owner. The others don't tune until Stage 1 settles the CV scheme.

### 2026-10-20 — Project skeleton
- **Decision:** `uv` env (Python 3.12). `src/features.py` holds features and `src/train.py` holds CV, OOF and the submission. Data lives in `data/` and outputs in `submissions/` (both gitignored).
- **Why:** reproducibility for code review, and one entry point keeps experiments comparable.

### 2026-10-20 — CV scheme
- **Decision:** StratifiedKFold(5, shuffle, seed 42) for now, evaluated on OOF logloss (primary) and AUC.
- **Why:** 15% positive rate and no known groups yet. **Revisit** once we know whether customers repeat across rows (Stage 1).

### 2026-10-20 — No class weighting or resampling
- **Why:** both distort probabilities, and logloss is 60% of the score. Use raw probabilities and calibrate if needed.
