# Zindi: Financial Stress Prediction

Predict liquidity stress in the next 30 days from 6 months of mobile-money data. Metric: 60% LogLoss + 40% AUC.

## Getting the data
The data isn't in git (~60 MB); each teammate downloads it from Zindi, which also signs you up to the competition rules.
1. Log in to Zindi and open https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09
2. Join the competition and accept the rules (download stays locked until you do). Also accept the team invite so submissions count for the team.
3. Open the **Data** tab and download `Train.csv`, `Test.csv`, `SampleSubmission.csv` and `data_dictionary.csv` (`StarterNotebook.ipynb` is already in `notebooks/`).
4. Put the files in `data/` at the repo root:
```
data/Train.csv  data/Test.csv  data/SampleSubmission.csv  data/data_dictionary.csv
```

## Setup
Requires [uv](https://docs.astral.sh/uv/) (`brew install uv` or `pip install uv`).
```bash
uv sync
uv run python src/train.py <run_name> [--seed 42] [--folds 5]   # prints OOF logloss/AUC/score, writes submissions/<run_name>.csv + _oof.npy
```

## Team
| Who | Owns |
|---|---|
| Joseph | Stages 2–3: EDA & features. Reviews every stage |
| Alice | Stage 1 ✅ done ([brief](docs/tasks/stage1_alice.md)) |
| Liza | Stages 4–5 ([brief](docs/tasks/stage4_5_liza.md)), done by Joseph ✅ |
| Germain | Stages 6–7 ([ADR-0007](docs/adr/0007-ensembling-and-finals.md)), done by Joseph ✅ |

## Reproducing our final submissions (Zindi code review)
Put `Train.csv` and `Test.csv` in `data/`, then run `./reproduce.sh` (seconds, any machine). It runs `uv sync --frozen` (Python 3.12, locked packages) and writes the two finals (each prediction within 1e-15 of what we submitted):

| File | Zindi submission | Public LB | Train OOF |
|---|---|---|---|
| `submissions/m69_probit7_snap15.csv` | BBT42gzf | 0.744516 | 0.74048 |
| `submissions/m68_probit7_test15.csv` | YeQaFr6P | 0.744426 | 0.74034 |

Both come from `src/structural.py` (about 90 lines, numpy/scipy/pandas). There is no training randomness: the weights are fixed integers and the only fitted quantity is an intercept, so no seed is involved (the CV split for the OOF score uses `random_state=42`).

**Method** ([ADR-0009](docs/adr/0009-structural-probit.md)):
1. Seven risk factors per row: balance drop and income drop (months 1-3 vs 4-6), withdrawal and bill-payment ratios (recent vs older), recent outflow/inflow, balance volatility, inactivity (1 - 90-day activity rate).
2. Each factor is capped at its 99% quantile over all 70k train+test rows, then z-scored.
3. Score S = (5, 3, 3, 2, 4, 2, 1)/20 · z; prediction = Φ((S + c)/0.35). The weights and the 0.35 noise scale are the values our own probit fit gives on train, rounded.
4. The intercept c gives a 15% mean prediction (every train month has exactly 15% positives): one c for the whole test file in m68; in m69, z-scores and c are computed within each monthly snapshot, taken from row order (each customer is 4 contiguous train rows, then 3 test rows).

No test labels, no external data, no AutoML; outputs are raw probabilities (no thresholding or rounding). The factor ideas come from a public write-up of the September edition of this challenge (credited in ADR-0009); the code and weights are ours. A full ablation of every step (`src/ablate.py`, Stage 11 in [DECISIONS](docs/DECISIONS.md)) found no variant that beats m69.

`./reproduce.sh --all` also rebuilds every earlier final (Stages 6-10 model blends, about 8 h on 8 cores, fixed seeds; [ADR-0008](docs/adr/0008-exploration-distillation-finals.md)).

## Docs (keep these updated)
- `docs/PLAN.md`: stages and the experiment checklist
- `docs/DECISIONS.md`: change log + experiment table (log every run, including failures)
- `docs/adr/`: one file per decision (ADRs)
- `docs/tasks/`: per-person stage briefs
- `docs/KNOWLEDGE.md`: verified facts about the competition, data and metric, plus open questions

## Code layout
- `src/structural.py`: **the finals** (`--m69`, `--m68`); `src/ablate.py`: shared ablation harness around m69
- `src/features.py`: `build(df)` → feature frame (shared by all models)
- `src/cv.py`: `load()`, `score()`, `run_cv(fit_predict, run, ...)`. **Every model script uses `run_cv`** so OOFs share folds and can be blended
- `src/train.py`: LightGBM, tuned (template for new model scripts). `train_cat.py` (**best**: run with `--bag 5`, `--full` adds a full-train refit), `train_xgb.py`, `train_lr.py`, `train_mlp.py`, `train_gam.py`
- `src/blend.py`: Stage 6 logit-weighted blend with an honest nested score
- `src/tune.py`: Optuna search. `src/calibrate.py`: reliability check + nested calibration
- `src/eda.py`: Stage 2 report
- `src/stage1_checks.py`: repeat-customer + adversarial checks

## Workflow
Branch per experiment, one change against a named parent run, log it in DECISIONS.md, merge only if CV improves.
