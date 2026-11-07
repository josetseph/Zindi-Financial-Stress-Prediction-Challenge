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
Put the Zindi CSVs in `data/`, then run `./reproduce.sh` (about 2 h on 8 cores). It runs `uv sync --frozen` (Python 3.12, locked packages) and every model with fixed seeds and thread counts, and writes the two final submissions:
- `submissions/m61_blend6_5seed.csv`: six-model blend (2 CatBoost, FT-Transformer, 2 neural nets, EBM), averaged over 5 CV seeds
- `submissions/m60_blend6.csv`: six-model blend on one CV seed

Only the provided data and open-source libraries are used. Predictions are raw probabilities, never rounded. Rationale: [ADR-0008](docs/adr/0008-exploration-distillation-finals.md).

## Docs (keep these updated)
- `docs/PLAN.md`: stages and the experiment checklist
- `docs/DECISIONS.md`: change log + experiment table (log every run, including failures)
- `docs/adr/`: one file per decision (ADRs)
- `docs/tasks/`: per-person stage briefs
- `docs/KNOWLEDGE.md`: verified facts about the competition, data and metric, plus open questions

## Code layout
- `src/features.py`: `build(df)` → feature frame (shared by all models)
- `src/cv.py`: `load()`, `score()`, `run_cv(fit_predict, run, ...)`. **Every model script uses `run_cv`** so OOFs share folds and can be blended
- `src/train.py`: LightGBM, tuned (template for new model scripts). `train_cat.py` (**best**: run with `--bag 5`, `--full` adds a full-train refit), `train_xgb.py`, `train_lr.py`, `train_mlp.py`, `train_gam.py`
- `src/blend.py`: Stage 6 logit-weighted blend with an honest nested score
- `src/tune.py`: Optuna search. `src/calibrate.py`: reliability check + nested calibration
- `src/eda.py`: Stage 2 report
- `src/stage1_checks.py`: repeat-customer + adversarial checks

## Workflow
Branch per experiment, one change against a named parent run, log it in DECISIONS.md, merge only if CV improves.
