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
uv run python src/train.py <run_name>   # prints OOF scores, writes submissions/<run_name>.csv + _oof.npy
```

## Team
| Who | Owns |
|---|---|
| Alice | Stage 1: validation & metric ([brief](docs/tasks/stage1_alice.md)), then calibration/ensembling |
| Joseph | Stage 2–3 features: flows, balance |
| Germain | Stage 3 features: trends, ratios, selection |
| Liza | Stage 4 models: CatBoost/XGB/NN + tuning |

## Docs (keep these updated)
- `docs/PLAN.md`: stages and the experiment checklist
- `docs/DECISIONS.md`: change log + experiment table (log every run, including failures)
- `docs/KNOWLEDGE.md`: verified facts about the competition, data and metric, plus open questions

## Workflow
Branch per experiment, one change against a named parent run, log it in DECISIONS.md, merge only if CV improves.
