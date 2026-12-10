# Zindi: Financial Stress Prediction Challenge (October Edition)

**Team JIGL** (Alice, Germain, Joseph, Liza) — **#6 on the private leaderboard** (`0.735737736`, 18 submissions; pending Zindi's final solution review until 20 December 2026).

- **Competition:** [Financial Stress Prediction Challenge (October Edition)](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09)
- **Final Leaderboard:** [Zindi Private Leaderboard (Team JIGL, #6)](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09/leaderboard)
- **Task:** Predict `liquidity_stress_next_30d` (mobile-money liquidity stress in the next 30 days) from a customer profile and 6 months of monthly transaction aggregates.
- **Metric:** `0.6 + 0.4·AUC − 1.0084·LogLoss` (60% Log Loss + 40% ROC-AUC, higher is better; [ADR-0003](docs/adr/0003-metric-probe-constant-submissions.md)).

## Final results

| Submission | Model | Train 5-fold OOF | Public LB | Private LB |
|---|---|---:|---:|---:|
| `m69_probit7_snap15.csv` (`BBT42gzf`, **Final A**) | 7-factor structural probit (per-snapshot z & 15% intercept) | **0.74048** (LL 0.22670 / AUC 0.92270) | **0.744516108** (LL 0.223711 / AUC 0.925267) | **0.735737736** (LL 0.230235 / AUC 0.919769), **#6** |
| `m68_probit7_test15.csv` (`YeQaFr6P`, **Final B**) | 7-factor structural probit (no row order, single 15% intercept) | 0.74034 | 0.744426360 | — |
| `m65_blend9_10seed.csv` (best ML blend) | 9-model ensemble (CatBoost, FT-Transformer, EBM, EBM-taught nets) × 10 seeds | 0.73859 (LL 0.22819 / AUC 0.92173) | 0.741800744 | — |
| `baseline_lgb.csv` (Stage 0 baseline) | LightGBM on trend/flow features | 0.71399 (LL 0.24738 / AUC 0.90863) | 0.720330529 | — |

The top six teams on the private leaderboard finished within `0.000064` of each other (`#1: 0.735801991` vs `#6: 0.735737736`), and our final model beat our best 9-model, 10-seed ML ensemble by `+0.00189` OOF and `+0.00272` public LB while running in ~2 seconds on CPU with no training loop.

## Getting the data
The competition data isn't committed to git (~60 MB). To reproduce any result:
1. Log in to Zindi and open [the competition page](https://zindi.world/competitions/financial-stress-prediction-challenge-2026-10-09).
2. Download `Train.csv`, `Test.csv`, `SampleSubmission.csv` and `data_dictionary.csv` from the **Data** tab (`StarterNotebook.ipynb` is already in `notebooks/`).
3. Put the files in `data/` at the repo root:
```
data/Train.csv  data/Test.csv  data/SampleSubmission.csv  data/data_dictionary.csv
```

## Reproducing our final submissions

### Option 1 — Self-contained code-review package (~2 seconds, no `uv` needed)
See [`code_review/README.md`](code_review/README.md) for the standalone submission package sent to Zindi (`code_review/solution.py`, ~120 lines, `numpy`/`pandas`/`scipy`/`scikit-learn` only):
```bash
pip install -r code_review/requirements.txt
python code_review/solution.py --data data --out m69_probe_fullsept.csv
```

### Option 2 — Full repository pipeline (`uv`)
Requires [uv](https://docs.astral.sh/uv/) (`brew install uv` or `pip install uv`). Put `Train.csv` and `Test.csv` in `data/`, then run `./reproduce.sh` (seconds, any machine). It runs `uv sync --frozen` (Python 3.12, locked packages) and writes both finals (each prediction within `1e-15` of what we submitted):
```bash
./reproduce.sh
```

`./reproduce.sh --all` also rebuilds every earlier final (Stages 6–10 model blends, about 8 h on 8 cores, fixed seeds; [ADR-0008](docs/adr/0008-exploration-distillation-finals.md)).

## Method ([ADR-0009](docs/adr/0009-structural-probit.md))
Both finals come from `src/structural.py` (and standalone `code_review/solution.py`). There is no training randomness: the weights are fixed integers and the only solved quantity is an intercept, so no seed is involved (the CV split for the OOF score uses `random_state=42`).

1. **Seven risk factors per row:** balance drop and income drop (months 1–3 vs 4–6), withdrawal and bill-payment ratios (recent vs older), recent outflow/inflow, balance volatility, and inactivity (`1 − x_90_d_activity_rate`).
2. **Capping and standardisation:** each factor is capped at its 99th percentile over all 70,000 train+test feature rows, then z-scored.
3. **Probit score:** $S = (5, 3, 3, 2, 4, 2, 1)/20 \cdot z$; prediction $= \Phi((S + c)/0.35)$. The weights and the `0.35` noise scale are the values our own maximum-likelihood probit fit gives on train, rounded (likelihood-ratio test $p = 0.34$).
4. **15% intercept:** $c$ is solved with `brentq` so the mean prediction is 15% (every training snapshot has exactly 1,500 positives out of 10,000 rows): one $c$ for the whole test file in `m68`; in `m69`, z-scores and $c$ are computed within each monthly snapshot, taken from row order (each customer appears as 4 contiguous train rows followed by 3 test rows).

No test labels, no external data, no AutoML; outputs are raw probabilities (no thresholding or rounding). The factor ideas come from a public write-up of the September edition of this challenge (credited in [ADR-0009](docs/adr/0009-structural-probit.md)); the code, validation and weights are ours. A full first-principles ablation of every step (`src/ablate.py`, ~370 variants, Stage 11 in [DECISIONS](docs/DECISIONS.md)) found no variant that beats `m69`.

## Team
| Who | Contribution |
|---|---|
| Joseph | Repo setup, Stages 2–3 (EDA & features), Stages 4–11 (models, blends, exploration, structural probit, ablation, code review) |
| Alice | Stage 1 ✅ ([brief](docs/tasks/stage1_alice.md)): baseline reproduction, Python 3.12 pin, metric probes ([ADR-0003](docs/adr/0003-metric-probe-constant-submissions.md)), initial validation |
| Liza | Team JIGL (Stages 4–5 brief: [`docs/tasks/stage4_5_liza.md`](docs/tasks/stage4_5_liza.md)) |
| Germain | Team JIGL (Stages 6–7) |

## Repository layout
- `code_review/`: self-contained Zindi code-review submission (`solution.py`, `requirements.txt`, `README.md`)
- `src/structural.py`: final structural probit (`--m69`, `--m68`, `--fixed`); `src/ablate.py`: Stage 11 ablation harness
- `src/explore.py`, `src/seedblend.py`, `src/blend.py`: Stages 8–9 exploration runner (666 logged runs in `docs/explore_results.csv`) and multi-seed logit blending
- `src/features.py`: shared feature engineering (`build(df)`)
- `src/cv.py`: shared 5-fold stratified CV harness (`load()`, `score()`, `run_cv()`)
- `src/train*.py`, `src/tune.py`, `src/calibrate.py`: LightGBM, CatBoost, XGBoost, LR, MLP, GAM training, Optuna tuning and calibration checks
- `src/eda.py`, `src/stage1_checks.py`, `src/make_constants.py`: EDA, validation checks, metric probes
- `docs/`: [`PLAN.md`](docs/PLAN.md), [`DECISIONS.md`](docs/DECISIONS.md), [`KNOWLEDGE.md`](docs/KNOWLEDGE.md), [`RULES.md`](docs/RULES.md), [`explore_results.csv`](docs/explore_results.csv), and Architecture Decision Records in [`docs/adr/`](docs/adr/README.md)
- `reports/` & `research_notes/`: literature and structural-edge research memos written during Stages 9–10
