#!/usr/bin/env bash
# One command from raw data to our final submissions (Stage 7, ADR-0007). Needs data/Train.csv, Test.csv,
# SampleSubmission.csv (README -> "Getting the data") and uv. All seeds are fixed; reruns should match on the same machine.
set -euo pipefail
cd "$(dirname "$0")"
uv sync --frozen
mkdir -p submissions
G=trend,flow,win,avg,act,share   # ADR-0007 feature set

# Final A: CatBoost, 5 seeds/fold, CV 0.73402
uv run python src/train_cat.py m50_cat_aas_bag5 --bag 5 --groups $G
# Final B inputs: two LightGBMs (different feature sets), then the logit-weighted blend, CV 0.73421 (nested)
uv run python src/train.py m52_lgb_aas_bag5 --bag 5 --groups $G
uv run python src/train.py m48_lgb_bag5 --bag 5
uv run python src/blend.py m54_blend m50_cat_aas_bag5 m52_lgb_aas_bag5 m48_lgb_bag5

echo "Finals: submissions/m50_cat_aas_bag5.csv and submissions/m54_blend.csv"
