#!/usr/bin/env bash
# One command from raw data to our final submissions (Stage 7, ADR-0007). Needs data/Train.csv, Test.csv,
# SampleSubmission.csv (README -> "Getting the data") and uv. All seeds are fixed; reruns match bit-for-bit
# on the same machine (checked: m53 OOF == m50 OOF). ~1 h on an 8-core laptop.
set -euo pipefail
cd "$(dirname "$0")"
uv sync --frozen
mkdir -p submissions
G=trend,flow,win,avg,act,share   # ADR-0007 feature set

# Final A: CatBoost, 5 seeds/fold, CV 0.73402; --full also refits on 100% of train -> m53_cat_aas_bag5_full.csv
uv run python src/train_cat.py m53_cat_aas_bag5 --bag 5 --full --groups $G
# Final B inputs: two LightGBMs (different feature sets), then the logit-weighted blend, CV 0.73421 (nested)
uv run python src/train.py m52_lgb_aas_bag5 --bag 5 --groups $G
uv run python src/train.py m48_lgb_bag5 --bag 5
cp submissions/m53_cat_aas_bag5_oof.npy submissions/m50_cat_aas_bag5_oof.npy   # same run, blend reads the m50 name
cp submissions/m53_cat_aas_bag5.csv submissions/m50_cat_aas_bag5.csv
uv run python src/blend.py m54_blend m50_cat_aas_bag5 m52_lgb_aas_bag5 m48_lgb_bag5

echo "Finals: submissions/m53_cat_aas_bag5_full.csv and submissions/m54_blend.csv"
