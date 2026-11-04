"""Optuna search (Stage 4.5/4.6) at a fast learning rate on the seed-42 folds; objective = LB score.
Usage: uv run python src/tune.py {lgb,cat} [n_trials]. Best params go into train.py / train_cat.py by hand,
then get re-scored at the final learning rate on seeds 42/43/44 (ADR-0002: tuning overfits the folds)."""
import json
import sys
import catboost as cb
import lightgbm as lgb
import numpy as np
import optuna
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from cv import SEED, load, score

model, n_trials = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 50
X, _, y, _ = load()
cats = list(X.select_dtypes("category").columns)
if model == "cat":
    X = X.astype({c: str for c in cats})
folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))


def fit(p, a, b):
    if model == "lgb":
        m = lgb.LGBMClassifier(objective="binary", learning_rate=0.05, n_estimators=5000, subsample_freq=1,
                               random_state=SEED, verbose=-1, n_jobs=4, **p)
        m.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        m = cb.CatBoostClassifier(iterations=5000, learning_rate=0.08, early_stopping_rounds=100, random_seed=SEED,
                                  verbose=0, thread_count=4, allow_writing_files=False, **p)
        m.fit(X.iloc[a], y[a], cat_features=cats, eval_set=(X.iloc[b], y[b]))
    return m.predict_proba(X.iloc[b])[:, 1]


def objective(t):
    if model == "lgb":
        p = dict(num_leaves=t.suggest_int("num_leaves", 7, 127, log=True),
                 min_child_samples=t.suggest_int("min_child_samples", 10, 400, log=True),
                 colsample_bytree=t.suggest_float("colsample_bytree", 0.1, 0.9),
                 subsample=t.suggest_float("subsample", 0.5, 1.0),
                 reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
                 reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True),
                 min_split_gain=t.suggest_float("min_split_gain", 0, 0.5))
    else:
        p = dict(depth=t.suggest_int("depth", 3, 9),
                 l2_leaf_reg=t.suggest_float("l2_leaf_reg", 0.3, 30, log=True),
                 rsm=t.suggest_float("rsm", 0.1, 1.0),
                 random_strength=t.suggest_float("random_strength", 0.1, 10, log=True),
                 bagging_temperature=t.suggest_float("bagging_temperature", 0, 2),
                 min_data_in_leaf=t.suggest_int("min_data_in_leaf", 1, 200, log=True),
                 border_count=t.suggest_categorical("border_count", [64, 128, 254]))
    oof = np.zeros(len(y))
    for a, b in folds:
        oof[b] = fit(p, a, b)
    return score(log_loss(y, oof), roc_auc_score(y, oof))


study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
study.optimize(objective, n_trials=n_trials)
print("best", round(study.best_value, 5), study.best_params)
json.dump({"score": study.best_value, "params": study.best_params}, open(f"submissions/tune_{model}.json", "w"), indent=1)
