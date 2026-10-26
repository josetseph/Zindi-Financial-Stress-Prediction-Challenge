"""LightGBM baseline. Usage: uv run python src/train.py <run_name> [--seed 42] [--folds 5] [--groups trend,flow,win] [--raw]"""
import argparse
import lightgbm as lgb
from cv import SEED, N_FOLDS, load, run_cv
from features import DEFAULT, DEFAULT_RAW

ap = argparse.ArgumentParser()
ap.add_argument("run", nargs="?", default="baseline")
ap.add_argument("--seed", type=int, default=SEED)
ap.add_argument("--folds", type=int, default=N_FOLDS)
ap.add_argument("--groups", default=",".join(DEFAULT), help="feature groups from features.GROUPS; empty = none")
ap.add_argument("--raw", action=argparse.BooleanOptionalAction, default=DEFAULT_RAW, help="include the raw m1..m6 columns")
args = ap.parse_args()


def fit_predict(Xa, ya, Xb, yb, Xt, seed):
    m = lgb.LGBMClassifier(objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=50,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                           n_estimators=5000, random_state=seed, verbose=-1)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], callbacks=[lgb.early_stopping(200, verbose=False)])
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]


groups = [g for g in args.groups.split(",") if g]
run_cv(fit_predict, args.run, *load(groups, raw=args.raw), seed=args.seed, folds=args.folds)
