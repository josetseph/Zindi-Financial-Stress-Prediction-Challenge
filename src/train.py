"""LightGBM. Usage: uv run python src/train.py <run_name> [--seed 42] [--folds 5] [--groups trend,flow,win] [--raw]"""
import lightgbm as lgb
from cv import main


def fit_predict(Xa, ya, Xb, yb, Xt, seed):
    # Optuna-tuned (src/tune.py, ADR-0005); feat_v1 used num_leaves=31, min_child_samples=50, colsample 0.5, lambda 1
    m = lgb.LGBMClassifier(objective="binary", learning_rate=0.02, num_leaves=5, min_child_samples=15,
                           subsample=0.816, subsample_freq=1, colsample_bytree=0.394, reg_alpha=0.69,
                           reg_lambda=0.20, min_split_gain=0.396, n_estimators=10000, random_state=seed,
                           verbose=-1, n_jobs=4)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], callbacks=[lgb.early_stopping(300, verbose=False)])
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]


if __name__ == "__main__":
    main(fit_predict, __doc__)
