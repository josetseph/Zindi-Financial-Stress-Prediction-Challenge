"""XGBoost (Stage 4.1). Usage: uv run python src/train_xgb.py <run_name> [--seed 42] ..."""
import xgboost as xgb
from cv import main


def fit_predict(Xa, ya, Xb, yb, Xt, seed):
    m = xgb.XGBClassifier(tree_method="hist", enable_categorical=True, learning_rate=0.02, max_depth=6,
                          min_child_weight=5, subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0,
                          n_estimators=5000, early_stopping_rounds=200, eval_metric="logloss",
                          random_state=seed, n_jobs=4)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]


if __name__ == "__main__":
    main(fit_predict, __doc__)
