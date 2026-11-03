"""CatBoost with native categoricals (Stage 4.2). Usage: uv run python src/train_cat.py <run_name> [--seed 42] ..."""
import catboost as cb
from cv import main


def fit_predict(Xa, ya, Xb, yb, Xt, seed):
    cats = list(Xa.select_dtypes("category").columns)
    Xa, Xb, Xt = (d.astype({c: str for c in cats}) for d in (Xa, Xb, Xt))
    # Optuna-tuned (src/tune.py, ADR-0005); m42_cat used depth 6, l2 3, rsm 0.5
    m = cb.CatBoostClassifier(iterations=10000, learning_rate=0.03, depth=4, l2_leaf_reg=4.70, rsm=0.312,
                              random_strength=0.912, bagging_temperature=1.48, min_data_in_leaf=1, border_count=254,
                              early_stopping_rounds=300, random_seed=seed, verbose=0, thread_count=4,
                              allow_writing_files=False)
    m.fit(Xa, ya, cat_features=cats, eval_set=(Xb, yb))
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]


if __name__ == "__main__":
    main(fit_predict, __doc__)
