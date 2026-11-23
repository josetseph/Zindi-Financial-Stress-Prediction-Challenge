"""Logistic regression on quantile-normalised features (Stage 4.3). Usage: uv run python src/train_lr.py <run_name> [--seed 42] ..."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import QuantileTransformer
from cv import main


def dense(Xa, Xb, Xt, seed):
    """One-hot categoricals + numeric -> normal quantiles. Fit on the training fold only."""
    cats = list(Xa.select_dtypes("category").columns)
    num = [c for c in Xa.columns if c not in cats]
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=10**9, random_state=seed).fit(Xa[num])
    def f(d):
        return np.hstack([qt.transform(d[num])] + ([pd.get_dummies(d[cats]).to_numpy(float)] if cats else []))
    return f(Xa), f(Xb), f(Xt)


def fit_predict(Xa, ya, Xb, yb, Xt, seed):
    A, B, T = dense(Xa, Xb, Xt, seed)
    m = LogisticRegression(C=0.05, max_iter=2000).fit(A, ya)
    return m.predict_proba(B)[:, 1], m.predict_proba(T)[:, 1]


if __name__ == "__main__":
    main(fit_predict, __doc__)
