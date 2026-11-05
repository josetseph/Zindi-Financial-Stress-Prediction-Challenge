"""Additive spline model (GAM): cubic splines per numeric feature + one-hot cats -> L2 logistic regression.
Stage 6 diversity model: smooth where trees are step-shaped. Usage: uv run python src/train_gam.py <run_name> ..."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer, StandardScaler
from cv import main
from train_lr import dense


def fit_predict(Xa, ya, Xb, yb, Xt, seed):
    A, B, T = dense(Xa, Xb, Xt, seed)
    n = Xa.shape[1] - len(Xa.select_dtypes("category").columns)  # numeric columns come first in dense()
    sp = SplineTransformer(n_knots=5, degree=3, knots="quantile").fit(A[:, :n])
    sc = StandardScaler()
    A, B, T = (np.hstack([sp.transform(d[:, :n]), d[:, n:]]) for d in (A, B, T))
    A = sc.fit_transform(A); B, T = sc.transform(B), sc.transform(T)
    m = LogisticRegression(C=0.001, max_iter=3000).fit(A, ya)
    return m.predict_proba(B)[:, 1], m.predict_proba(T)[:, 1]


if __name__ == "__main__":
    main(fit_predict, __doc__)
