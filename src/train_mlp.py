"""MLP on quantile-normalised features, 3 seeds averaged (Stage 4.4). Usage: uv run python src/train_mlp.py <run_name> [--seed 42] ..."""
import numpy as np
from sklearn.neural_network import MLPClassifier
from cv import main
from train_lr import dense


def fit_predict(Xa, ya, Xb, yb, Xt, seed):
    A, B, T = dense(Xa, Xb, Xt, seed)
    pb, pt = 0, 0
    for s in range(3):
        m = MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-3, learning_rate_init=1e-3, batch_size=256,
                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=10, max_iter=200,
                          random_state=seed * 10 + s).fit(A, ya)
        pb, pt = pb + m.predict_proba(B)[:, 1] / 3, pt + m.predict_proba(T)[:, 1] / 3
    return pb, pt


if __name__ == "__main__":
    main(fit_predict, __doc__)
