"""Stage 6 blending of runs that share the seed-42 folds. Usage: uv run python src/blend.py <out_run> <run> <run> ...
Reports OOF correlations, the plain mean, and a logit-space weighted blend (w >= 0, + intercept, fitted by
minimising logloss). The weighted blend is scored honestly (weights refit in 5 inner folds, seed 0) and then
fitted on the full OOF and applied to the test predictions -> submissions/<out_run>.csv (+ _oof.npy)."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from cv import TARGET, score

EPS = 1e-6


def fit_w(L, y):
    """Non-negative weights + intercept on logits L (n, k)."""
    k = L.shape[1]
    f = lambda p: log_loss(y, np.clip(expit(L @ p[:k] + p[k]), EPS, 1 - EPS))
    r = minimize(f, np.r_[np.full(k, 1 / k), 0], method="L-BFGS-B", bounds=[(0, None)] * k + [(None, None)])
    return r.x


def apply_w(L, w):
    return np.clip(expit(L @ w[:-1] + w[-1]), EPS, 1 - EPS)


def rep(name, y, p):
    ll, a = log_loss(y, p), roc_auc_score(y, p)
    print(f"{name}: logloss={ll:.5f} auc={a:.5f} score={score(ll, a):.5f}")


def main(out, runs):
    y = pd.read_csv("data/Train.csv")[TARGET].to_numpy()
    O = np.column_stack([np.load(f"submissions/{r}_oof.npy") for r in runs])
    T = np.column_stack([pd.read_csv(f"submissions/{r}.csv").Target.to_numpy() for r in runs])
    ids = pd.read_csv(f"submissions/{runs[0]}.csv").ID
    print("OOF correlation:\n", pd.DataFrame(np.corrcoef(O.T), runs, runs).round(3).to_string())
    for r, o in zip(runs, O.T):
        rep(f"  {r}", y, o)
    rep("mean", y, O.mean(1))
    LO, LT = logit(np.clip(O, EPS, 1 - EPS)), logit(np.clip(T, EPS, 1 - EPS))
    nested = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(LO, y):
        nested[b] = apply_w(LO[b], fit_w(LO[a], y[a]))
    rep("weighted (nested, honest)", y, nested)
    w = fit_w(LO, y)
    print("weights:", dict(zip(runs, w[:-1].round(3))), "intercept:", round(w[-1], 3))
    pd.DataFrame({"ID": ids, "Target": apply_w(LT, w)}).to_csv(f"submissions/{out}.csv", index=False)
    np.save(f"submissions/{out}_oof.npy", nested)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
