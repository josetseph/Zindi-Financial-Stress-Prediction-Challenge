"""Shared CV harness: every model script uses the same data, folds, score and output format (so OOFs can be blended)."""
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from features import DEFAULT, DEFAULT_RAW, build

SEED = 42
N_FOLDS = 5
TARGET = "liquidity_stress_next_30d"


def score(logloss, auc):
    """Zindi's leaderboard score, worked out from our 4 uploads (ADR-0003). Higher is better."""
    return 0.6 + 0.4 * auc - 1.0084 * logloss


def load(groups=DEFAULT, raw=DEFAULT_RAW):
    """-> X, Xt, y, test_ids. Categoricals share codes between train and test."""
    tr, te = pd.read_csv("data/Train.csv"), pd.read_csv("data/Test.csv")
    X, Xt = build(tr, groups, raw), build(te, groups, raw)
    for c in X.select_dtypes("category"):
        Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)
    return X, Xt, tr[TARGET].to_numpy(), te.ID


def run_cv(fit_predict, run, X, Xt, y, test_ids, seed=SEED, folds=N_FOLDS):
    """fit_predict(X_tr, y_tr, X_val, y_val, X_test, seed) -> (val_probs, test_probs).
    Writes submissions/<run>.csv and submissions/<run>_oof.npy. Returns the OOF score."""
    oof, pred = np.zeros(len(X)), np.zeros(len(Xt))
    for k, (a, b) in enumerate(StratifiedKFold(folds, shuffle=True, random_state=seed).split(X, y)):
        oof[b], p = fit_predict(X.iloc[a], y[a], X.iloc[b], y[b], Xt, seed)
        pred += p / folds
        print(f"fold {k}: auc={roc_auc_score(y[b], oof[b]):.5f} ll={log_loss(y[b], oof[b]):.5f}")
    ll, auc = log_loss(y, oof), roc_auc_score(y, oof)
    s = score(ll, auc)
    print(f"OOF {run}: logloss={ll:.5f} auc={auc:.5f} score={s:.5f} n_feats={X.shape[1]} seed={seed} folds={folds}")
    pd.DataFrame({"ID": test_ids, "Target": pred}).to_csv(f"submissions/{run}.csv", index=False)
    np.save(f"submissions/{run}_oof.npy", oof)
    return s
