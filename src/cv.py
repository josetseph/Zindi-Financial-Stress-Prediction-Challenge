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


def main(fit_predict, doc):
    """Shared CLI for every model script: <run> [--seed] [--folds] [--bag N] [--groups] [--raw/--no-raw]."""
    import argparse
    from features import DEFAULT
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("run")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--folds", type=int, default=N_FOLDS)
    ap.add_argument("--groups", default=",".join(DEFAULT), help="feature groups from features.GROUPS; empty = none")
    ap.add_argument("--raw", action=argparse.BooleanOptionalAction, default=DEFAULT_RAW, help="include raw m1..m6 columns")
    ap.add_argument("--bag", type=int, default=1, help="average N model seeds inside each fold (Stage 4.8)")
    ap.add_argument("--full", action="store_true",
                    help="after CV, refit on 100%% of train for 1.2x the mean early-stopped rounds -> <run>_full.csv "
                         "(model script must accept iters= and expose fit_predict.best)")
    a = ap.parse_args()
    fit_one = fit_predict
    if a.bag > 1:

        def fit_predict(Xa, ya, Xb, yb, Xt, seed):
            ps = [fit_one(Xa, ya, Xb, yb, Xt, seed * 100 + k) for k in range(a.bag)]
            return np.mean([p[0] for p in ps], 0), np.mean([p[1] for p in ps], 0)
    X, Xt, y, ids = load([g for g in a.groups.split(",") if g], raw=a.raw)
    s = run_cv(fit_predict, a.run, X, Xt, y, ids, seed=a.seed, folds=a.folds)
    if a.full:  # ponytail: CV can't score this; judge it on the LB
        iters = int(np.mean(fit_one.best) * 1.2)
        p = np.mean([fit_one(X, y, None, None, Xt, a.seed * 100 + k, iters=iters)[1] for k in range(a.bag)], 0)
        pd.DataFrame({"ID": ids, "Target": p}).to_csv(f"submissions/{a.run}_full.csv", index=False)
        print(f"FULL {a.run}: iters={iters} bag={a.bag} mean_pred={p.mean():.4f}")
    return s
