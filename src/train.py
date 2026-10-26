"""5-fold CV LightGBM baseline -> OOF score + submission. Usage: uv run python src/train.py <run_name>"""
import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from features import build

SEED = 42
TARGET = "liquidity_stress_next_30d"

def score(logloss, auc):
    """Zindi's leaderboard score, worked out from our 4 uploads (Stage 1.2). Higher is better."""

    return 0.6 + 0.4 * auc - 1.0084 * logloss 

run = sys.argv[1] if len(sys.argv) > 1 else "baseline"

tr = pd.read_csv("data/Train.csv")
te = pd.read_csv("data/Test.csv")
X, Xt, y = build(tr), build(te), tr[TARGET].to_numpy()
for c in X.select_dtypes("category"):  # same category codes in train/test
    Xt[c] = pd.Categorical(Xt[c], categories=X[c].cat.categories)

params = dict(objective="binary", learning_rate=0.02, num_leaves=31, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
              n_estimators=5000, random_state=SEED, verbose=-1)
oof, pred = np.zeros(len(X)), np.zeros(len(Xt))
for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)):
    m = lgb.LGBMClassifier(**params).fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])],
                                         callbacks=[lgb.early_stopping(200, verbose=False)])
    oof[b] = m.predict_proba(X.iloc[b])[:, 1]
    pred += m.predict_proba(Xt)[:, 1] / 5
    print(f"fold {k}: iters={m.best_iteration_} auc={roc_auc_score(y[b], oof[b]):.5f} ll={log_loss(y[b], oof[b]):.5f}")

ll, auc = log_loss(y, oof), roc_auc_score(y, oof)
print(f"OOF {run}: logloss={ll:.5f} auc={auc:.5f} score={score(ll, auc):.5f} n_feats={X.shape[1]}")
pd.DataFrame({"ID": te.ID, "Target": pred}).to_csv(f"submissions/{run}.csv", index=False)
np.save(f"submissions/{run}_oof.npy", oof)

