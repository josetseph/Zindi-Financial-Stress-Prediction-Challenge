"""Score blend recipes on each seed's own folds. Usage: blend_check.py <seeds,comma> 'a+b' 'a+b+c' ...
Each model must exist as submissions/x_<name>_s<seed>_oof.npy. Weights are refit in nested folds, so scores are honest."""
import sys
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from blend import apply_w, fit_w
from cv import TARGET, score

y = pd.read_csv("data/Train.csv")[TARGET].to_numpy()
seeds = [int(s) for s in sys.argv[1].split(",")]
base = {s: np.load(f"submissions/x_parent_s{s}_oof.npy") for s in seeds}
sc = lambda p: score(log_loss(y, p), roc_auc_score(y, p))
print(f"{'recipe':<52}" + "".join(f"{'s' + str(s):>9}" for s in seeds) + f"{'mean':>9}{'vs parent':>11}")
pm = np.mean([sc(base[s]) for s in seeds])
for r in sys.argv[2:]:
    vals = []
    for s in seeds:
        X = np.column_stack([logit(np.clip(np.load(f"submissions/x_{n}_s{s}_oof.npy"), 1e-6, 1 - 1e-6)) for n in r.split("+")])
        p = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            p[b] = apply_w(X[b], fit_w(X[a], y[a])) if X.shape[1] > 1 else X[b, 0] * 0 + np.load(f"submissions/x_{r}_s{s}_oof.npy")[b]
        vals.append(sc(p))
    print(f"{r:<52}" + "".join(f"{v:9.5f}" for v in vals) + f"{np.mean(vals):9.5f}{np.mean(vals) - pm:+11.5f}")
