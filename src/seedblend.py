"""Blend one recipe per CV seed, then average across seeds in logit space. Usage: seedblend.py <out_run> <seeds,comma> a+b+c
Weights are fit on each seed's own OOF. Reports each seed's nested score and the score of the averaged nested OOFs
(every prediction of a row still comes from models that never saw its label). Writes submissions/<out_run>.csv + _oof.npy."""
import sys
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from blend import EPS, apply_w, fit_w
from cv import TARGET, score

out, seeds, recipe = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3].split("+")
y = pd.read_csv("data/Train.csv")[TARGET].to_numpy()
lg = lambda p: logit(np.clip(p, EPS, 1 - EPS))
sc = lambda p: score(log_loss(y, p), roc_auc_score(y, p))
O, T = [], []
for s in seeds:
    LO = np.column_stack([lg(np.load(f"submissions/x_{n}_s{s}_oof.npy")) for n in recipe])
    LT = np.column_stack([lg(pd.read_csv(f"submissions/x_{n}_s{s}.csv").Target.to_numpy()) for n in recipe])
    nested = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(LO, y):
        nested[b] = apply_w(LO[b], fit_w(LO[a], y[a]))
    w = fit_w(LO, y)
    print(s, f"nested {sc(nested):.5f}", dict(zip(recipe, w[:-1].round(3))), "intercept", round(w[-1], 3), flush=True)
    O.append(lg(nested)); T.append(lg(apply_w(LT, w)))
oof, test = expit(np.mean(O, 0)), expit(np.mean(T, 0))
print(f"averaged over {len(seeds)} seeds: logloss {log_loss(y, oof):.5f} auc {roc_auc_score(y, oof):.5f} score {sc(oof):.5f}")
ids = pd.read_csv(f"submissions/x_{recipe[0]}_s{seeds[0]}.csv").ID
pd.DataFrame({"ID": ids, "Target": test}).to_csv(f"submissions/{out}.csv", index=False)
np.save(f"submissions/{out}_oof.npy", oof)
