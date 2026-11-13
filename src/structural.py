"""Structural model (ADR-0009): 7 hand-built risk factors -> probit, weights fitted by us on train.
Factor ideas learned from the public September-edition 2nd-place write-up; code and weights are ours.
No snapshot/row-position features, no post-processing. Caps and z-stats come from train rows only.
Writes submissions/m66_probit7.csv (fitted weights) or, with --fixed, m67_probit7_fixed.csv: weights rounded to
the integers our fit gives (5,3,3,2,4,2,1)/20 and noise sd 0.35 (our fitted scale 2.858 = 1/0.35); only the intercept is fitted."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold
from cv import TARGET, score
from sklearn.metrics import log_loss, roc_auc_score


def factors(d):
    g = lambda c: np.stack([d[f"m{m}_{c}"].to_numpy(float) for m in range(1, 7)], 1)  # m1 = most recent
    s = lambda *cs: sum(g(c) for c in cs)
    rec = lambda a: a[:, :3].mean(1)
    old = lambda a: a[:, 3:].mean(1)
    drop = lambda a: np.maximum(1 - (rec(a) + 1) / (old(a) + 1), 0)
    ratio = lambda a, b: (a + 1) / (b + 1)
    bal = g("daily_avg_bal")
    inc = s("received_total_value", "deposit_total_value", "transfer_from_bank_total_value")
    out = s("withdraw_total_value", "paybill_total_value", "merchantpay_total_value", "mm_send_total_value")
    wd, bill = g("withdraw_total_value"), s("paybill_total_value", "merchantpay_total_value")
    return np.stack([drop(bal), drop(inc), ratio(rec(wd), old(wd)), ratio(rec(bill), old(bill)),
                     ratio(rec(out), rec(inc)), bal.std(1), 1 - d.x_90_d_activity_rate.to_numpy(float)], 1)


FIXED = "--fixed" in sys.argv
W = np.array([5, 3, 3, 2, 4, 2, 1]) / 20 / 0.35


def fit(Z, y):
    if FIXED:
        e = Z @ W
        c = minimize(lambda c: -np.sum(y * norm.logcdf(e + c) + (1 - y) * norm.logcdf(-e - c)), [-1.0]).x
        return np.r_[W, c]
    nll = lambda w: -np.sum(y * norm.logcdf(Z @ w[:-1] + w[-1]) + (1 - y) * norm.logcdf(-(Z @ w[:-1] + w[-1])))
    return minimize(nll, np.r_[np.zeros(Z.shape[1]), -1.0], method="L-BFGS-B").x


if __name__ == "__main__":
    tr, te = pd.read_csv("data/Train.csv"), pd.read_csv("data/Test.csv")
    y = tr[TARGET].to_numpy()
    Ftr, Fte = factors(tr), factors(te)
    cap = np.quantile(Ftr, 0.99, axis=0)
    Ftr, Fte = np.minimum(Ftr, cap), np.minimum(Fte, cap)
    mu, sd = Ftr.mean(0), Ftr.std(0)
    Ztr, Zte = (Ftr - mu) / sd, (Fte - mu) / sd
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Ztr, y):
        w = fit(Ztr[a], y[a])
        oof[b] = norm.cdf(Ztr[b] @ w[:-1] + w[-1])
    w = fit(Ztr, y)
    run = "m67_probit7_fixed" if FIXED else "m66_probit7"
    print(f"OOF {run}: score={score(log_loss(y, oof), roc_auc_score(y, oof)):.5f} weights={w.round(4)}")
    np.save(f"submissions/{run}_oof.npy", oof)
    pd.DataFrame({"ID": te.ID, "Target": norm.cdf(Zte @ w[:-1] + w[-1])}).to_csv(f"submissions/{run}.csv", index=False)
