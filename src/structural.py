"""Structural model (ADR-0009): 7 hand-built risk factors -> probit, weights fitted by us on train.
Factor ideas learned from the public September-edition 2nd-place write-up; code and weights are ours.
Writes submissions/m66_probit7.csv (fitted weights) or, with --fixed, m67_probit7_fixed.csv: weights rounded to
the integers our fit gives (5,3,3,2,4,2,1)/20 and noise sd 0.35 (our fitted scale 2.858 = 1/0.35); only the intercept is fitted.
m66/m67 use no test rows, no row position and no post-processing: caps and z-stats come from train rows only.
--m68 / --m69 (ADR-0009 update 2026-11-22) add test-side steps from the September write-up; still no test labels:
  both: m67's fixed weights, outflow/inflow over sums of months 1-3, caps and z-stats over all 70k train+test rows.
  --m68: one intercept for the whole test file so its mean prediction is 15% (every train month has exactly 15%).
  --m69: snapshot index from row order (each customer is 4 contiguous train rows, then 3 test rows), z-scores and a 15%
         intercept within each snapshot, solved from that snapshot's features."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import brentq, minimize
from scipy.stats import norm
from sklearn.model_selection import StratifiedKFold
from cv import TARGET, score
from sklearn.metrics import log_loss, roc_auc_score


def factors(d, sums=False):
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
    rec_out, rec_inc = (out[:, :3].sum(1), inc[:, :3].sum(1)) if sums else (rec(out), rec(inc))
    return np.stack([drop(bal), drop(inc), ratio(rec(wd), old(wd)), ratio(rec(bill), old(bill)),
                     ratio(rec_out, rec_inc), bal.std(1), 1 - d.x_90_d_activity_rate.to_numpy(float)], 1)


M68, M69 = "--m68" in sys.argv, "--m69" in sys.argv
TEST_SIDE = M68 or M69
FIXED = "--fixed" in sys.argv or TEST_SIDE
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
    Ftr, Fte = factors(tr, TEST_SIDE), factors(te, TEST_SIDE)
    cap = np.quantile(np.r_[Ftr, Fte] if TEST_SIDE else Ftr, 0.99, axis=0)
    Ftr, Fte = np.minimum(Ftr, cap), np.minimum(Fte, cap)
    snap_tr, snap_te = np.arange(len(tr)) % 4, np.arange(len(te)) % 3 + 4  # m69 only
    if M69:
        Ztr, Zte = np.empty_like(Ftr), np.empty_like(Fte)
        for F, Z, s in [(Ftr, Ztr, snap_tr), (Fte, Zte, snap_te)]:
            for k in np.unique(s):
                m = s == k
                Z[m] = (F[m] - F[m].mean(0)) / F[m].std(0)
    else:
        R = np.r_[Ftr, Fte] if TEST_SIDE else Ftr
        mu, sd = R.mean(0), R.std(0)
        Ztr, Zte = (Ftr - mu) / sd, (Fte - mu) / sd
    at15 = lambda e, lim: brentq(lambda c: norm.cdf(e + c).mean() - 0.15, -lim, lim)  # intercept giving a 15% mean
    oof = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Ztr, y):
        if M69:
            for k in range(4):
                m = snap_tr == k
                bb = b[m[b]]
                oof[bb] = norm.cdf(Ztr[bb] @ W + at15(Ztr[m] @ W, 5))
        else:
            w = fit(Ztr[a], y[a])
            oof[b] = norm.cdf(Ztr[b] @ w[:-1] + w[-1])
    w = fit(Ztr, y)
    e = Zte @ w[:-1] + w[-1]
    if M68:
        e = e + at15(e, 2)
    if M69:
        for k in range(4, 7):
            m = snap_te == k
            e[m] = Zte[m] @ W + at15(Zte[m] @ W, 5)
    run = "m69_probit7_snap15" if M69 else "m68_probit7_test15" if M68 else "m67_probit7_fixed" if FIXED else "m66_probit7"
    print(f"OOF {run}: score={score(log_loss(y, oof), roc_auc_score(y, oof)):.5f} weights={w.round(4)}")
    np.save(f"submissions/{run}_oof.npy", oof)
    pd.DataFrame({"ID": te.ID, "Target": norm.cdf(e)}).to_csv(f"submissions/{run}.csv", index=False)
