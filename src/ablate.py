"""Shared ablation harness (Stage 11): m69's pipeline with every step exposed as an option, plus an honest comparison.
m69 learns nothing from labels (fixed weights, intercept solved from features), so its "OOF" is a train score and
picking the best of many variants overfits by selection. `compare` therefore reports per-snapshot gains and a paired
bootstrap over customers (4 contiguous train rows each); a variant counts only if it wins on all 4 snapshots and CI > 0.
Usage: from ablate import *; base = evaluate(*raw_factors()); r = evaluate(F2tr, F2te, cap_q=0.995); compare(r, base)"""
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm, rankdata
from sklearn.metrics import log_loss, roc_auc_score
from cv import TARGET, score
from structural import factors

TR, TE = pd.read_csv("data/Train.csv"), pd.read_csv("data/Test.csv")
Y = TR[TARGET].to_numpy()
SNAP_TR, SNAP_TE = np.arange(len(TR)) % 4, np.arange(len(TE)) % 3 + 4
CUST = np.arange(len(TR)) // 4
W69 = np.array([5, 3, 3, 2, 4, 2, 1]) / 20 / 0.35


def raw_factors(sums=True):
    """m69's 7 uncapped factors for train and test."""
    return factors(TR, sums), factors(TE, sums)


def _groups(scope, n_tr, n_te):
    """Row groups (train idx, test idx) over which a statistic is computed."""
    if scope == "snap":
        return [(SNAP_TR == k, np.zeros(n_te, bool)) for k in range(4)] + \
               [(np.zeros(n_tr, bool), SNAP_TE == k) for k in range(4, 7)]
    if scope == "train":
        return [(np.ones(n_tr, bool), np.ones(n_te, bool))]  # stats from train rows only (see _apply)
    return [(np.ones(n_tr, bool), np.ones(n_te, bool))]      # "all"


def evaluate(Ftr, Fte, W=W69, cap_q=0.99, cap_scope="all", cap_low_q=None, z_scope="snap", z_kind="std",
             intercept="snap", rate=0.15, link="probit"):
    """m69 = all defaults. Returns dict(score, ll, auc, per_snap, p) where p are train predictions.
    cap_scope/z_scope: 'all' (train+test rows), 'train', 'snap' (within each row-order snapshot).
    z_kind: 'std' | 'robust' (median/IQR*0.7413) | 'rank' (normal scores). cap_q=None disables capping.
    intercept: 'snap' (15% mean per snapshot), 'pooled' (15% over all train rows), 'topk' (per snapshot,
    probabilities rescaled so the expected count equals rate*n exactly in logit space - same as snap for probit).
    W: weights already divided by the noise sd (W69 = integers/20/0.35)."""
    Ftr, Fte = np.array(Ftr, float), np.array(Fte, float)
    if cap_q is not None:
        for gtr, gte in _groups(cap_scope, len(Ftr), len(Fte)):
            R = Ftr[gtr] if cap_scope == "train" else np.r_[Ftr[gtr], Fte[gte]]
            hi = np.quantile(R, cap_q, axis=0)
            lo = np.quantile(R, cap_low_q, axis=0) if cap_low_q else -np.inf
            Ftr[gtr], Fte[gte] = np.clip(Ftr[gtr], lo, hi), np.clip(Fte[gte], lo, hi)
    Ztr, Zte = np.empty_like(Ftr), np.empty_like(Fte)
    for gtr, gte in _groups(z_scope, len(Ftr), len(Fte)):
        R = Ftr[gtr] if z_scope == "train" else np.r_[Ftr[gtr], Fte[gte]]
        if z_kind == "rank":
            both = np.r_[Ftr[gtr], Fte[gte]]
            q = norm.ppf((np.apply_along_axis(rankdata, 0, both) - 0.5) / len(both))
            Ztr[gtr], Zte[gte] = q[:gtr.sum()], q[gtr.sum():]
            continue
        if z_kind == "robust":
            mu = np.median(R, 0)
            sd = (np.quantile(R, 0.75, 0) - np.quantile(R, 0.25, 0)) * 0.7413
            sd = np.where(sd > 0, sd, R.std(0))
        else:
            mu, sd = R.mean(0), R.std(0)
        Ztr[gtr], Zte[gte] = (Ftr[gtr] - mu) / sd, (Fte[gte] - mu) / sd
    F_ = norm.cdf if link == "probit" else (lambda x: 1 / (1 + np.exp(-x)))
    solve = lambda e: brentq(lambda c: F_(e + c).mean() - rate, -20, 20)
    e = Ztr @ W
    if intercept == "pooled":
        p = F_(e + solve(e))
    else:
        p = np.empty(len(e))
        for k in range(4):
            m = SNAP_TR == k
            p[m] = F_(e[m] + solve(e[m]))
    return _metrics(p)


def _metrics(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    ll, auc = log_loss(Y, p), roc_auc_score(Y, p)
    per = [score(log_loss(Y[SNAP_TR == k], p[SNAP_TR == k]), roc_auc_score(Y[SNAP_TR == k], p[SNAP_TR == k]))
           for k in range(4)]
    return dict(score=score(ll, auc), ll=ll, auc=auc, per_snap=np.array(per), p=p)


def compare(r, base, n_boot=300, seed=0):
    """Gain of r over base: total, per snapshot, paired customer-bootstrap 95% CI, and the 'counts' verdict."""
    rng = np.random.default_rng(seed)
    nc = CUST.max() + 1
    rows = np.arange(len(Y)).reshape(nc, 4)
    gains = []
    for _ in range(n_boot):
        idx = rows[rng.integers(0, nc, nc)].ravel()
        y, a, b = Y[idx], np.clip(r["p"][idx], 1e-7, 1 - 1e-7), np.clip(base["p"][idx], 1e-7, 1 - 1e-7)
        gains.append(score(log_loss(y, a), roc_auc_score(y, a)) - score(log_loss(y, b), roc_auc_score(y, b)))
    lo, hi = np.percentile(gains, [2.5, 97.5])
    d = r["per_snap"] - base["per_snap"]
    return dict(gain=r["score"] - base["score"], per_snap=d.round(5), ci=(round(lo, 5), round(hi, 5)),
                counts=bool((d > 0).all() and lo > 0))


if __name__ == "__main__":  # self-check: defaults reproduce m69's OOF 0.74048
    base = evaluate(*raw_factors())
    print(f"m69 via harness: {base['score']:.5f} per-snap {base['per_snap'].round(5)}")
    assert abs(base["score"] - 0.74048) < 5e-5, base["score"]
    print(compare(evaluate(*raw_factors(), cap_scope="train", z_scope="train"), base))
