"""Stage 5: calibrate a run's OOF/test predictions. Scores every method honestly (calibrator cross-fitted on the OOF).
Usage: uv run python src/calibrate.py <run> [--method platt|beta|temp|isotonic|none]
Without --method: prints the reliability table + nested score per method. With it: also writes <run>_cal(.csv/_oof.npy)."""
import argparse
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from cv import TARGET, score

EPS = 1e-6


def feats(p, method):
    p = np.clip(p, EPS, 1 - EPS)
    lg = np.log(p / (1 - p))
    return {"platt": lg[:, None], "temp": lg[:, None], "beta": np.c_[np.log(p), np.log(1 - p)]}.get(method)


class Cal:
    def __init__(self, method):
        self.method = method

    def fit(self, p, y):
        if self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=1 - EPS).fit(p, y)
        elif self.method != "none":
            # temp = slope only (no intercept); platt/beta = slope(s) + intercept. Large C = ~unregularised.
            self.m = LogisticRegression(C=1e6, fit_intercept=self.method != "temp").fit(feats(p, self.method), y)
        return self

    def predict(self, p):
        if self.method == "none":
            return p
        if self.method == "isotonic":
            return self.m.predict(p)
        return self.m.predict_proba(feats(p, self.method))[:, 1]


def nested(p, y, method, seed=0):
    out = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(p.reshape(-1, 1), y):
        out[b] = Cal(method).fit(p[a], y[a]).predict(p[b])
    return np.clip(out, EPS, 1 - EPS)


def report(p, y):
    q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    t = pd.DataFrame({"pred": p, "actual": y}).groupby(q).mean()
    print("reliability (deciles):\n", t.T.round(3).to_string())
    for meth in ("none", "temp", "platt", "beta", "isotonic"):
        c = nested(p, y, meth)
        print(f"{meth:9s} ll={log_loss(y, c):.5f} auc={roc_auc_score(y, c):.5f} score={score(log_loss(y, c), roc_auc_score(y, c)):.5f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--method")
    a = ap.parse_args()
    y = pd.read_csv("data/Train.csv")[TARGET].to_numpy()
    oof = np.load(f"submissions/{a.run}_oof.npy")
    report(oof, y)
    if a.method:
        sub = pd.read_csv(f"submissions/{a.run}.csv")
        cal = Cal(a.method).fit(oof, y)
        sub["Target"] = np.clip(cal.predict(sub.Target.to_numpy()), EPS, 1 - EPS)
        sub.to_csv(f"submissions/{a.run}_cal.csv", index=False)
        np.save(f"submissions/{a.run}_cal_oof.npy", nested(oof, y, a.method))
        print("wrote", f"submissions/{a.run}_cal.csv")
