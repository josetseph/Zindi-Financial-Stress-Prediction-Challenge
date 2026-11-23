"""Forward selection of blend members over all explore runs of one seed. Usage: greedy.py <seed> <steps> [start+models]
Scores are in-sample for the few blend weights and picked from many candidates, so re-check winners with blend_check.py on other seeds."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from cv import TARGET

y = pd.read_csv("data/Train.csv")[TARGET].to_numpy().astype(float)
seed, steps = int(sys.argv[1]), int(sys.argv[2])
r = pd.read_csv("docs/explore_results.csv").dropna(subset=["score"])
r = r[(r.seed == seed) & (r.folds == 5) & (r.score > 0.68)]
L = {n: logit(np.clip(np.load(f"submissions/x_{n}_s{seed}_oof.npy"), 1e-6, 1 - 1e-6)) for n in r.name}


def fit(names):
    X = np.column_stack([L[n] for n in names] + [np.ones(len(y))])
    def f(w):
        z = X @ w
        return np.mean(np.logaddexp(0, z) - y * z), X.T @ (expit(z) - y) / len(y)
    res = minimize(f, np.r_[np.full(len(names), 1 / len(names)), 0], jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(names) + [(None, None)])
    return res.fun, res.x


cur = sys.argv[3].split("+") if len(sys.argv) > 3 else [r.sort_values("score").name.iloc[-1]]
best = fit(cur)[0]
print("start", cur, round(best, 6))
for _ in range(steps):
    ll, n = min((fit(cur + [n])[0], n) for n in L if n not in cur)
    print(f"+{n}: logloss {ll:.6f} (gain {best - ll:.6f}, about {1.0084 * (best - ll):+.5f} score)", flush=True)
    if best - ll < 1e-5:
        break
    cur, best = cur + [n], ll
print("+".join(cur))
print(dict(zip(cur, fit(cur)[1].round(3))))
