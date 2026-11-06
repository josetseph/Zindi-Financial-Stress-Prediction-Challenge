"""Stage 8: exhaustive search. Every idea is a named entry in E, screened against `parent` on the same folds.
Usage: uv run python src/explore.py <name-prefix-or-all> [--seed 42] [--jobs 4] [--threads 2]
Resumable: results append to docs/explore_results.csv; a (name, seed) already there is skipped.
Protocol (ADR-0008): screen on seed 42 -> confirm on 43/44 -> judge the final combination on 45/46.
tx_* entries use the test rows without labels: check the "only provided data" rule before submitting one."""
import argparse, csv, multiprocessing, os, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from cv import load, run_cv, score

OUT = "docs/explore_results.csv"
V2 = "trend,flow,win,avg,act,share"
THREADS = 2
E = {}


def add(name, model="cat", groups=V2, raw=False, wrap=None, pre=None, **params):
    E[name] = dict(model=model, groups=groups, raw=raw, wrap=wrap, pre=pre, params=params)


# ---------- models: fn(Xa, ya, Xb, yb, Xt, seed, **params) -> (val_probs, test_probs)
def split_cats(d):
    return list(d.select_dtypes("category").columns)


CAT = dict(iterations=10000, learning_rate=0.03, depth=4, l2_leaf_reg=4.70, rsm=0.312, random_strength=0.912,
           bagging_temperature=1.48, min_data_in_leaf=1, border_count=254, early_stopping_rounds=300)


def m_cat(Xa, ya, Xb, yb, Xt, seed, weight=None, baseline=None, drop_cats=False, **over):
    import catboost as cb
    p = {**CAT, **over}
    if "bootstrap_type" in over and over["bootstrap_type"] != "Bayesian":
        p.pop("bagging_temperature")
    if drop_cats:
        keep = [c for c in Xa if c not in split_cats(Xa)]
        Xa, Xb, Xt = Xa[keep], Xb[keep], Xt[keep]
    cats = split_cats(Xa)
    Xa, Xb, Xt = (d.astype({c: str for c in cats}) for d in (Xa, Xb, Xt))
    m = cb.CatBoostClassifier(random_seed=seed, verbose=0, thread_count=THREADS, allow_writing_files=False, **p)
    bl = baseline or (None, None, None)
    tr = cb.Pool(Xa, ya, cat_features=cats, weight=weight, baseline=bl[0])
    va, te = cb.Pool(Xb, yb, cat_features=cats, baseline=bl[1]), cb.Pool(Xt, cat_features=cats, baseline=bl[2])
    m.fit(tr, eval_set=va if p.get("early_stopping_rounds") else None)
    return m.predict_proba(va)[:, 1], m.predict_proba(te)[:, 1]


LGB = dict(objective="binary", learning_rate=0.02, num_leaves=5, min_child_samples=15, subsample=0.816, subsample_freq=1,
           colsample_bytree=0.394, reg_alpha=0.69, reg_lambda=0.20, min_split_gain=0.396, n_estimators=10000)


def m_lgb(Xa, ya, Xb, yb, Xt, seed, stop=300, **over):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(**{**LGB, **over}, random_state=seed, verbose=-1, n_jobs=THREADS)
    cb = [lgb.early_stopping(stop, verbose=False)] if stop else None
    m.fit(Xa, ya, eval_set=[(Xb, yb)], callbacks=cb)
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]


XGB = dict(tree_method="hist", enable_categorical=True, learning_rate=0.02, max_depth=4, min_child_weight=5, subsample=0.8,
           colsample_bytree=0.4, n_estimators=10000, early_stopping_rounds=300, eval_metric="logloss")


def m_xgb(Xa, ya, Xb, yb, Xt, seed, **over):
    import xgboost as xgb
    m = xgb.XGBClassifier(**{**XGB, **over}, random_state=seed, n_jobs=THREADS)
    m.fit(Xa, ya, eval_set=[(Xb, yb)], verbose=False)
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]


def m_hgb(Xa, ya, Xb, yb, Xt, seed, **over):
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    os.environ["OMP_NUM_THREADS"] = str(THREADS)
    p = dict(learning_rate=0.03, max_iter=3000, max_depth=4, max_features=0.4, l2_regularization=5.0, min_samples_leaf=15,
             early_stopping=True, validation_fraction=0.1, n_iter_no_change=100, categorical_features="from_dtype", random_state=seed)
    m = H(**{**p, **over}).fit(Xa, ya)
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]


def dense(Xa, Xb, Xt, seed):
    """One-hot + normal quantiles, numeric first. Fit on the training fold only."""
    from train_lr import dense as d
    return d(Xa, Xb, Xt, seed)


def m_sk(Xa, ya, Xb, yb, Xt, seed, kind="et", **over):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    from sklearn.neural_network import MLPClassifier
    from sklearn.kernel_approximation import Nystroem
    A, B, T = dense(Xa, Xb, Xt, seed)
    if kind == "nystroem":
        ny = Nystroem(n_components=over.pop("k", 500), gamma=over.pop("gamma", 0.003), random_state=seed).fit(A)
        A, B, T = ny.transform(A), ny.transform(B), ny.transform(T)
    if kind == "poly":  # LR on pairwise products of the numeric columns most correlated with the label
        k = over.pop("k", 40)
        idx = np.argsort(-np.abs(np.corrcoef(A.T, ya)[-1, :-1]))[:k]
        def poly(d):
            i, j = np.triu_indices(k, 1)
            return np.hstack([d, d[:, idx[i]] * d[:, idx[j]]])
        A, B, T = poly(A), poly(B), poly(T)
    mk = {"et": lambda: ExtraTreesClassifier(**{**dict(n_estimators=800, min_samples_leaf=3, max_features=0.3, n_jobs=THREADS, random_state=seed), **over}),
          "rf": lambda: RandomForestClassifier(**{**dict(n_estimators=800, min_samples_leaf=5, max_features=0.2, n_jobs=THREADS, random_state=seed), **over}),
          "lr": lambda: LogisticRegression(**{**dict(C=0.05, max_iter=3000), **over}),
          "poly": lambda: LogisticRegression(**{**dict(C=0.005, max_iter=3000), **over}),
          "nystroem": lambda: LogisticRegression(**{**dict(C=0.05, max_iter=3000), **over}),
          "sgd": lambda: SGDClassifier(**{**dict(loss="log_loss", penalty="elasticnet", alpha=1e-4, l1_ratio=0.5, max_iter=200, random_state=seed), **over}),
          "knn": lambda: KNeighborsClassifier(**{**dict(n_neighbors=200, weights="distance", n_jobs=THREADS), **over}),
          "nb": lambda: GaussianNB(), "lda": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
          "qda": lambda: QuadraticDiscriminantAnalysis(reg_param=over.get("reg_param", 0.5)),
          "mlp": lambda: MLPClassifier(**{**dict(hidden_layer_sizes=(256, 128), alpha=1e-2, early_stopping=True, batch_size=256, max_iter=100, random_state=seed), **over})}[kind]()
    m = mk.fit(A, ya)
    return m.predict_proba(B)[:, 1], m.predict_proba(T)[:, 1]


def m_gam(Xa, ya, Xb, yb, Xt, seed, knots=5, C=0.001, top_pairs=0):
    """Spline GAM; top_pairs > 0 adds spline-free products of the most label-correlated numeric columns."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import SplineTransformer, StandardScaler
    A, B, T = dense(Xa, Xb, Xt, seed)
    n = Xa.shape[1] - len(split_cats(Xa))
    sp = SplineTransformer(n_knots=knots, degree=3, knots="quantile").fit(A[:, :n])
    def f(d):
        parts = [sp.transform(d[:, :n]), d[:, n:]]
        if top_pairs:
            i, j = np.triu_indices(top_pairs, 1)
            parts.append(d[:, idx[i]] * d[:, idx[j]])
        return np.hstack(parts)
    idx = np.argsort(-np.abs(np.corrcoef(A[:, :n].T, ya)[-1, :-1]))[:top_pairs] if top_pairs else None
    sc = StandardScaler().fit(f(A))
    m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(f(A)), ya)
    return m.predict_proba(sc.transform(f(B)))[:, 1], m.predict_proba(sc.transform(f(T)))[:, 1]


def m_ebm(Xa, ya, Xb, yb, Xt, seed, **over):
    from interpret.glassbox import ExplainableBoostingClassifier as EBM
    p = dict(interactions=20, learning_rate=0.015, max_rounds=3000, outer_bags=4, inner_bags=0, n_jobs=THREADS, random_state=seed)
    m = EBM(**{**p, **over}).fit(Xa, ya)
    return m.predict_proba(Xb)[:, 1], m.predict_proba(Xt)[:, 1]


def m_nn(Xa, ya, Xb, yb, Xt, seed, hidden=(256, 256), drop=0.2, wd=1e-4, lr=1e-3, plr=0, k=1, epochs=60, batch=256,
         smooth=0.0, mixup=0.0, nbag=3, patience=8, sigma=0.1):
    """Torch MLP on quantile-normal inputs. plr>0: periodic numeric embeddings of that size (PLR). k>1: k parallel
    heads averaged (TabM-style). Early-stops on the validation fold; nbag seeds averaged. CPU, so it stays deterministic."""
    import torch
    from torch import nn
    torch.set_num_threads(THREADS)
    A, B, T = dense(Xa, Xb, Xt, seed)
    n = Xa.shape[1] - len(split_cats(Xa))
    A, B, T, Y = (torch.tensor(v, dtype=torch.float32) for v in (A, B, T, ya.astype(float)))

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            d = A.shape[1]
            if plr:
                s.freq = nn.Parameter(torch.randn(n, plr) * sigma)
                s.proj = nn.Linear(2 * plr, plr)
                d = n * plr + A.shape[1] - n
            layers = []
            for h in hidden:
                layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(drop)]
                d = h
            s.body, s.head = nn.Sequential(*layers), nn.Linear(d, k)

        def forward(s, x):
            if plr:
                a = 2 * torch.pi * x[:, :n, None] * s.freq
                x = torch.cat([torch.relu(s.proj(torch.cat([a.sin(), a.cos()], -1))).flatten(1), x[:, n:]], 1)
            return s.head(s.body(x))

    def pred(net, X):
        net.eval()
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(net(X[i:i + 4096])).mean(1).numpy() for i in range(0, len(X), 4096)])

    pb, pt = 0, 0
    for b in range(nbag):
        torch.manual_seed(seed * 100 + b)
        net = Net()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        steps = epochs * (len(A) // batch + 1)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps)
        best, state, bad = 9e9, None, 0
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(A))
            for i in range(0, len(A), batch):
                ix = perm[i:i + batch]
                x, t = A[ix], Y[ix]
                if mixup:
                    lam = np.random.default_rng(seed + ep + i).beta(mixup, mixup)
                    j = torch.randperm(len(ix))
                    x, t = lam * x + (1 - lam) * x[j], lam * t + (1 - lam) * t[j]
                t = t * (1 - smooth) + smooth / 2
                loss = nn.functional.binary_cross_entropy_with_logits(net(x), t[:, None].expand(-1, k))
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            ll = log_loss(yb, np.clip(pred(net, B), 1e-6, 1 - 1e-6))
            if ll < best:
                best, state, bad = ll, {n_: v.clone() for n_, v in net.state_dict().items()}, 0
            elif (bad := bad + 1) >= patience:
                break
        net.load_state_dict(state)
        pb, pt = pb + pred(net, B) / nbag, pt + pred(net, T) / nbag
    return pb, pt


def m_seq(Xa, ya, Xb, yb, Xt, seed, kind="gru", size=64, drop=0.2, lr=1e-3, wd=1e-4, epochs=60, batch=256, nbag=3, patience=8):
    """Reads the monthly columns as a 6-step sequence (oldest first), joined with the other features. Needs raw=True."""
    import re
    import torch
    from torch import nn
    torch.set_num_threads(THREADS)
    ms = [c for c in Xa if re.match(r"m1_", c)]
    seq = [[f"m{i}_{c[3:]}" for c in ms] for i in range(6, 0, -1)]
    other = [c for c in Xa if not re.match(r"m[1-6]_", c)]
    def tens(d):
        v = np.stack([d[c].to_numpy(float) for c in seq], 1)
        return np.sign(v) * np.log1p(np.abs(v))
    SA, SB, ST = tens(Xa), tens(Xb), tens(Xt)
    mu, sd = SA.mean((0, 1), keepdims=True), SA.std((0, 1), keepdims=True) + 1e-6
    A, B, T = dense(Xa[other], Xb[other], Xt[other], seed)
    SA, SB, ST, A, B, T, Y = (torch.tensor(v, dtype=torch.float32) for v in ((SA - mu) / sd, (SB - mu) / sd, (ST - mu) / sd, A, B, T, ya.astype(float)))

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            c = SA.shape[2]
            if kind == "gru":
                s.enc = nn.GRU(c, size, batch_first=True, bidirectional=True)
            else:
                s.enc = nn.Sequential(nn.Conv1d(c, size, 2), nn.ReLU(), nn.Conv1d(size, size * 2, 2), nn.ReLU())
            s.head = nn.Sequential(nn.Linear(size * 2 + A.shape[1], 256), nn.ReLU(), nn.Dropout(drop), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(drop), nn.Linear(128, 1))

        def forward(s, q, x):
            h = s.enc(q)[1].transpose(0, 1).flatten(1) if kind == "gru" else s.enc(q.transpose(1, 2)).mean(2)
            return s.head(torch.cat([h, x], 1))[:, 0]

    def pred(net, Q, X):
        net.eval()
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(net(Q[i:i + 4096], X[i:i + 4096])).numpy() for i in range(0, len(X), 4096)])

    pb, pt = 0, 0
    for b_ in range(nbag):
        torch.manual_seed(seed * 100 + b_)
        net = Net()
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(A) // batch + 1))
        best, state, bad = 9e9, None, 0
        for ep in range(epochs):
            net.train()
            perm = torch.randperm(len(A))
            for i in range(0, len(A), batch):
                ix = perm[i:i + batch]
                loss = nn.functional.binary_cross_entropy_with_logits(net(SA[ix], A[ix]), Y[ix])
                opt.zero_grad(); loss.backward(); opt.step(); sch.step()
            ll = log_loss(yb, np.clip(pred(net, SB, B), 1e-6, 1 - 1e-6))
            if ll < best:
                best, state, bad = ll, {k: v.clone() for k, v in net.state_dict().items()}, 0
            elif (bad := bad + 1) >= patience:
                break
        net.load_state_dict(state)
        pb, pt = pb + pred(net, SB, B) / nbag, pt + pred(net, ST, T) / nbag
    return pb, pt


MODELS = dict(seq=m_seq, cat=m_cat, lgb=m_lgb, xgb=m_xgb, hgb=m_hgb, sk=m_sk, gam=m_gam, ebm=m_ebm, nn=m_nn)


# ---------- wrappers: change what the model sees inside each fold, so nothing leaks from the validation rows
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def inner_oof(fit, Xa, ya, Xt_list, seed, folds=4):
    """Out-of-fold preds on Xa, and fold-averaged preds on each frame in Xt_list."""
    from sklearn.model_selection import StratifiedKFold
    oof, outs = np.zeros(len(Xa)), [np.zeros(len(d)) for d in Xt_list]
    for a, b in StratifiedKFold(folds, shuffle=True, random_state=seed + 1).split(Xa, ya):
        oof[b], _ = fit(Xa.iloc[a], ya[a], Xa.iloc[b], ya[b], Xa.iloc[b], seed)
        for k, d in enumerate(Xt_list):
            outs[k] += fit(Xa.iloc[a], ya[a], Xa.iloc[b], ya[b], d, seed)[1] / folds
    return oof, outs


QUICK = dict(iterations=400, learning_rate=0.08, early_stopping_rounds=None)


def w_topn(fit, Xa, ya, Xb, yb, Xt, seed, n=150):
    """Keep the n most important features, by a quick CatBoost on the training fold."""
    import catboost as cb
    cats = split_cats(Xa)
    m = cb.CatBoostClassifier(**{**CAT, **QUICK}, random_seed=seed, verbose=0, thread_count=THREADS, allow_writing_files=False)
    m.fit(Xa.astype({c: str for c in cats}), ya, cat_features=cats)
    keep = list(pd.Series(m.get_feature_importance(), Xa.columns).nlargest(n).index)
    return fit(Xa[keep], ya, Xb[keep], yb, Xt[keep], seed)


def _imp(Xa, ya, seed, kind="PredictionValuesChange"):
    import catboost as cb
    cats = split_cats(Xa)
    m = cb.CatBoostClassifier(**{**CAT, **QUICK}, random_seed=seed, verbose=0, thread_count=THREADS, allow_writing_files=False)
    pool = cb.Pool(Xa.astype({c: str for c in cats}), ya, cat_features=cats)
    m.fit(pool)
    return pd.Series(m.get_feature_importance(pool, type=kind), Xa.columns)


def w_lfc(fit, Xa, ya, Xb, yb, Xt, seed, n=30):
    """Keep the top n by LossFunctionChange (how much logloss each feature actually saves)."""
    keep = list(_imp(Xa, ya, seed, "LossFunctionChange").nlargest(n).index)
    return fit(Xa[keep], ya, Xb[keep], yb, Xt[keep], seed)


def w_rfe(fit, Xa, ya, Xb, yb, Xt, seed, n=30):
    """Recursive elimination: halve the feature list, refitting the ranking each time."""
    keep = list(Xa.columns)
    while len(keep) > n:
        keep = list(_imp(Xa[keep], ya, seed).nlargest(max(n, len(keep) // 2)).index)
    return fit(Xa[keep], ya, Xb[keep], yb, Xt[keep], seed)


def w_mono(fit, Xa, ya, Xb, yb, Xt, seed, n=8, **kw):
    """Force the top n features to move risk in one direction, the sign taken from the training fold."""
    from features import INTER_KEYS
    keys = [k for k in INTER_KEYS if k in Xa][:n]
    sign = {k: int(np.sign(pd.Series(Xa[k].to_numpy()).corr(pd.Series(ya), method="spearman"))) for k in keys}
    return m_cat(Xa, ya, Xb, yb, Xt, seed, monotone_constraints=sign, **kw)


def w_dropcorr(fit, Xa, ya, Xb, yb, Xt, seed, r=0.98):
    num = Xa.select_dtypes("number")
    c = np.abs(np.corrcoef(num.to_numpy().T))
    drop = {num.columns[j] for i in range(c.shape[0]) for j in range(i + 1, c.shape[0]) if c[i, j] > r}
    keep = [x for x in Xa if x not in drop]
    return fit(Xa[keep], ya, Xb[keep], yb, Xt[keep], seed)


def w_stack(fit, Xa, ya, Xb, yb, Xt, seed, base="gam"):
    """Inner-OOF predictions of a different model become one extra feature."""
    o, (b, t) = inner_oof(lambda *a: MODELS[base](*a), Xa, ya, [Xb, Xt], seed)
    add1 = lambda d, v: d.assign(stack_=logit(v))
    return fit(add1(Xa, o), ya, add1(Xb, b), yb, add1(Xt, t), seed)


def w_baseline(fit, Xa, ya, Xb, yb, Xt, seed, base="gam"):
    """Boost from another model's inner-OOF logit, so trees only learn what it misses."""
    o, (b, t) = inner_oof(lambda *a: MODELS[base](*a), Xa, ya, [Xb, Xt], seed)
    return m_cat(Xa, ya, Xb, yb, Xt, seed, baseline=(logit(o), logit(b), logit(t)))


def w_dropnoisy(fit, Xa, ya, Xb, yb, Xt, seed, q=0.02):
    """Drop the training rows the model finds most surprising (label-noise cleaning)."""
    o, _ = inner_oof(lambda *a: m_cat(*a, **QUICK), Xa, ya, [], seed)
    loss = -(ya * np.log(np.clip(o, 1e-6, 1)) + (1 - ya) * np.log(np.clip(1 - o, 1e-6, 1)))
    keep = loss < np.quantile(loss, 1 - q)
    return fit(Xa[keep], ya[keep], Xb, yb, Xt, seed)


def w_pseudo(fit, Xa, ya, Xb, yb, Xt, seed, conf=0.02):
    """Pseudo-labels: add the test rows the first model is most sure about. tx_: uses test rows."""
    _, t = fit(Xa, ya, Xb, yb, Xt, seed)
    pick = (t < conf) | (t > 1 - conf)
    Xp = pd.concat([Xa, Xt[pick]])
    return fit(Xp, np.r_[ya, (t[pick] > 0.5).astype(int)], Xb, yb, Xt, seed)


def w_jitter(fit, Xa, ya, Xb, yb, Xt, seed, sd=0.02):
    """Double the training rows with multiplicative noise on numeric columns."""
    r = np.random.default_rng(seed)
    num = Xa.select_dtypes("number").columns
    Xn = Xa.copy()
    Xn[num] = Xa[num].to_numpy() * (1 + r.normal(0, sd, (len(Xa), len(num))))
    return fit(pd.concat([Xa, Xn]), np.r_[ya, ya], Xb, yb, Xt, seed)


def w_seg(fit, Xa, ya, Xb, yb, Xt, seed, by="earning_pattern"):
    """Separate model per category value."""
    pb, pt = np.zeros(len(Xb)), np.zeros(len(Xt))
    for v in Xa[by].cat.categories:
        a, b, t = (Xa[by] == v).to_numpy(), (Xb[by] == v).to_numpy(), (Xt[by] == v).to_numpy()
        keep = [c for c in Xa if c != by]
        pb[b], pt[t] = fit(Xa.loc[a, keep], ya[a], Xb.loc[b, keep], yb[b], Xt.loc[t, keep], seed)
    return pb, pt


def w_featbag(fit, Xa, ya, Xb, yb, Xt, seed, frac=0.6, n=5):
    """Average models on random feature subsets."""
    r = np.random.default_rng(seed)
    ps = []
    for k in range(n):
        keep = list(r.choice(Xa.columns, int(len(Xa.columns) * frac), replace=False))
        ps.append(fit(Xa[keep], ya, Xb[keep], yb, Xt[keep], seed + k))
    return np.mean([p[0] for p in ps], 0), np.mean([p[1] for p in ps], 0)


def w_te(fit, Xa, ya, Xb, yb, Xt, seed, smooth=50):
    """Out-of-fold target encoding of categoricals (for LightGBM/XGBoost, which lack CatBoost's own)."""
    from sklearn.model_selection import StratifiedKFold
    Xa, Xb, Xt = Xa.copy(), Xb.copy(), Xt.copy()
    prior = ya.mean()
    def enc(fit_c, fit_y, c):
        g = pd.Series(fit_y).groupby(np.asarray(fit_c.astype(str))).agg(["sum", "count"])
        return ((g["sum"] + prior * smooth) / (g["count"] + smooth)).to_dict()
    for c in split_cats(Xa):
        v = np.full(len(Xa), prior)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xa, ya):
            v[b] = Xa[c].iloc[b].astype(str).map(enc(Xa[c].iloc[a], ya[a], c)).fillna(prior).to_numpy()
        full = enc(Xa[c], ya, c)
        Xa[f"te_{c}"] = v
        Xb[f"te_{c}"], Xt[f"te_{c}"] = (d[c].astype(str).map(full).fillna(prior).to_numpy(float) for d in (Xb, Xt))
    return fit(Xa, ya, Xb, yb, Xt, seed)


# ---------- unlabelled transforms on the whole frame. *_all also fits on the test rows
def p_unsup(X, Xt, kind="svd", k=20, use_test=False):
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import QuantileTransformer
    from sklearn.ensemble import IsolationForest
    num = X.select_dtypes("number").columns
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=10**9, random_state=0)
    fit_on = pd.concat([X[num], Xt[num]]) if use_test else X[num]
    F, A, T = qt.fit_transform(fit_on), qt.transform(X[num]), qt.transform(Xt[num])
    if kind == "svd":
        m = TruncatedSVD(k, random_state=0).fit(F); fa, ft = m.transform(A), m.transform(T)
    elif kind == "kmeans":
        m = MiniBatchKMeans(k, random_state=0, n_init=3).fit(F); fa, ft = m.transform(A), m.transform(T)
    elif kind == "iforest":
        m = IsolationForest(n_estimators=200, random_state=0, n_jobs=THREADS).fit(F)
        fa, ft = m.score_samples(A)[:, None], m.score_samples(T)[:, None]
    elif kind == "rank":  # percentile of the key columns across the whole population
        keys = [c for c in num if c.startswith("w_") and c.endswith("_lr")][:30]
        allv = pd.concat([X[keys], Xt[keys]]).rank(pct=True)
        fa, ft = allv.iloc[:len(X)].to_numpy(), allv.iloc[len(X):].to_numpy()
    names = [f"{kind}_{i}" for i in range(fa.shape[1])]
    return (pd.concat([X, pd.DataFrame(fa, X.index, names)], axis=1), pd.concat([Xt, pd.DataFrame(ft, Xt.index, names)], axis=1))


# ---------- the registry
add("parent")
# A. feature groups: leave one out of v2, then add one
for g in V2.split(","):
    add(f"f_drop_{g}", groups=",".join(x for x in V2.split(",") if x != g))
for g in "win2 wsplit rel peer stat cum runway cp arpu cross inter win3 incons zero digit".split():
    add(f"f_add_{g}", groups=f"{V2},{g}")
add("f_add_raw", raw=True)
add("f_add_allnew", groups=f"{V2},stat,cum,runway,cp,arpu,cross,inter,win3,incons,zero")
add("f_everything", groups=f"{V2},win2,wsplit,rel,peer,stat,cum,runway,cp,arpu,cross,inter,win3,incons,zero,digit", raw=True)
# B. feature selection
for n in (20, 30, 40, 50, 60, 75, 100, 150, 200):
    add(f"s_top{n}", wrap=(w_topn, dict(n=n)))
for n in (150, 300):
    add(f"s_allnew_top{n}", groups=f"{V2},stat,cum,runway,cp,arpu,cross,inter,win3,incons,zero", wrap=(w_topn, dict(n=n)))
add("s_dropcorr98", wrap=(w_dropcorr, dict(r=0.98)))
add("s_dropcorr90", wrap=(w_dropcorr, dict(r=0.90)))
# C. CatBoost settings
for k, vs in dict(depth=(3, 5, 6, 7), l2_leaf_reg=(1, 2.5, 10, 30), rsm=(0.1, 0.2, 0.5, 0.8), random_strength=(0, 0.3, 3),
                  bagging_temperature=(0, 0.5, 5), border_count=(32, 128, 1024), min_data_in_leaf=(20, 100),
                  learning_rate=(0.015,), leaf_estimation_iterations=(1, 5, 20), one_hot_max_size=(10,),
                  model_size_reg=(0, 2)).items():
    for v in vs:
        add(f"c_{k}_{v}", **{k: v})
add("c_nocats", drop_cats=True)
add("c_ordered", boosting_type="Ordered")
add("c_bernoulli", bootstrap_type="Bernoulli", subsample=0.7)
add("c_mvs", bootstrap_type="MVS")
add("c_noboot", bootstrap_type="No")
add("c_depthwise", grow_policy="Depthwise", min_data_in_leaf=20, depth=5)
add("c_lossguide8", grow_policy="Lossguide", max_leaves=8, min_data_in_leaf=20, depth=8)
add("c_lossguide16", grow_policy="Lossguide", max_leaves=16, min_data_in_leaf=50, depth=8)
add("c_gradient", leaf_estimation_method="Gradient")
add("c_cosine_off", score_function="L2")
add("c_langevin", langevin=True, diffusion_temperature=10000)
add("c_shrink", model_shrink_rate=0.01, model_shrink_mode="Constant")
add("c_focal", loss_function="Focal:focal_alpha=0.5;focal_gamma=1.0", eval_metric="Logloss")
add("c_weights_sqrt", auto_class_weights="SqrtBalanced")
add("c_nostop", early_stopping_rounds=None, iterations=1000)
# D. other tree models
for k, vs in dict(num_leaves=(3, 4, 8, 16), min_child_samples=(50, 200), max_bin=(63, 1023), path_smooth=(1, 10),
                  colsample_bytree=(0.2, 0.7), reg_lambda=(5, 30), learning_rate=(0.01,)).items():
    for v in vs:
        add(f"l_{k}_{v}", "lgb", **{k: v})
add("l_parent", "lgb")
add("l_extra", "lgb", extra_trees=True)
add("l_linear", "lgb", linear_tree=True, linear_lambda=1.0)
add("l_bynode", "lgb", feature_fraction_bynode=0.5)
add("l_goss", "lgb", boosting_type="goss", subsample=1.0, subsample_freq=0)
add("l_dart", "lgb", boosting_type="dart", n_estimators=1500, stop=None, drop_rate=0.05)
add("l_xent", "lgb", objective="cross_entropy")
add("l_te", "lgb", wrap=(w_te, {}))
add("l_allnew", "lgb", groups=f"{V2},stat,cum,runway,cp,arpu,cross,inter,win3,incons,zero")
for d in (2, 3, 5, 6):
    add(f"x_depth_{d}", "xgb", max_depth=d)
add("x_bynode", "xgb", colsample_bynode=0.5)
add("x_gamma", "xgb", gamma=1.0)
add("x_te", "xgb", wrap=(w_te, {}))
add("h_depth4", "hgb")
add("h_depth3", "hgb", max_depth=3)
add("t_et", "sk", kind="et")
add("t_et_deep", "sk", kind="et", min_samples_leaf=1, max_features=0.5)
add("t_rf", "sk", kind="rf")
# E. linear / additive / kernel / neighbour models
for kind in ("lda", "nb", "qda", "sgd", "knn", "nystroem", "poly"):
    add(f"o_{kind}", "sk", kind=kind)
add("o_knn_50", "sk", kind="knn", n_neighbors=50)
add("o_lr_top_groups", "sk", kind="lr", groups="win")
for kw in (dict(knots=3), dict(knots=8), dict(knots=8, C=0.0003), dict(top_pairs=15), dict(top_pairs=30, C=0.0005)):
    add("o_gam_" + "_".join(f"{a}{b}" for a, b in kw.items()), "gam", **kw)
add("o_gam_allnew", "gam", groups=f"{V2},stat,cum,runway,cp,arpu,win3,incons,zero")
add("o_ebm", "ebm")
add("o_ebm_int50", "ebm", interactions=50)
for kw in (dict(hidden_layer_sizes=(512, 256), alpha=0.1), dict(hidden_layer_sizes=(64, 32), alpha=1.0)):
    add("o_mlp_" + "x".join(map(str, kw["hidden_layer_sizes"])), "sk", kind="mlp", **kw)
# F. neural networks
add("n_base", "nn")
add("n_wide", "nn", hidden=(1024, 512))
add("n_deep", "nn", hidden=(256, 256, 256, 256))
add("n_small", "nn", hidden=(64, 64), drop=0.1)
add("n_drop4", "nn", drop=0.4)
add("n_wd", "nn", wd=1e-2)
add("n_lr3e4", "nn", lr=3e-4)
add("n_smooth", "nn", smooth=0.02)
add("n_mixup", "nn", mixup=0.2)
add("n_plr16", "nn", plr=16)
add("n_plr32", "nn", plr=32, hidden=(512, 256), drop=0.3)
add("n_tabm", "nn", k=16, hidden=(512, 512))
add("n_plr_tabm", "nn", plr=16, k=8, hidden=(512, 256), drop=0.3)
add("n_win", "nn", groups="win,flow")
add("n_allnew", "nn", groups=f"{V2},stat,cum,runway,cp,arpu,win3,incons,zero")
add("n_raw", "nn", raw=True)
# G. training strategies
add("g_stack_gam", wrap=(w_stack, dict(base="gam")))
add("g_stack_lgb", wrap=(w_stack, dict(base="lgb")))
add("g_baseline_gam", wrap=(w_baseline, dict(base="gam")))
for q in (0.01, 0.03):
    add(f"g_dropnoisy_{q}", wrap=(w_dropnoisy, dict(q=q)))
add("g_jitter", wrap=(w_jitter, dict(sd=0.02)))
for by in ("earning_pattern", "segment"):
    add(f"g_seg_{by}", wrap=(w_seg, dict(by=by)))
add("g_featbag", wrap=(w_featbag, dict(frac=0.6, n=5)))
add("g_folds10", folds=10)
# H. unlabelled features, fitted on train only (rule-clean)
for kind, k in (("svd", 20), ("svd", 60), ("kmeans", 20), ("iforest", 0)):
    add(f"u_{kind}{k}", pre=dict(kind=kind, k=k or 1))
# I. the same, plus everything else that reads the test rows. Rule check needed before submitting these
for kind, k in (("svd", 20), ("kmeans", 20), ("iforest", 0), ("rank", 0)):
    add(f"tx_{kind}{k}", pre=dict(kind=kind, k=k or 1, use_test=True))
add("tx_pseudo_02", wrap=(w_pseudo, dict(conf=0.02)))
add("tx_pseudo_005", wrap=(w_pseudo, dict(conf=0.005)))

# Wave 2: tune what worked in wave 1 (ordered boosting, PLR + multi-head nets)
ORD = dict(boosting_type="Ordered")
add("c2_ord_top30", wrap=(w_topn, dict(n=30)), **ORD)
add("c2_ord_top50", wrap=(w_topn, dict(n=50)), **ORD)
add("c2_ord_top75", wrap=(w_topn, dict(n=75)), **ORD)
for d in (3, 5, 6):
    add(f"c2_ord_depth{d}", depth=d, **ORD)
for k, v in dict(l2_leaf_reg=1, rsm=0.5, learning_rate=0.015, random_strength=0.3).items():
    add(f"c2_ord_{k}_{v}", **{k: v}, **ORD)
add("c2_ord_nocats", drop_cats=True, **ORD)
add("c2_ord_jitter", wrap=(w_jitter, dict(sd=0.02)), **ORD)
add("c2_ord_allnew_top150", groups=f"{V2},stat,cum,runway,cp,arpu,cross,inter,win3,incons,zero", wrap=(w_topn, dict(n=150)), **ORD)
PT = dict(plr=16, k=8, hidden=(512, 256), drop=0.3)
for name, kw in dict(plr8=dict(plr=8), plr32=dict(plr=32), k16=dict(k=16), k32=dict(k=32), drop15=dict(drop=0.15), drop45=dict(drop=0.45),
                     wd2=dict(wd=1e-2), wd5=dict(wd=1e-5), lr5e4=dict(lr=5e-4), lr2e3=dict(lr=2e-3), wide=dict(hidden=(1024, 512)),
                     small=dict(hidden=(256, 128)), deep=dict(hidden=(512, 256, 128)), one=dict(hidden=(512,)), smooth=dict(smooth=0.01),
                     mixup=dict(mixup=0.1), sig03=dict(sigma=0.03), sig03b=dict(sigma=0.3), sig1=dict(sigma=1.0), b128=dict(batch=128),
                     b1024=dict(batch=1024), pat20=dict(patience=20, epochs=100), bag8=dict(nbag=8)).items():
    add(f"n2_{name}", "nn", **{**PT, **kw})
add("n2_top100", "nn", wrap=(w_topn, dict(n=100)), **PT)
add("n2_top50", "nn", wrap=(w_topn, dict(n=50)), **PT)
add("n2_allnew", "nn", groups=f"{V2},stat,cum,runway,cp,arpu,win3,incons,zero", **PT)
add("n2_raw", "nn", raw=True, **PT)
add("n2_winflow", "nn", groups="win,flow", **PT)

# Wave 3: better selection, diversity on selected features, sequence nets, monotonicity
ALLNEW = f"{V2},stat,cum,runway,cp,arpu,cross,inter,win3,incons,zero"
T30 = (w_topn, dict(n=30))
for n in (30, 50, 75, 100):
    add(f"s3_allnew_top{n}", groups=ALLNEW, wrap=(w_topn, dict(n=n)))
for n in (20, 30, 50, 75):
    add(f"s3_lfc{n}", wrap=(w_lfc, dict(n=n)))
    add(f"s3_rfe{n}", wrap=(w_rfe, dict(n=n)))
add("s3_allnew_lfc50", groups=ALLNEW, wrap=(w_lfc, dict(n=50)))
add("s3_allnew_rfe50", groups=ALLNEW, wrap=(w_rfe, dict(n=50)))
for k, vs in dict(rsm=(0.5, 0.8, 1.0), depth=(3, 5, 6), l2_leaf_reg=(1, 15), learning_rate=(0.015,)).items():
    for v in vs:
        add(f"c3_top30_{k}_{v}", wrap=T30, **{k: v})
add("d3_lgb_top30", "lgb", wrap=T30)
add("d3_lgb_top30_nl8", "lgb", wrap=T30, num_leaves=8, colsample_bytree=0.7)
add("d3_xgb_top30", "xgb", wrap=T30, max_depth=3)
add("d3_hgb_top30", "hgb", wrap=T30, max_features=0.7)
add("d3_ebm_top30", "ebm", wrap=T30)
add("d3_gam_top30", "gam", wrap=T30, C=0.01)
add("d3_gam_top75", "gam", wrap=(w_topn, dict(n=75)), C=0.003)
add("d3_rf_top30", "sk", kind="rf", wrap=T30, n_estimators=300, max_features=0.4)
for kw in (dict(kind="gru"), dict(kind="gru", size=128), dict(kind="cnn"), dict(kind="gru", drop=0.4)):
    add("q3_" + "_".join(str(v) for v in kw.values()), "seq", raw=True, groups=V2, **kw)
add("q3_gru_rawonly", "seq", raw=True, groups="")
add("c3_mono8", wrap=(w_mono, {}))
add("c3_mono4", wrap=(w_mono, dict(n=4)))

# Wave 4: non-tree models gain most from selection, so find their best feature count and settings
for n in (15, 20, 25, 30, 40, 75):
    add(f"n4_top{n}", "nn", wrap=(w_topn, dict(n=n)), **PT)
for n in (20, 30, 50):
    add(f"n4_rfe{n}", "nn", wrap=(w_rfe, dict(n=n)), **PT)
T = (w_topn, dict(n=30))
for name, kw in dict(small=dict(hidden=(256, 128)), wide=dict(hidden=(1024, 512)), drop1=dict(drop=0.1), drop5=dict(drop=0.5), plr32=dict(plr=32),
                     plr8=dict(plr=8), sig03=dict(sigma=0.03), sig3=dict(sigma=0.3), k32=dict(k=32), lr5e4=dict(lr=5e-4), wd2=dict(wd=1e-2), mixup=dict(mixup=0.1)).items():
    add(f"n4_t30_{name}", "nn", wrap=T, **{**PT, **kw})
for n in (10, 15, 20, 25, 40, 50, 75, 100):
    add(f"e4_top{n}", "ebm", wrap=(w_topn, dict(n=n)))
for n in (20, 30, 50):
    add(f"e4_rfe{n}", "ebm", wrap=(w_rfe, dict(n=n)))
for name, kw in dict(int0=dict(interactions=0), int50=dict(interactions=50), int100=dict(interactions=100), lr005=dict(learning_rate=0.005, max_rounds=6000),
                     bags8=dict(outer_bags=8), leaves2=dict(max_leaves=2), leaves5=dict(max_leaves=5), minleaf10=dict(min_samples_leaf=10), bins64=dict(max_bins=64)).items():
    add(f"e4_t30_{name}", "ebm", wrap=T, **kw)


def run_one(name, seed, threads):
    global THREADS
    THREADS = threads
    os.environ["OMP_NUM_THREADS"] = str(threads)
    e, t0 = E[name], time.time()
    params = dict(e["params"])
    folds = params.pop("folds", 5)
    try:
        X, Xt, y, ids = load([g for g in e["groups"].split(",") if g], raw=e["raw"])
        if e["pre"]:
            X, Xt = p_unsup(X, Xt, **e["pre"])
        fit = lambda a, ya, b, yb, t, s: MODELS[e["model"]](a, ya, b, yb, t, s, **params)
        if e["wrap"]:
            w, kw = e["wrap"]
            inner = fit
            fit = lambda a, ya, b, yb, t, s: w(inner, a, ya, b, yb, t, s, **kw)
        run = f"x_{name}_s{seed}"
        run_cv(fit, run, X, Xt, y, ids, seed=seed, folds=folds)
        oof = np.load(f"submissions/{run}_oof.npy")
        ll, auc = log_loss(y, oof), roc_auc_score(y, oof)
        row = [name, seed, f"{score(ll, auc):.5f}", f"{ll:.5f}", f"{auc:.5f}", X.shape[1], folds, int(time.time() - t0), ""]
    except Exception as ex:
        traceback.print_exc()
        row = [name, seed, "", "", "", "", folds, int(time.time() - t0), repr(ex)[:150]]
    with open(OUT, "a", newline="") as f:
        csv.writer(f).writerow(row)
    print(row, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("which", nargs="+", help="name prefixes, or 'all'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    names = [n for n in E if "all" in a.which or any(n.startswith(w) for w in a.which)]
    if a.list:
        print(len(names), names)
        sys.exit()
    if not os.path.exists(OUT):
        with open(OUT, "w", newline="") as f:
            csv.writer(f).writerow("name seed score logloss auc n_feats folds secs error".split())
    done = {(r["name"], int(r["seed"])) for r in csv.DictReader(open(OUT)) if r["score"]}
    todo = [n for n in names if (n, a.seed) not in done]
    print(f"{len(todo)} to run of {len(names)}", flush=True)
    # A fresh process per experiment: forked workers that reuse OpenMP after torch/LightGBM deadlocked at 0% CPU.
    with ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as ex:
        list(ex.map(run_one, todo, [a.seed] * len(todo), [a.threads] * len(todo)))
