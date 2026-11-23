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
         smooth=0.0, mixup=0.0, nbag=3, patience=8, sigma=0.1, arch="mlp", layers=3, auc_w=0.0):
    """arch: mlp, res (residual blocks), dcn (DCN-v2 cross layers + deep), ft (FT-Transformer, needs plr = token size).
    Torch MLP on quantile-normal inputs. plr>0: periodic numeric embeddings of that size (PLR). k>1: k parallel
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
            s.cat = None
            if arch == "ft":
                if A.shape[1] > n:
                    s.cat = nn.Linear(A.shape[1] - n, plr)
                s.cls = nn.Parameter(torch.randn(1, 1, plr) * 0.1)
                s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(plr, 4, plr * 2, drop, batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
                s.head = nn.Linear(plr, k)
                return
            if arch == "dcn":
                s.cross = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
            if arch == "res":
                h = hidden[0]
                s.inp = nn.Linear(d, h)
                s.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, h), nn.Dropout(drop)) for _ in range(layers))
                s.head = nn.Linear(h, k)
                return
            w, seq = d, []
            for h in hidden:
                seq += [nn.Linear(w, h), nn.ReLU(), nn.Dropout(drop)]
                w = h
            s.body = nn.Sequential(*seq)
            s.head = nn.Linear(w + d if arch == "dcn" else w, k)

        def forward(s, x):
            if plr:
                a = 2 * torch.pi * x[:, :n, None] * s.freq
                e = torch.relu(s.proj(torch.cat([a.sin(), a.cos()], -1)))
                if arch == "ft":
                    toks = [s.cls.expand(len(x), -1, -1), e] + ([s.cat(x[:, n:])[:, None]] if s.cat is not None else [])
                    return s.head(s.enc(torch.cat(toks, 1))[:, 0])
                x = torch.cat([e.flatten(1), x[:, n:]], 1)
            if arch == "res":
                h = s.inp(x)
                for b in s.blocks:
                    h = h + b(h)
                return s.head(h)
            if arch == "dcn":
                c = x
                for l in s.cross:
                    c = x * l(c) + c
                return s.head(torch.cat([c, s.body(x)], 1))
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
                out = net(x)
                loss = nn.functional.binary_cross_entropy_with_logits(out, t[:, None].expand(-1, k))
                if auc_w and 0 < t.sum() < len(t):  # soft pairwise AUC: every positive against every negative in the batch
                    m_ = out.mean(1)
                    loss = loss + auc_w * torch.relu(1 - (m_[t > .5][:, None] - m_[t <= .5][None])).mean()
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


def w_topn(fit, Xa, ya, Xb, yb, Xt, seed, n=150, force=""):
    """Keep the n most important features, by a quick CatBoost on the training fold. force: column prefix always kept."""
    import catboost as cb
    cats = split_cats(Xa)
    m = cb.CatBoostClassifier(**{**CAT, **QUICK}, random_seed=seed, verbose=0, thread_count=THREADS, allow_writing_files=False)
    m.fit(Xa.astype({c: str for c in cats}), ya, cat_features=cats)
    keep = list(pd.Series(m.get_feature_importance(), Xa.columns).nlargest(n).index)
    keep += [c for c in Xa.columns if force and c.startswith(force) and c not in keep]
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


def w_rfe(fit, Xa, ya, Xb, yb, Xt, seed, n=30, kind="PredictionValuesChange"):
    """Recursive elimination: halve the feature list, refitting the ranking each time."""
    keep = list(Xa.columns)
    while len(keep) > n:
        keep = list(_imp(Xa[keep], ya, seed, kind).nlargest(max(n, len(keep) // 2)).index)
    return fit(Xa[keep], ya, Xb[keep], yb, Xt[keep], seed)


def m_dist(Xa, ya, Xb, yb, Xt, seed, teacher="cat", alpha=0.5, student="nn", tkw=None, rfe=0, trans=False, **params):
    """Distillation: train the student on alpha*label + (1-alpha)*teacher's inner-out-of-fold prediction (training rows only).
    teacher "ens" averages CatBoost and the PLR net. rfe>0: the teacher sees all columns, the student only the RFE top rfe."""
    from sklearn.model_selection import StratifiedKFold
    def teach(*a):
        if teacher == "ens":
            return (m_cat(*a)[0] + m_nn(*a, **PT)[0]) / 2
        return MODELS[teacher](*a, **(tkw or {}))[0]
    soft = np.zeros(len(Xa))
    for a, b in StratifiedKFold(4, shuffle=True, random_state=seed + 1).split(Xa, ya):
        soft[b] = teach(Xa.iloc[a], ya[a], Xa.iloc[b], ya[b], Xa.iloc[b], seed)
    t = alpha * ya + (1 - alpha) * soft
    if rfe:
        keep = list(Xa.columns)
        while len(keep) > rfe:
            keep = list(_imp(Xa[keep], ya, seed).nlargest(max(rfe, len(keep) // 2)).index)
        Xa, Xb, Xt = Xa[keep], Xb[keep], Xt[keep]
    if trans:  # also fit the unlabelled validation and test rows, on the teacher's prediction alone (uses test features)
        sb, st = MODELS[teacher](Xa, ya, Xb, yb, Xt, seed, **(tkw or {}))
        Xa_, t = pd.concat([Xa, Xb, Xt]), np.r_[t, sb, st]
        return MODELS[student](Xa_, t, Xb, yb, Xt, seed, **params)
    if student == "cat":
        params = {"loss_function": "CrossEntropy", **params}
    return MODELS[student](Xa, t, Xb, yb, Xt, seed, **params)


MODELS["dist"] = m_dist


def w_perm(fit, Xa, ya, Xb, yb, Xt, seed, n=20, pre=60, **kw):
    """Select by the net's own permutation importance on a 20% holdout, after a CatBoost cut to `pre` candidates."""
    from sklearn.model_selection import train_test_split
    keep = list(Xa.columns)
    while len(keep) > pre:
        keep = list(_imp(Xa[keep], ya, seed).nlargest(max(pre, len(keep) // 2)).index)
    ia, ih = train_test_split(np.arange(len(Xa)), test_size=0.2, stratify=ya, random_state=seed)
    H, rng = Xa.iloc[ih][keep], np.random.default_rng(seed)
    perm = pd.concat([H] + [H.assign(**{c: rng.permutation(H[c].to_numpy())}).astype(H.dtypes) for c in keep])
    _, p = m_nn(Xa.iloc[ia][keep], ya[ia], H, ya[ih], perm, seed, **{**PT, "nbag": 1, **kw})
    p = np.clip(p, 1e-6, 1 - 1e-6).reshape(len(keep) + 1, len(ih))
    imp = pd.Series([log_loss(ya[ih], q) - log_loss(ya[ih], p[0]) for q in p[1:]], keep)
    top = list(imp.nlargest(n).index)
    return fit(Xa[top], ya, Xb[top], yb, Xt[top], seed)


def w_rfebag(fit, Xa, ya, Xb, yb, Xt, seed, n=20, bags=5, frac=0.7):
    """Each member gets its own RFE on a random 70% of the training fold, so members see different feature sets."""
    pb, pt = 0, 0
    for i in range(bags):
        idx = np.random.default_rng(seed + i).choice(len(Xa), int(frac * len(Xa)), replace=False)
        keep = list(Xa.columns)
        while len(keep) > n:
            keep = list(_imp(Xa.iloc[idx][keep], ya[idx], seed + i).nlargest(max(n, len(keep) // 2)).index)
        b, t = fit(Xa[keep], ya, Xb[keep], yb, Xt[keep], seed + i)
        pb, pt = pb + b / bags, pt + t / bags
    return pb, pt


def w_segrfe(fit, Xa, ya, Xb, yb, Xt, seed, n=12, col="segment"):
    """RFE separately on each segment's rows, then fit on the union, so a small hard segment gets its own features in."""
    keep = {col}
    for v in Xa[col].unique():
        i = (Xa[col] == v).to_numpy()
        k = list(Xa.columns)
        while len(k) > n:
            k = list(_imp(Xa.loc[i, k], ya[i], seed).nlargest(max(n, len(k) // 2)).index)
        keep |= set(k)
    keep = [c for c in Xa if c in keep]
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


def w_index(fit, Xa, ya, Xb, yb, Xt, seed, C=0.05):
    """One linear stress index from the scale-free contrasts (inner-OOF logistic regression), added as a feature."""
    cols = [c for c in Xa if c.startswith(("d_sym_", "d_slr_", "d_h_")) or c.endswith("_lr")]
    lr = lambda a, ya_, b, yb_, t, s: m_sk(a[cols], ya_, b[cols], yb_, t[cols], s, kind="lr", C=C)
    o, (b, t) = inner_oof(lr, Xa, ya, [Xb, Xt], seed)
    add1 = lambda d, v: d.assign(stress_index=logit(v))
    return fit(add1(Xa, o), ya, add1(Xb, b), yb, add1(Xt, t), seed)


def w_shapint(fit, Xa, ya, Xb, yb, Xt, seed, n=30):
    """Teacher-guided interactions: products of the feature pairs a quick CatBoost on the training fold says interact most."""
    import catboost as cb
    cats = split_cats(Xa)
    m = cb.CatBoostClassifier(**{**CAT, **QUICK}, random_seed=seed, verbose=0, thread_count=THREADS, allow_writing_files=False)
    pool = cb.Pool(Xa.astype({c: str for c in cats}), ya, cat_features=cats)
    m.fit(pool)
    ii = m.get_feature_importance(pool, type="Interaction")
    pairs = [(Xa.columns[int(i)], Xa.columns[int(j)]) for i, j, _ in ii if Xa.columns[int(i)] not in cats and Xa.columns[int(j)] not in cats][:n]
    ranks = {c: np.sort(Xa[c].to_numpy(float)) for p in pairs for c in p}
    r = lambda d, c: np.searchsorted(ranks[c], d[c].to_numpy(float)) / len(Xa) - .5
    mk = lambda d: d.assign(**{f"ix_{a}__{b}": r(d, a) * r(d, b) for a, b in pairs})
    return fit(mk(Xa), ya, mk(Xb), yb, mk(Xt), seed)


def w_segres(fit, Xa, ya, Xb, yb, Xt, seed, col="segment", iters=300, depth=3):
    """Shared model, then a small per-segment correction boosted from its inner-OOF logit, so a segment borrows from all rows."""
    o, (b, t) = inner_oof(fit, Xa, ya, [Xb, Xt], seed)
    pb, pt = np.array(b), np.array(t)
    for s in Xa[col].cat.categories:
        ia, ib, it = (d[col].to_numpy() == s for d in (Xa, Xb, Xt))
        pb_s, pt_s = m_cat(Xa[ia], ya[ia], Xb[ib], yb[ib], Xt[it], seed, baseline=(logit(o[ia]), logit(b[ib]), logit(t[it])),
                           iterations=iters, depth=depth, learning_rate=0.02, early_stopping_rounds=None, drop_cats=True)
        pb[ib], pt[it] = pb_s, pt_s
    return pb, pt


def w_ded(fit, Xa, ya, Xb, yb, Xt, seed, n=20, r=0.98, force=("segment", "arpu", "bal_mean", "d_bal_cv")):
    """RFE after removing rank clones, then force the columns selection tends to drop back in."""
    num = Xa.select_dtypes("number")
    c = np.abs(np.corrcoef(num.rank().to_numpy().T))
    drop = {num.columns[j] for i in range(c.shape[0]) for j in range(i + 1, c.shape[0]) if c[i, j] > r and num.columns[j] not in force}
    keep = [x for x in Xa if x not in drop]
    while len(keep) > n:
        keep = list(_imp(Xa[keep], ya, seed).nlargest(max(n, len(keep) // 2)).index)
    keep += [f for f in force if f in Xa and f not in keep]
    return fit(Xa[keep], ya, Xb[keep], yb, Xt[keep], seed)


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
    elif kind == "dae":  # denoising autoencoder trained on all supplied rows without labels; bottleneck = new features
        import torch
        from torch import nn
        torch.set_num_threads(THREADS)
        torch.manual_seed(0)
        F_ = torch.tensor(np.clip(F, -4, 4), dtype=torch.float32)
        d = F_.shape[1]
        enc, dec = nn.Sequential(nn.Linear(d, 512), nn.ReLU(), nn.Linear(512, k)), nn.Sequential(nn.ReLU(), nn.Linear(k, 512), nn.ReLU(), nn.Linear(512, d))
        opt = torch.optim.AdamW([*enc.parameters(), *dec.parameters()], 1e-3, weight_decay=1e-5)
        for ep in range(40):
            for ix in torch.randperm(len(F_)).split(512):
                x = F_[ix]
                mask = torch.rand_like(x) < 0.25
                noisy = torch.where(mask, x[torch.randperm(len(x))], x)  # swap noise: masked cells take another row's value
                loss = nn.functional.mse_loss(dec(enc(noisy)), x)
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            fa, ft = enc(torch.tensor(np.clip(A, -4, 4), dtype=torch.float32)).numpy(), enc(torch.tensor(np.clip(T, -4, 4), dtype=torch.float32)).numpy()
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


# Wave 5: the net on RFE-selected features now matches CatBoost, so push on selection and architecture there
R = lambda n=20, **kw: (w_rfe, dict(n=n, **kw))
for n in (10, 12, 15, 17, 25):
    add(f"n5_rfe{n}", "nn", wrap=R(n), **PT)
add("n5_lfc20", "nn", wrap=R(20, kind="LossFunctionChange"), **PT)
add("n5_lfc30", "nn", wrap=R(30, kind="LossFunctionChange"), **PT)
add("n5_allnew_rfe20", "nn", groups=ALLNEW, wrap=R(), **PT)
add("n5_allnew_rfe30", "nn", groups=ALLNEW, wrap=R(30), **PT)
add("n5_v1_rfe20", "nn", groups="trend,flow,win", wrap=R(), **PT)
add("n5_raw_rfe20", "nn", raw=True, wrap=R(), **PT)
for name, kw in dict(small=dict(hidden=(256, 128)), tiny=dict(hidden=(128, 64)), deep=dict(hidden=(256, 256, 256)), wide=dict(hidden=(1024, 512)),
                     drop1=dict(drop=0.1), drop5=dict(drop=0.5), plr32=dict(plr=32), plr64=dict(plr=64), k32=dict(k=32), lr5e4=dict(lr=5e-4), lr2e3=dict(lr=2e-3),
                     wd2=dict(wd=1e-2), smooth=dict(smooth=0.02), batch128=dict(batch=128), batch512=dict(batch=512), bag8=dict(nbag=8),
                     combo=dict(hidden=(256, 128), plr=32, drop=0.4)).items():
    add(f"n5_r20_{name}", "nn", wrap=R(), **{**PT, **kw})
for name, kw in dict(ord=ORD, plain={}).items():
    add(f"c5_{name}_rfe20", wrap=R(), **kw)
    add(f"c5_{name}_lfc30", wrap=R(30, kind="LossFunctionChange"), **kw)
add("l5_rfe30", "lgb", wrap=R(30))
add("e5_lfc30", "ebm", wrap=R(30, kind="LossFunctionChange"))
add("d5_gam_rfe20", "gam", wrap=R(), C=0.03)
add("d5_gam_rfe30", "gam", wrap=R(30), C=0.01)
add("d5_poly_rfe20", "sk", kind="poly", wrap=R(), k=20, C=0.01)
add("d5_nystroem_rfe20", "sk", kind="nystroem", wrap=R(), k=1500, gamma=0.03, C=1.0)
add("d5_knn_rfe20", "sk", kind="knn", wrap=R(), n_neighbors=200)
add("d5_qda_rfe20", "sk", kind="qda", wrap=R())
add("d5_et_rfe20", "sk", kind="et", wrap=R(), max_features=0.5, n_estimators=400)


# Wave 6: the selected features hold no new signal, so try models that combine them differently
FT = dict(arch="ft", plr=48, k=1, drop=0.1, lr=5e-4, wd=1e-4, nbag=2, epochs=40, patience=6)
for name, kw in dict(base={}, l2=dict(layers=2), l4=dict(layers=4), d96=dict(plr=96), drop2=dict(drop=0.2)).items():
    add(f"a6_ft_{name}", "nn", wrap=R(), **{**FT, **kw})
add("a6_ft_top40", "nn", wrap=R(40), **FT)
for name, kw in dict(base={}, l2=dict(layers=2), l5=dict(layers=5)).items():
    add(f"a6_dcn_{name}", "nn", wrap=R(), **{**PT, "arch": "dcn", **kw})
for name, kw in dict(base={}, l5=dict(layers=5), w256=dict(hidden=(256,))).items():
    add(f"a6_res_{name}", "nn", wrap=R(), **{**PT, "arch": "res", "layers": 3, **kw})
for a in (0.3, 0.5, 0.7):
    add(f"k6_nn_a{a}", "dist", wrap=R(), teacher="cat", alpha=a, **PT)
add("k6_nn_nnteach", "dist", wrap=R(), teacher="nn", alpha=0.5, **PT)
add("k6_cat_nnteach", "dist", wrap=R(), teacher="nn", alpha=0.5, student="cat")
add("p6_perm20", "nn", wrap=(w_perm, dict(n=20)), **PT)
add("p6_perm30", "nn", wrap=(w_perm, dict(n=30)), **PT)
add("p6_perm15", "nn", wrap=(w_perm, dict(n=15)), **PT)
add("p6_rfebag20", "nn", wrap=(w_rfebag, dict(n=20)), **{**PT, "nbag": 1})
add("p6_rfebag30", "nn", wrap=(w_rfebag, dict(n=30)), **{**PT, "nbag": 1})
add("p6_rfebag_cat", wrap=(w_rfebag, dict(n=30, bags=5)), **ORD)
for name, kw in dict(d3=dict(depth=3), d5=dict(depth=5), d6=dict(depth=6), rsm5=dict(rsm=0.5), rsm8=dict(rsm=0.8), rsm1=dict(rsm=1.0), l1=dict(l2_leaf_reg=1), l15=dict(l2_leaf_reg=15), lr015=dict(learning_rate=0.015)).items():
    add(f"c6_ord_{name}", wrap=R(), **{**ORD, **kw})


# Wave 7: distillation is the first idea to clearly beat the plateau, so map it
for a in (0.0, 0.1, 0.2):
    add(f"k7_a{a}", "dist", wrap=R(), alpha=a, **PT)
for n in (30, 50, 100):
    add(f"k7_r{n}_a0.3", "dist", wrap=R(n), alpha=0.3, **PT)
add("k7_all_a0.3", "dist", alpha=0.3, **PT)
for a in (0.2, 0.3, 0.5):
    add(f"k7_full_a{a}", "dist", rfe=20, alpha=a, **PT)
add("k7_ord_a0.3", "dist", wrap=R(), alpha=0.3, tkw=ORD, **PT)
add("k7_nnpt_a0.3", "dist", wrap=R(), teacher="nn", tkw=PT, alpha=0.3, **PT)
add("k7_ens_a0.3", "dist", wrap=R(), teacher="ens", alpha=0.3, **PT)
add("k7_bag8_a0.3", "dist", wrap=R(), alpha=0.3, **{**PT, "nbag": 8})
add("k7_cat_a0.3", "dist", wrap=R(), alpha=0.3, student="cat")
add("k7_cat_all_a0.3", "dist", alpha=0.3, student="cat")
add("k7_ft_a0.3", "dist", wrap=R(), alpha=0.3, **FT)
add("k7_dcn_a0.3", "dist", wrap=R(), alpha=0.3, **{**PT, "arch": "dcn"})
add("k7_drop1_a0.3", "dist", wrap=R(), alpha=0.3, **{**PT, "drop": 0.1})
add("k7_lr5e4_a0.3", "dist", wrap=R(), alpha=0.3, **{**PT, "lr": 5e-4})


# Wave 8: look for new signal with the distilled net, the strongest single model, instead of CatBoost
D = dict(alpha=0.3, **PT)
for g in "shape stat cum runway cp arpu cross inter win3 incons zero win2 wsplit rel peer".split():
    add(f"k8_{g}_r30", "dist", groups=f"{V2},{g}", wrap=R(30), **D)
add("k8_shape_r20", "dist", groups=f"{V2},shape", wrap=R(20), **D)
add("k8_raw_r30", "dist", raw=True, wrap=R(30), **D)
for n in (8, 12, 16):
    add(f"k8_segrfe{n}", "dist", wrap=(w_segrfe, dict(n=n)), **D)


# Wave 9: the m61 members on 10 folds, so each model trains on 90% of the rows instead of 80%
M61 = "c2_ord_rsm_0.5 c2_ord_allnew_top150 a6_ft_l2 n5_r20_plr64 n2_k32 e4_t30_lr005".split()
for n in M61:
    E[f"t9_{n}"] = {**E[n], "params": {**E[n]["params"], "folds": 10}}


# Wave 10: the three strategy reports. z = screens against `parent` or a member; y = the six m61 members with the zero-aware features
G = f"{V2},dgp"
add("z_dgp", groups=G)
add("z_pil", groups=f"{G},pil")
add("z_cpx", groups=f"{G},cpx")
add("z_seg", groups=f"{G},seg")
add("z_all", groups=f"{G},pil,cpx,seg")
add("z_index", groups=G, wrap=(w_index, {}))
add("z_shapint", groups=G, wrap=(w_shapint, dict(n=30)))
add("z_segres", groups=G, wrap=(w_segres, {}))
add("z_dae32", groups=G, pre=dict(kind="dae", k=32, use_test=True))
add("z_ord_dgp", groups=G, rsm=0.5, **ORD)
add("z_nn_auc.1", "nn", groups=G, wrap=R(), auc_w=0.1, **PT)
add("z_nn_auc.3", "nn", groups=G, wrap=R(), auc_w=0.3, **PT)
add("z_nn_ded", "nn", groups=G, wrap=(w_ded, {}), **PT)
add("z_nn_ded30", "nn", groups=G, wrap=(w_ded, dict(n=30)), **PT)
add("z_nn_dae", "nn", groups=G, wrap=R(), pre=dict(kind="dae", k=32, use_test=True), **PT)
add("z_ord_ded30", groups=G, wrap=(w_ded, dict(n=29)), **{**ORD, "rsm": 0.5})
add("z_dist", "dist", groups=G, wrap=R(), alpha=0.3, **PT)
add("k11_trans_nn", "dist", groups=G, wrap=R(), alpha=0.3, trans=True, **PT)
add("k11_trans_ord", "dist", groups=G, wrap=R(), alpha=0.3, trans=True, tkw=ORD, **PT)
add("k11_trans_ft", "dist", groups=G, wrap=R(), alpha=0.3, trans=True, **FT)
for n in M61:
    E[f"y_{n}"] = {**E[n], "groups": E[n]["groups"] + ",dgp"}


# Wave 11: zero-aware features lifted the EBM most of all, so map that family
EB = dict(learning_rate=0.005, max_rounds=6000)
TN = lambda n: (w_topn, dict(n=n))
for n in (15, 20, 40, 60, 80, 120):
    add(f"w_ebm_t{n}", "ebm", groups=G, wrap=TN(n), **EB)
for i in (0, 10, 40, 80):
    add(f"w_ebm_i{i}", "ebm", groups=G, wrap=TN(30), interactions=i, **EB)
add("w_ebm_bag8", "ebm", groups=G, wrap=TN(30), outer_bags=8, **EB)
add("w_ebm_bag16", "ebm", groups=G, wrap=TN(30), outer_bags=16, **EB)
add("w_ebm_lr002", "ebm", groups=G, wrap=TN(30), learning_rate=0.002, max_rounds=10000)
for x in ("pil", "seg", "cpx", "pil,cpx,seg"):
    add(f"w_ebm_{x.replace(',', '')}", "ebm", groups=f"{G},{x}", wrap=TN(30), **EB)
add("w_ebm_allnew", "ebm", groups=f"{ALLNEW},dgp", wrap=TN(30), **EB)
add("w_ebm_allnew60", "ebm", groups=f"{ALLNEW},dgp", wrap=TN(60), **EB)
add("w_cat_on_ebm", groups=G, wrap=(w_baseline, dict(base="ebm")))
add("w_stack_ebm", groups=G, wrap=(w_stack, dict(base="ebm")))
add("w_nn_ebmteach", "dist", groups=G, wrap=TN(30), teacher="ebm", tkw=EB, alpha=0.3, **PT)
add("w_nn_t30", "nn", groups=G, wrap=TN(30), **PT)
add("w_ft_t30", "nn", groups=G, wrap=TN(30), **FT)


def w_ebmsel(fit, Xa, ya, Xb, yb, Xt, seed, n=30, start=100, bags=2, r=0.0):
    """Keep the n features an additive EBM rates highest, halving down from CatBoost's top `start`.
    r>0: first drop any feature whose Spearman correlation with a more important one exceeds r."""
    from interpret.glassbox import ExplainableBoostingClassifier as EBM
    keep = list(_imp(Xa, ya, seed).nlargest(start).index)
    if r:
        num = [c for c in keep if c not in split_cats(Xa)]
        cc = Xa[num].rank().corr().abs()
        out = set()
        for i, c in enumerate(num):
            if c not in out:
                out |= {d for d in num[i + 1:] if cc.loc[c, d] > r}
        keep = [c for c in keep if c not in out]
    while len(keep) > n:
        m = EBM(interactions=0, learning_rate=0.03, max_rounds=800, outer_bags=bags, inner_bags=0, n_jobs=THREADS, random_state=seed).fit(Xa[keep], ya)
        keep = list(pd.Series(m.term_importances(), keep).nlargest(max(n, len(keep) // 2)).index)
    return fit(Xa[keep], ya, Xb[keep], yb, Xt[keep], seed)


# Wave 12: EBM-native selection and the EBM settings never tuned so far.
for n in (20, 25, 30, 35, 40):
    add(f"v_sel{n}", "ebm", groups=G, wrap=(w_ebmsel, dict(n=n)), interactions=10, **EB)
add("v_sel30_all", "ebm", groups=G, wrap=(w_ebmsel, dict(n=30, start=298)), interactions=10, **EB)
add("v_sel30_new", "ebm", groups=f"{G},pil,cpx,seg", wrap=(w_ebmsel, dict(n=30, start=150)), interactions=10, **EB)
for k, kw in dict(bin64=dict(max_bins=64), bin512=dict(max_bins=512), bin2048=dict(max_bins=2048), leaf10=dict(min_samples_leaf=10), leaf50=dict(min_samples_leaf=50),
                  lv2=dict(max_leaves=2), lv4=dict(max_leaves=4), smooth0=dict(smoothing_rounds=0), smooth500=dict(smoothing_rounds=500), hess=dict(min_hessian=0.001), ibin16=dict(max_interaction_bins=16), ibin64=dict(max_interaction_bins=64)).items():
    add(f"v_{k}", "ebm", groups=G, wrap=TN(30), interactions=10, **EB, **kw)

# Wave 13: nets taught by an EBM.
TK = {**EB, "interactions": 10}
D = lambda **kw: {**dict(teacher="ebm", tkw=TK, alpha=0.3), **PT, **kw}
for a in (0.0, 0.1, 0.5, 0.7):
    add(f"u_a{a}", "dist", groups=G, wrap=TN(30), **D(alpha=a))
add("u_i10", "dist", groups=G, wrap=TN(30), **D())
add("u_seg", "dist", groups=f"{G},seg", wrap=TN(30), **D())
add("u_t20", "dist", groups=G, wrap=TN(20), **D())
add("u_t40", "dist", groups=G, wrap=TN(40), **D())
add("u_plr64", "dist", groups=G, wrap=TN(30), **D(plr=64))
add("u_k32", "dist", groups=G, wrap=TN(30), **D(k=32))
add("u_nb6", "dist", groups=G, wrap=TN(30), **D(nbag=6))
add("u_ft", "dist", groups=G, wrap=TN(30), teacher="ebm", tkw=TK, alpha=0.3, **FT)
add("u_cat", "dist", groups=G, wrap=TN(30), teacher="ebm", tkw=TK, alpha=0.3, student="cat")
add("u_trans", "dist", groups=G, wrap=TN(30), trans=True, **D())

# Wave 14: remove near-duplicates before EBM selection, so clones of the balance signal stop crowding out other channels.
for r in (0.99, 0.95, 0.9):
    for n in (15, 20, 25, 30):
        add(f"t_r{r}_n{n}", "ebm", groups=G, wrap=(w_ebmsel, dict(n=n, r=r)), interactions=10, **EB)

# Wave 15: taught nets on the EBM-selected features.
SEL = (w_ebmsel, dict(n=30))
add("s_sel", "dist", groups=G, wrap=SEL, **D())
add("s_segsel", "dist", groups=f"{G},seg", wrap=SEL, **D())
add("s_segsel_a1", "dist", groups=f"{G},seg", wrap=SEL, **D(alpha=0.1))
add("s_ebm_segsel", "ebm", groups=f"{G},seg", wrap=SEL, interactions=10, **EB)

# Wave 16: stronger teachers and combined student settings.
MODELS["ebmsel"] = lambda Xa, ya, Xb, yb, Xt, seed, **kw: w_ebmsel(lambda *a: m_ebm(*a, **kw), Xa, ya, Xb, yb, Xt, seed, n=30)
SG = f"{G},seg"
add("r_plr64", "dist", groups=SG, wrap=TN(30), **D(plr=64))
add("r_nb6", "dist", groups=SG, wrap=TN(30), **D(nbag=6))
add("r_a0.1", "dist", groups=SG, wrap=TN(30), **D(alpha=0.1))
add("r_t40", "dist", groups=SG, wrap=TN(40), **D())
add("r_trans", "dist", groups=SG, wrap=TN(30), trans=True, **D())
add("r_ft", "dist", groups=SG, wrap=TN(30), teacher="ebm", tkw=TK, alpha=0.3, **FT)
add("r_bag16", "dist", groups=SG, wrap=TN(30), **D(tkw={**TK, "outer_bags": 16}))
add("r_selteach", "dist", groups=SG, rfe=30, **D(teacher="ebmsel"))

# Wave 17: curve-derived hinge terms, as inputs to EBM, CatBoost and taught nets.
EI = dict(interactions=10, **EB)
HG, HL = f"{SG},hs", f"{SG},hl"
add("q_hs_only", "ebm", groups="hs", **EI)
add("q_ebm_hs30", "ebm", groups=HG, wrap=TN(30), **EI)
add("q_ebm_hs40", "ebm", groups=HG, wrap=TN(40), **EI)
add("q_ebm_hl30", "ebm", groups=HL, wrap=TN(30), **EI)
add("q_ebm_force", "ebm", groups=HG, wrap=(w_topn, dict(n=30, force="h_")), **EI)
add("q_cat_hs", groups=HG)
add("q_u_hs", "dist", groups=HG, wrap=TN(30), **D())
add("q_u_force", "dist", groups=HG, wrap=(w_topn, dict(n=30, force="h_")), **D())
add("q_u_hl", "dist", groups=HL, wrap=TN(30), **D())

# Wave 18: second-generation teaching, the teacher is itself a taught net.
FORCE = (w_topn, dict(n=30, force="h_"))
add("p_g2", "dist", groups=HG, wrap=FORCE, teacher="dist", tkw=D(), alpha=0.3, **PT)
add("p_g2_a1", "dist", groups=HG, wrap=FORCE, teacher="dist", tkw=D(), alpha=0.1, **PT)
add("p_g2_hs", "dist", groups=HG, wrap=TN(30), teacher="dist", tkw=D(), alpha=0.3, **PT)
add("p_g2_plr64", "dist", groups=HG, wrap=FORCE, teacher="dist", tkw=D(), alpha=0.3, **{**PT, "plr": 64})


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
    with open(os.environ.get("EXPLORE_OUT", OUT), "a", newline="") as f:
        csv.writer(f).writerow(row)
    print(row, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("which", nargs="+", help="name prefixes, or 'all'")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true", help="rerun even if already logged; rows go to logs/forced_results.csv")
    a = ap.parse_args()
    if a.force:
        OUT = "logs/forced_results.csv"  # keeps the tracked log as the record of the original runs
        os.environ["EXPLORE_OUT"] = OUT
        os.makedirs("logs", exist_ok=True)
    names = [n for n in E if "all" in a.which or any(n == w[:-1] if w.endswith("=") else n.startswith(w) for w in a.which)]
    if a.list:
        print(len(names), names)
        sys.exit()
    if not os.path.exists(OUT):
        with open(OUT, "w", newline="") as f:
            csv.writer(f).writerow("name seed score logloss auc n_feats folds secs error".split())
    done = {(r["name"], int(r["seed"])) for r in csv.DictReader(open(OUT)) if r["score"]}
    todo = [n for n in names if a.force or (n, a.seed) not in done]
    print(f"{len(todo)} to run of {len(names)}", flush=True)
    # A fresh process per experiment: forked workers that reuse OpenMP after torch/LightGBM deadlocked at 0% CPU.
    with ProcessPoolExecutor(a.jobs, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=1) as ex:
        list(ex.map(run_one, todo, [a.seed] * len(todo), [a.threads] * len(todo)))
