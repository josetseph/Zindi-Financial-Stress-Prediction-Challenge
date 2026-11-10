"""Feature engineering. Raw columns: m{1..6}_{txn}_{stat}, m1 = most recent month.

Features come in named groups so Stage 3 can ablate them: build(df, groups=("trend", "flow", ...)).
DEFAULT is the accepted set; change it only with a logged experiment (DECISIONS.md).
"""
import numpy as np
import pandas as pd

CATS = ["gender", "region", "smartphone", "segment", "earning_pattern"]
TXNS = ["paybill", "merchantpay", "transfer_from_bank", "mm_send", "received", "deposit", "withdraw"]
INFLOW = ["transfer_from_bank", "received", "deposit"]
OUTFLOW = ["paybill", "merchantpay", "mm_send", "withdraw"]
COUNTERPARTY = {"paybill": "companies", "merchantpay": "merchants", "transfer_from_bank": "banks",
                "mm_send": "recipients", "received": "senders", "deposit": "agents", "withdraw": "agents"}
MONTHS = range(1, 7)
DEFAULT = ("trend", "flow", "win")  # ADR-0004
DEFAULT_RAW = False  # raw m1..m6 columns add nothing once window features exist (ADR-0004)


def _m(df, col, months):
    """(n, len(months)) array of m{i}_{col}."""
    return df[[f"m{i}_{col}" for i in months]].to_numpy(float)


def _trend(df, cols, name, out):
    m = df[cols].to_numpy(float)  # cols ordered m1..m6
    out[f"{name}_mean"] = m.mean(1)
    out[f"{name}_std"] = m.std(1)
    out[f"{name}_m1_vs_mean"] = m[:, 0] / (m.mean(1) + 1)
    out[f"{name}_m1m3_vs_m4m6"] = m[:, :3].sum(1) / (m[:, 3:].sum(1) + 1)
    # slope over time (x = -1..-6 so positive slope = growing toward recent)
    x = -np.arange(1, 7, dtype=float); x -= x.mean()
    out[f"{name}_slope"] = (m - m.mean(1, keepdims=True)) @ x / (x @ x)


def g_trend(df, out):
    for t in TXNS:
        for stat in ("volume", "total_value"):
            _trend(df, [f"m{i}_{t}_{stat}" for i in MONTHS], f"{t}_{stat}", out)
    _trend(df, [f"m{i}_daily_avg_bal" for i in MONTHS], "bal", out)


def g_flow(df, out):
    for i in MONTHS:
        inflow = sum(df[f"m{i}_{t}_total_value"] for t in INFLOW)
        outflow = sum(df[f"m{i}_{t}_total_value"] for t in OUTFLOW)
        out[f"m{i}_net_flow"] = inflow - outflow
        out[f"m{i}_out_in_ratio"] = outflow / (inflow + 1)
        out[f"m{i}_bal_to_outflow"] = df[f"m{i}_daily_avg_bal"] / (outflow + 1)


def _lr(a, b):
    """log-ratio, safe for zeros."""
    return np.log1p(a) - np.log1p(b)


def g_win(df, out):
    """Recent (m1-3) vs older (m4-6) window for every type x stat + balance (EDA: these ratios dominate)."""
    cols = [f"{t}_{s}" for t in TXNS for s in ("volume", "total_value", "highest_amount", COUNTERPARTY[t])]
    for c in cols + ["daily_avg_bal"]:
        r, o = _m(df, c, (1, 2, 3)).mean(1), _m(df, c, (4, 5, 6)).mean(1)
        out[f"w_{c}_lr"] = _lr(r, o)
        out[f"w_{c}_diff"] = r - o
    inf_r = sum(_m(df, f"{t}_total_value", (1, 2, 3)).sum(1) for t in INFLOW)
    inf_o = sum(_m(df, f"{t}_total_value", (4, 5, 6)).sum(1) for t in INFLOW)
    out_r = sum(_m(df, f"{t}_total_value", (1, 2, 3)).sum(1) for t in OUTFLOW)
    out_o = sum(_m(df, f"{t}_total_value", (4, 5, 6)).sum(1) for t in OUTFLOW)
    out["w_in_lr"], out["w_out_lr"] = _lr(inf_r, inf_o), _lr(out_r, out_o)
    out["w_outin_r"], out["w_outin_o"] = out_r / (inf_r + 1), out_o / (inf_o + 1)
    out["w_outin_change"] = out["w_outin_r"] - out["w_outin_o"]
    out["w_net_r"], out["w_net_o"] = inf_r - out_r, inf_o - out_o
    bal_r = _m(df, "daily_avg_bal", (1, 2, 3)).mean(1)
    out["w_bal_cover_r"] = bal_r / (out_r / 3 + 1)


def g_win2(df, out):
    """Finer windows: month-over-month log-ratios for value and balance, and m1 vs m2-3."""
    for c in [f"{t}_total_value" for t in TXNS] + ["daily_avg_bal"]:
        m = _m(df, c, MONTHS)
        for i in range(5):
            out[f"mom{i + 1}_{c}"] = _lr(m[:, i], m[:, i + 1])
        out[f"w13_{c}"] = _lr(m[:, 0], m[:, 1:3].mean(1))


def g_avg(df, out):
    """Ticket size and lumpiness per type, recent vs older."""
    for t in TXNS:
        for w, ms in (("r", (1, 2, 3)), ("o", (4, 5, 6))):
            v, tot, hi = (_m(df, f"{t}_{s}", ms).sum(1) for s in ("volume", "total_value", "highest_amount"))
            out[f"avg_{t}_{w}"] = tot / (v + 1)
            out[f"lump_{t}_{w}"] = _m(df, f"{t}_highest_amount", ms).max(1) / (tot + 1)
        out[f"avg_{t}_lr"] = _lr(out[f"avg_{t}_r"], out[f"avg_{t}_o"])


def g_act(df, out):
    """Activity: active months and months since last activity per type."""
    for t in TXNS:
        a = _m(df, f"{t}_volume", MONTHS) > 0
        out[f"act_{t}_n"] = a.sum(1)
        out[f"act_{t}_since"] = np.where(a.any(1), a.argmax(1), 6)
    tot = sum((_m(df, f"{t}_volume", MONTHS) > 0).astype(int) for t in TXNS)
    out["act_types_m1"], out["act_types_lr"] = tot[:, 0], _lr(tot[:, :3].mean(1), tot[:, 3:].mean(1))


def g_share(df, out):
    """Composition: share of each type in total in/outflow, recent window and change."""
    for side, types in (("in", INFLOW), ("out", OUTFLOW)):
        for w, ms in (("r", (1, 2, 3)), ("o", (4, 5, 6))):
            vals = {t: _m(df, f"{t}_total_value", ms).sum(1) for t in types}
            tot = sum(vals.values()) + 1
            for t in types:
                out[f"sh_{t}_{w}"] = vals[t] / tot
        for t in types:
            out[f"sh_{t}_chg"] = out[f"sh_{t}_r"] - out[f"sh_{t}_o"]


SPLITS = {"1v2": ((1,), (2, 3, 4, 5, 6)), "12v3": ((1, 2), (3, 4, 5, 6)), "1v23": ((1,), (2, 3)),
          "12v34": ((1, 2), (3, 4)), "123v456": ((1, 2, 3), (4, 5, 6))}


def g_wsplit(df, out):
    """The top window quantities (inflow, outflow, out/in, balance, withdraw, deposit, received) under other splits."""
    for name, (r, o) in SPLITS.items():
        if name == "123v456":
            continue  # already in g_win
        inf = [sum(_m(df, f"{t}_total_value", w).mean(1) for t in INFLOW) for w in (r, o)]
        outf = [sum(_m(df, f"{t}_total_value", w).mean(1) for t in OUTFLOW) for w in (r, o)]
        out[f"s{name}_in_lr"], out[f"s{name}_out_lr"] = _lr(*inf), _lr(*outf)
        out[f"s{name}_outin_chg"] = outf[0] / (inf[0] + 1) - outf[1] / (inf[1] + 1)
        for c in ("daily_avg_bal", "withdraw_total_value", "deposit_total_value", "received_total_value"):
            out[f"s{name}_{c}_lr"] = _lr(_m(df, c, r).mean(1), _m(df, c, o).mean(1))


def g_rel(df, out):
    """Scale-free versions: key window quantities vs ARPU, and vs the segment median (within df; train/test match)."""
    a = df["arpu"].to_numpy(float) + 1
    for k in ("w_net_r", "w_net_o"):
        out[f"{k}_arpu"] = out[k] / a
    out["bal_r_arpu"] = _m(df, "daily_avg_bal", (1, 2, 3)).mean(1) / a
    seg = df["segment"].to_numpy()
    for k in ("w_outin_change", "w_daily_avg_bal_lr", "w_in_lr", "w_outin_r", "w_withdraw_total_value_lr"):
        v = pd.Series(out[k], index=df.index)
        out[f"{k}_segrel"] = (v - v.groupby(seg).transform("median")).to_numpy()


PEER_KEYS = ["w_in_lr", "w_outin_change", "w_daily_avg_bal_lr", "w_outin_r", "w_withdraw_total_value_lr",
             "w_paybill_total_value_lr", "w_net_r", "w_bal_cover_r"]


def g_peer(df, out):
    """Customer vs peers: key window features minus the median, and as a percentile, within segment /
    earning_pattern / region (within df; train and test are the same population)."""
    for by in ("segment", "earning_pattern", "region"):
        g = df[by].to_numpy()
        for k in PEER_KEYS:
            v = pd.Series(out[k], index=df.index).groupby(g)
            out[f"pr_{k}_{by}_d"] = (out[k] - v.transform("median")).to_numpy()
            out[f"pr_{k}_{by}_q"] = v.rank(pct=True).to_numpy()


def _flows(df):
    """(n, 6) arrays of total inflow and outflow per month, m1 first."""
    return (sum(_m(df, f"{t}_total_value", MONTHS) for t in INFLOW), sum(_m(df, f"{t}_total_value", MONTHS) for t in OUTFLOW))


def g_stat(df, out):
    """Shape of each 6-month series: extremes, volatility, decline runs, recency-weighted level."""
    w = 0.5 ** np.arange(6); w /= w.sum()
    for c in [f"{t}_{s}" for t in TXNS for s in ("total_value", "volume")] + ["daily_avg_bal"]:
        m = _m(df, c, MONTHS)
        down = m[:, :5] < m[:, 1:]  # month i lower than the month before it
        out[f"st_{c}_min"], out[f"st_{c}_max"] = m.min(1), m.max(1)
        out[f"st_{c}_cv"] = m.std(1) / (m.mean(1) + 1)
        out[f"st_{c}_argmax"] = m.argmax(1)
        out[f"st_{c}_ndown"], out[f"st_{c}_run"] = down.sum(1), down.cumprod(1).sum(1)
        out[f"st_{c}_ewm"] = (m @ w) / (m.mean(1) + 1)
        out[f"st_{c}_m1_vs_max"] = m[:, 0] / (m.max(1) + 1)


def g_cum(df, out):
    """Cumulative net flow, negative-net streaks, and whether balance moves agree with the flows."""
    inf, outf = _flows(df)
    net, bal = inf - outf, _m(df, "daily_avg_bal", MONTHS)
    for k in (1, 2, 3, 6):
        out[f"cu_net_{k}"] = net[:, :k].sum(1)
        out[f"cu_outin_{k}"] = outf[:, :k].sum(1) / (inf[:, :k].sum(1) + 1)
    neg = net < 0
    out["cu_nneg"], out["cu_negrun"], out["cu_netmin"] = neg.sum(1), neg.cumprod(1).sum(1), net.min(1)
    gap = (bal[:, :5] - bal[:, 1:]) - net[:, :5]  # balance change minus net flow
    out["cu_recon_m1"], out["cu_recon_abs"] = gap[:, 0], np.abs(gap).mean(1)
    out["cu_sign_agree"] = (np.sign(bal[:, :5] - bal[:, 1:]) == np.sign(net[:, :5])).sum(1)


def g_runway(df, out):
    """How long the balance covers spending, over several windows."""
    inf, outf = _flows(df)
    bal = _m(df, "daily_avg_bal", MONTHS)
    for k in (1, 2, 6):
        out[f"ru_cover_{k}"] = bal[:, :k].mean(1) / (outf[:, :k].mean(1) + 1)
        out[f"ru_in_bal_{k}"] = inf[:, :k].mean(1) / (bal[:, :k].mean(1) + 1)
    out["ru_minbal_cover"] = bal.min(1) / (outf.mean(1) + 1)
    bills = _m(df, "paybill_total_value", (1,)) + _m(df, "withdraw_total_value", (1,))
    out["ru_bal_bills_m1"] = bal[:, 0] / (bills[:, 0] + 1)


def g_cp(df, out):
    """Value and volume per counterparty, recent vs older."""
    tot = {"r": 0, "o": 0}
    for t in TXNS:
        for w, ms in (("r", (1, 2, 3)), ("o", (4, 5, 6))):
            cp = _m(df, f"{t}_{COUNTERPARTY[t]}", ms).sum(1)
            tot[w] = tot[w] + cp
            out[f"cp_{t}_val_{w}"] = _m(df, f"{t}_total_value", ms).sum(1) / (cp + 1)
            out[f"cp_{t}_vol_{w}"] = _m(df, f"{t}_volume", ms).sum(1) / (cp + 1)
        out[f"cp_{t}_val_lr"] = _lr(out[f"cp_{t}_val_r"], out[f"cp_{t}_val_o"])
    out["cp_total_r"], out["cp_total_lr"] = tot["r"], _lr(tot["r"], tot["o"])


def g_arpu(df, out):
    """Money and activity relative to ARPU, age and the 90-day activity rate."""
    inf, outf = _flows(df)
    bal = _m(df, "daily_avg_bal", MONTHS)
    a, act = df["arpu"].to_numpy(float) + 1, df["x_90_d_activity_rate"].to_numpy(float)
    vol = sum(_m(df, f"{t}_volume", (1, 2, 3)).sum(1) for t in TXNS)
    out["ar_out_r"], out["ar_in_r"] = outf[:, :3].mean(1) / a, inf[:, :3].mean(1) / a
    out["ar_out_o"], out["ar_bal_r"] = outf[:, 3:].mean(1) / a, bal[:, :3].mean(1) / a
    out["ar_vol_r"], out["ar_vol_act"] = vol / a, vol / (act + 1e-3)
    out["ar_act_x_ballr"] = act * _lr(bal[:, :3].mean(1), bal[:, 3:].mean(1))
    out["ar_age_bal"] = bal[:, :3].mean(1) / (df["age"].to_numpy(float) + 1)


def g_cross(df, out):
    """Categorical crosses."""
    for a, b in (("segment", "earning_pattern"), ("region", "segment"), ("region", "earning_pattern"),
                 ("gender", "segment"), ("smartphone", "segment"), ("smartphone", "earning_pattern")):
        out[f"cx_{a}_{b}"] = (df[a].astype(str) + "|" + df[b].astype(str)).to_numpy()


INTER_KEYS = ["w_in_lr", "w_outin_change", "w_daily_avg_bal_lr", "w_outin_r", "w_daily_avg_bal_diff",
              "w_withdraw_total_value_lr", "w_paybill_total_value_lr", "w_net_r"]


def g_inter(df, out):
    """Pairwise products and ratios of the top window features (needs win)."""
    for i, a in enumerate(INTER_KEYS):
        for b in INTER_KEYS[i + 1:]:
            out[f"ix_{a}_x_{b}"] = out[a] * out[b]
            out[f"ix_{a}_d_{b}"] = out[a] / (np.abs(out[b]) + 1e-3)


def g_win3(df, out):
    """Window pairs no other group covers."""
    inf, outf = _flows(df)
    series = {"in": inf, "out": outf, **{c: _m(df, c, MONTHS) for c in ("daily_avg_bal", "withdraw_total_value",
              "deposit_total_value", "received_total_value", "paybill_total_value")}}
    for name, (r, o) in {"1v6": ((0,), (5,)), "12v56": ((0, 1), (4, 5)), "2v3": ((1,), (2,)), "3v4": ((2,), (3,))}.items():
        for c, m in series.items():
            out[f"w3_{c}_{name}"] = _lr(m[:, r].mean(1), m[:, o].mean(1))


def g_incons(df, out):
    """Synthetic-data artefacts: impossible combinations per window (counterparties > volume, highest > total)."""
    for w, ms in (("r", (1, 2, 3)), ("o", (4, 5, 6)), ("a", MONTHS)):
        cp = sum((_m(df, f"{t}_{COUNTERPARTY[t]}", ms) > _m(df, f"{t}_volume", ms)).sum(1) for t in TXNS)
        hi = sum((_m(df, f"{t}_highest_amount", ms) > _m(df, f"{t}_total_value", ms)).sum(1) for t in TXNS)
        out[f"ic_cp_{w}"], out[f"ic_hi_{w}"] = cp, hi


def g_zero(df, out):
    """Which months each type was active, as a 6-bit code, plus total empty cells."""
    bits = 2 ** np.arange(6)
    for t in TXNS:
        out[f"ze_{t}_code"] = (_m(df, f"{t}_volume", MONTHS) > 0) @ bits
    a = np.stack([_m(df, f"{t}_volume", MONTHS) == 0 for t in TXNS], 2)
    out["ze_empty_r"], out["ze_empty_o"] = a[:, :3].sum((1, 2)), a[:, 3:].sum((1, 2))


def g_digit(df, out):
    """Number artefacts: fractional part and integer-ness of the base columns."""
    for c in ("arpu", "age", "x_90_d_activity_rate", "m1_daily_avg_bal", "m1_withdraw_total_value"):
        v = df[c].to_numpy(float)
        out[f"dg_{c}_frac"], out[f"dg_{c}_int"] = v - np.floor(v), (v == np.floor(v)).astype(int)


def g_shape(df, out):
    """Month-by-month shape the recent-vs-older windows smooth over: when the low and high fell, the longest fall,
    the biggest one-month drop, the last move and its acceleration. Index 0 is m1, the most recent month."""
    for c in ["daily_avg_bal"] + [f"{t}_total_value" for t in TXNS]:
        v = _m(df, c, MONTHS)
        d = v[:, :-1] - v[:, 1:]  # change into each month from the month before; column 0 is the latest change
        fall = d < 0
        run = fall[:, 0].astype(int)
        cur = run.copy()
        for j in range(1, d.shape[1]):
            cur = (cur + 1) * fall[:, j]
            run = np.maximum(run, cur)
        out[f"sh2_{c}_argmin"], out[f"sh2_{c}_argmax"] = v.argmin(1), v.argmax(1)
        out[f"sh2_{c}_fallrun"] = run
        out[f"sh2_{c}_maxdrop"] = (-d).max(1) / (np.abs(v).max(1) + 1)
        out[f"sh2_{c}_last"] = d[:, 0] / (np.abs(v[:, 1]) + 1)
        out[f"sh2_{c}_accel"] = (d[:, 0] - d[:, 1]) / (np.abs(v).mean(1) + 1)
        out[f"sh2_{c}_peakshare"] = v.max(1) / (np.abs(v).sum(1) + 1)


def _windows(df):
    """Recent (m1-3) and older (m4-6) monthly means per series, plus balance, inflow, outflow and bill totals."""
    r = {t: _m(df, f"{t}_total_value", (1, 2, 3)).mean(1) for t in TXNS}
    o = {t: _m(df, f"{t}_total_value", (4, 5, 6)).mean(1) for t in TXNS}
    for w, a in ((r, (1, 2, 3)), (o, (4, 5, 6))):
        w.update(bal=_m(df, "daily_avg_bal", a).mean(1), inf=sum(w[t] for t in INFLOW), out=sum(w[t] for t in OUTFLOW), bill=w["paybill"] + w["merchantpay"])
    return r, o


def g_dgp(df, out):
    """Window changes that stay meaningful when a window is all zeros, the zero-window state itself, and one-sided hinges.
    The +1 ratios in trend/win turn into raw customer size when a window is empty."""
    R, O = _windows(df)
    B = _m(df, "daily_avg_bal", MONTHS)
    S = B.mean(1)
    for k in R:
        r, o = R[k], O[k]
        out[f"d_sym_{k}"] = (r - o) / (r + o + 1e-6)
        out[f"d_slr_{k}"] = np.log1p(r / (.05 * S + 1)) - np.log1p(o / (.05 * S + 1))
        if k != "bal":
            out[f"d_00_{k}"], out[f"d_10_{k}"], out[f"d_01_{k}"] = ((r == 0) & (o == 0)) * 1, ((r > 0) & (o == 0)) * 1, ((r == 0) & (o > 0)) * 1
    out["d_h_bal"] = np.maximum(0, 1 - R["bal"] / (O["bal"] + 1e-6))
    out["d_h_inf"] = np.maximum(0, 1 - R["inf"] / (O["inf"] + 1))
    out["d_h_oi"] = np.maximum(0, np.log1p(R["out"] / (R["inf"] + 1)) - np.log1p(O["out"] / (O["inf"] + 1)))
    out["d_bal_cv"], out["d_bal_min"] = B.std(1) / (S + 1e-6), B.min(1) / (S + 1e-6)
    V = lambda ts, a: sum(_m(df, f"{t}_volume", a).sum(1) for t in ts)
    vr, vo = V(TXNS, (1, 2, 3)), V(TXNS, (4, 5, 6))
    out["d_vol_lr"], out["d_vol_activity"] = np.log1p(vr) - np.log1p(vo), vr / (df.x_90_d_activity_rate.to_numpy() * 90 + 1)


def _hterm(df, name):
    """One term of the hinge library, e.g. hd_inf_123v456 (recent months v older months)."""
    tag = name.rsplit("_", 1)[1]
    wa, wb = [tuple(int(c) for c in x) for x in tag.split("v")]
    def ser(w, k):
        if k.startswith("v_"):
            ts = {"v_inf": INFLOW, "v_out": OUTFLOW}.get(k, [k[2:]])
            return sum(_m(df, f"{t}_volume", w).mean(1) for t in ts)
        if k == "bal":
            return _m(df, "daily_avg_bal", w).mean(1)
        ts = {"inf": INFLOW, "out": OUTFLOW, "bill": ["paybill", "merchantpay"]}.get(k, [k])
        return sum(_m(df, f"{t}_total_value", w).mean(1) for t in ts)
    I, O_ = lambda w: ser(w, "inf"), lambda w: ser(w, "out")
    if name.startswith("net_ov_inf_"):
        w = wa if "_r_" in name else wb
        return np.clip((I(w) - O_(w)) / (I(w) + 1), -5, 5)
    if name.startswith("netdown_"):
        r, o = I(wa) - O_(wa), I(wb) - O_(wb)
        return np.clip(np.maximum(0, (o - r) / (np.abs(o) + 1)), 0, 10)
    if name.startswith("oich"):
        d = (np.log1p(O_(wa)) - np.log1p(I(wa))) - (np.log1p(O_(wb)) - np.log1p(I(wb)))
        return np.maximum(0, d) if name.startswith("oichu") else d
    kind, mid = name.split("_", 1)
    mid = mid.rsplit("_", 1)[0]
    if kind in ("oi", "oiu", "oi1", "cov", "billsh"):
        w = wa if mid == "r" else wb
        i, ou, oi = I(w), O_(w), np.log1p(O_(w)) - np.log1p(I(w))
        return {"oi": lambda: oi, "oiu": lambda: np.maximum(0, oi), "oi1": lambda: np.clip(np.maximum(0, ou / (i + 1) - 1), 0, 30),
                "cov": lambda: np.log1p(ser(w, "bal")) - np.log1p(ou), "billsh": lambda: ser(w, "bill") / (ou + 1)}[kind]()
    r, o = ser(wa, mid), ser(wb, mid)
    lr, sy = np.log1p(r) - np.log1p(o), (r - o) / (r + o + 1e-6)
    return {"hd": lambda: np.maximum(0, 1 - r / (o + 1)), "hu": lambda: np.clip(np.maximum(0, r / (o + 1) - 1), 0, 30), "lr": lambda: lr,
            "lrd": lambda: np.maximum(0, -lr), "lru": lambda: np.maximum(0, lr), "sy": lambda: sy, "syd": lambda: np.maximum(0, -sy),
            "z10": lambda: ((r > 0) & (o == 0)) * 1.0, "z01": lambda: ((r == 0) & (o > 0)) * 1.0, "z00": lambda: ((r == 0) & (o == 0)) * 1.0}[kind]()


HS = """net_ov_inf_r_123v456 lrd_bal_123v456 lru_withdraw_123v456 hd_inf_123v456 lru_bill_123v456 oi1_r_123v456 sy_withdraw_123v456 hu_v_withdraw_123v456
sy_bill_123v456 lrd_withdraw_123v456 lrd_paybill_123v456 hu_v_paybill_1234v56 netdown_1234v56 z10_bill_12v3456 z10_withdraw_1v23456 syd_bill_123v456 hu_v_mm_send_1234v56
z01_withdraw_123v6 billsh_o_123v456 hu_out_123v456 lru_bal_123v456 hu_v_transfer_from_bank_123v6 sy_mm_send_123v456 lr_out_12v56 lrd_transfer_from_bank_123v456""".split()


def g_hs(df, out):
    """The hinge-library terms most often picked by greedy logistic selection."""
    for n in HS:
        out[f"h_{n}"] = _hterm(df, n)


def g_hl(df, out):
    """Every hinge-library shape on the recent-3 v older-3 window."""
    series = TXNS + [f"v_{t}" for t in TXNS] + ["bal", "inf", "out", "bill", "v_inf", "v_out"]
    for k in series:
        for kind in "hd hu lr lrd lru sy syd z10 z01 z00".split():
            out[f"h_{kind}_{k}_123v456"] = _hterm(df, f"{kind}_{k}_123v456")
    for n in "net_ov_inf_r net_ov_inf_o netdown oich oichu oi_r oi_o oiu_r oiu_o oi1_r oi1_o cov_r cov_o billsh_r billsh_o".split():
        out[f"h_{n}_123v456"] = _hterm(df, f"{n}_123v456")


def g_pil(df, out):
    """The remaining brief 'pillars': balance stability per window, bill share, inflow and outflow counts."""
    R, O = _windows(df)
    Br, Bo = _m(df, "daily_avg_bal", (1, 2, 3)), _m(df, "daily_avg_bal", (4, 5, 6))
    out["p_bal_cv_r"], out["p_bal_cv_o"] = Br.std(1) / (R["bal"] + 1e-6), Bo.std(1) / (O["bal"] + 1e-6)
    out["p_bill_share_r"], out["p_bill_inf_r"] = R["bill"] / (R["out"] + 1), R["bill"] / (R["inf"] + 1)
    V = lambda ts, a: sum(_m(df, f"{t}_volume", a).sum(1) for t in ts)
    out["p_inf_vol_lr"] = np.log1p(V(INFLOW, (1, 2, 3))) - np.log1p(V(INFLOW, (4, 5, 6)))
    out["p_out_vol_lr"] = np.log1p(V(OUTFLOW, (1, 2, 3))) - np.log1p(V(OUTFLOW, (4, 5, 6)))


def g_cpx(df, out):
    """Change-point summaries of balance, inflow, outflow and net flow, oldest month first."""
    def series(ts):
        return sum(_m(df, f"{t}_total_value", MONTHS) for t in ts)
    inf, ou = series(INFLOW), series(OUTFLOW)
    for name, v in dict(bal=_m(df, "daily_avg_bal", MONTHS), inf=inf, out=ou, net=inf - ou).items():
        v = v[:, ::-1]
        sc = np.abs(v).mean(1) + 1
        c = (v - v.mean(1, keepdims=True)).cumsum(1)[:, :-1]
        out[f"cq_{name}_cusum"], out[f"cq_{name}_at"] = np.abs(c).max(1) / sc, np.abs(c).argmax(1)
        out[f"cq_{name}_accel"] = (v[:, 5] - 2 * v[:, 4] + v[:, 3]) / sc
        out[f"cq_{name}_drawdown"] = (np.maximum.accumulate(v, 1) - v).max(1) / sc
        out[f"cq_{name}_ts"] = np.median([(v[:, j] - v[:, i]) / (j - i) for i in range(6) for j in range(i + 1, 6)], 0) / sc
        total = ((v - v.mean(1, keepdims=True)) ** 2).sum(1)
        two = np.min([((v[:, :k] - v[:, :k].mean(1, keepdims=True)) ** 2).sum(1) + ((v[:, k:] - v[:, k:].mean(1, keepdims=True)) ** 2).sum(1) for k in range(1, 6)], 0)
        out[f"cq_{name}_gain"] = 1 - two / (total + 1e-6)


def g_seg(df, out):
    """Segment-specific slopes on the main scale-free contrasts, without splitting the data. Needs win and dgp before it."""
    for f in "w_daily_avg_bal_lr w_outin_change d_sym_bal d_sym_inf d_sym_out d_sym_bill d_sym_withdraw d_h_bal d_h_inf d_h_oi d_bal_cv".split():
        for s in ("HVC", "LVC"):
            out[f"sg_{s}_{f}"] = out[f] * (df.segment.to_numpy() == s)


GROUPS = {"trend": g_trend, "flow": g_flow, "win": g_win, "win2": g_win2, "avg": g_avg, "act": g_act,
          "share": g_share, "wsplit": g_wsplit, "rel": g_rel, "peer": g_peer, "stat": g_stat, "cum": g_cum, "runway": g_runway, "cp": g_cp, "arpu": g_arpu,
          "cross": g_cross, "inter": g_inter, "win3": g_win3, "incons": g_incons, "zero": g_zero,
          "digit": g_digit, "shape": g_shape, "dgp": g_dgp, "hs": g_hs, "hl": g_hl, "pil": g_pil, "cpx": g_cpx, "seg": g_seg}  # rel, peer, inter need win before them


def build(df: pd.DataFrame, groups=DEFAULT, raw=DEFAULT_RAW) -> pd.DataFrame:
    out = {}
    for g in groups:
        GROUPS[g](df, out)
    base = df.drop(columns=["ID", "liquidity_stress_next_30d"], errors="ignore")
    if not raw:
        base = base[CATS + ["arpu", "age", "x_90_d_activity_rate"]]
    feats = pd.concat([base, pd.DataFrame(out, index=df.index)], axis=1)
    for c in CATS + [c for c in feats if c.startswith("cx_")]:
        feats[c] = feats[c].astype("category")
    return feats
