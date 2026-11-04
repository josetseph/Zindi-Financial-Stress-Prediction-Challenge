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


GROUPS = {"trend": g_trend, "flow": g_flow, "win": g_win, "win2": g_win2, "avg": g_avg, "act": g_act,
          "share": g_share, "wsplit": g_wsplit, "rel": g_rel, "peer": g_peer}  # rel, peer need win before them


def build(df: pd.DataFrame, groups=DEFAULT, raw=DEFAULT_RAW) -> pd.DataFrame:
    out = {}
    for g in groups:
        GROUPS[g](df, out)
    base = df.drop(columns=["ID", "liquidity_stress_next_30d"], errors="ignore")
    if not raw:
        base = base[CATS + ["arpu", "age", "x_90_d_activity_rate"]]
    feats = pd.concat([base, pd.DataFrame(out, index=df.index)], axis=1)
    for c in CATS:
        feats[c] = feats[c].astype("category")
    return feats
