"""Feature engineering. Raw columns: m{1..6}_{txn}_{stat}, m1 = most recent month."""
import numpy as np
import pandas as pd

CATS = ["gender", "region", "smartphone", "segment", "earning_pattern"]
TXNS = ["paybill", "merchantpay", "transfer_from_bank", "mm_send", "received", "deposit", "withdraw"]
INFLOW = ["transfer_from_bank", "received", "deposit"]
OUTFLOW = ["paybill", "merchantpay", "mm_send", "withdraw"]
MONTHS = range(1, 7)


def _trend(df, cols, name, out):
    m = df[cols].to_numpy(float)  # cols ordered m1..m6
    out[f"{name}_mean"] = m.mean(1)
    out[f"{name}_std"] = m.std(1)
    out[f"{name}_m1_vs_mean"] = m[:, 0] / (m.mean(1) + 1)
    out[f"{name}_m1m3_vs_m4m6"] = m[:, :3].sum(1) / (m[:, 3:].sum(1) + 1)
    # slope over time (x = -1..-6 so positive slope = growing toward recent)
    x = -np.arange(1, 7, dtype=float); x -= x.mean()
    out[f"{name}_slope"] = (m - m.mean(1, keepdims=True)) @ x / (x @ x)


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for t in TXNS:
        for stat in ("volume", "total_value"):
            _trend(df, [f"m{i}_{t}_{stat}" for i in MONTHS], f"{t}_{stat}", out)
    _trend(df, [f"m{i}_daily_avg_bal" for i in MONTHS], "bal", out)
    for i in MONTHS:
        inflow = sum(df[f"m{i}_{t}_total_value"] for t in INFLOW)
        outflow = sum(df[f"m{i}_{t}_total_value"] for t in OUTFLOW)
        out[f"m{i}_net_flow"] = inflow - outflow
        out[f"m{i}_out_in_ratio"] = outflow / (inflow + 1)
        out[f"m{i}_bal_to_outflow"] = df[f"m{i}_daily_avg_bal"] / (outflow + 1)
    feats = pd.concat([df.drop(columns=["ID", "liquidity_stress_next_30d"], errors="ignore"),
                       pd.DataFrame(out, index=df.index)], axis=1)
    for c in CATS:
        feats[c] = feats[c].astype("category")
    return feats
