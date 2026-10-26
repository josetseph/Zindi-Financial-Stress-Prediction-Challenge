"""Stage 2 EDA: text report of signal, distributions and quirks. Usage: uv run python src/eda.py"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

TARGET = "liquidity_stress_next_30d"
tr = pd.read_csv("data/Train.csv")
te = pd.read_csv("data/Test.csv")
y = tr[TARGET]
num = [c for c in tr.select_dtypes("number").columns if c != TARGET]


def auc(x, target=y):  # direction-free univariate AUC
    a = roc_auc_score(target, x.rank())
    return max(a, 1 - a)


print("== 2.1 Top univariate AUC (raw columns)")
u = pd.Series({c: auc(tr[c]) for c in num}).sort_values(ascending=False)
print(u.head(25).round(4).to_string())
print("\nmean AUC by month:", {f"m{i}": round(u[[c for c in u.index if c.startswith(f"m{i}_")]].mean(), 4) for i in range(1, 7)})
print("mean AUC by stat:", {s: round(u[[c for c in u.index if c.endswith(s)]].mean(), 4)
                            for s in ["volume", "total_value", "highest_amount", "daily_avg_bal"]})

print("\n== 2.2 Distributions")
d = pd.DataFrame({"zero_share": (tr[num] == 0).mean(), "neg_share": (tr[num] < 0).mean(),
                  "nunique": tr[num].nunique(), "int_share": (tr[num] % 1 == 0).mean(),
                  "max/p99": tr[num].max() / tr[num].quantile(.99).replace(0, np.nan)})
print(d.describe().round(3).to_string())
print("most-zero cols:", d.zero_share.nlargest(5).round(3).to_dict())
print("cols with negatives:", d.index[d.neg_share > 0].tolist()[:10])
print("profile:", tr[["arpu", "age", "x_90_d_activity_rate"]].describe().round(2).to_string(), sep="\n")
v = tr.m1_mm_send_total_value[tr.m1_mm_send_total_value > 0]
print("decimals in a money col (m1_mm_send_total_value):", v.map(lambda x: len(str(x).split(".")[-1]) if "." in str(x) else 0).value_counts().head().to_dict())

print("\n== 2.2b Internal consistency (synthetic-data clues)")
for t, cp in [("paybill", "companies"), ("withdraw", "agents"), ("mm_send", "recipients")]:
    vol, tot, hi, n = (tr[f"m1_{t}_{s}"] for s in ["volume", "total_value", "highest_amount", cp])
    print(f"{t}: highest>total {(hi > tot + 1e-6).mean():.3f} | counterparties>volume {(n > vol).mean():.3f} | "
          f"vol=0 but total>0 {((vol == 0) & (tot > 0)).mean():.3f}")

print("\n== 2.3 Target rate by quintile of key behaviours")
def q(name, s):
    r = tr.groupby(pd.qcut(s.rank(method="first"), 5, labels=False))[TARGET].mean()
    print(f"{name:38s}", r.round(3).tolist())
eps = 1
inflow = lambda i: sum(tr[f"m{i}_{t}_total_value"] for t in ["transfer_from_bank", "received", "deposit"])
outflow = lambda i: sum(tr[f"m{i}_{t}_total_value"] for t in ["paybill", "merchantpay", "mm_send", "withdraw"])
q("bal m1", tr.m1_daily_avg_bal)
q("bal m1 / mean(m2..m6)", tr.m1_daily_avg_bal / (tr[[f"m{i}_daily_avg_bal" for i in range(2, 7)]].mean(1) + eps))
q("withdraw/deposit m1", tr.m1_withdraw_total_value / (tr.m1_deposit_total_value + eps))
q("outflow/inflow m1", outflow(1) / (inflow(1) + eps))
q("inflow m1 / mean(m2..m6)", inflow(1) / (sum(inflow(i) for i in range(2, 7)) / 5 + eps))
q("x_90_d_activity_rate", tr.x_90_d_activity_rate)
q("arpu", tr.arpu)
q("age", tr.age)

print("\n== 2.4 Interactions: target rate segment x earning_pattern")
print(tr.pivot_table(index="segment", columns="earning_pattern", values=TARGET, aggfunc="mean").round(3).to_string())
print("AUC of bal m1 within segment:", {s: round(auc(g.m1_daily_avg_bal, g[TARGET]), 4) for s, g in tr.groupby("segment")})

print("\n== 2.5 ID structure (check only, never exploit)")
h = tr.ID.str[3:].apply(lambda s: int(s, 16))
print("ID hex len:", tr.ID.str.len().unique(), "| AUC(ID as int):", round(auc(h), 4),
      "| AUC(row order):", round(auc(pd.Series(np.arange(len(tr)))), 4))
