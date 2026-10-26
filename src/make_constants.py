"""Metric probe (Stage 1.2): write the 3 files to upload. Usage: uv run python src/make_constants.py

const_0.15 / const_0.10: same prediction for everyone -> AUC is exactly 0.5, logloss is predictable.
baseline_lgb: real model with known CV scores, used to check the fitted formula.
"""
import shutil
from pathlib import Path
import pandas as pd

OUT = Path("submissions/metric_probe")
OUT.mkdir(parents=True, exist_ok=True)

sub = pd.read_csv("data/SampleSubmission.csv")
assert sub.shape == (30000, 2), sub.shape  

for value in ["0.15", "0.10"]:
    sub["Target"] = float(value)
    sub.to_csv(OUT / f"const_{value}.csv", index=False)

shutil.copy("submissions/baseline_lgb.csv", OUT / "baseline_lgb.csv")  
for f in sorted(OUT.glob("*.csv")):
    df = pd.read_csv(f)
    print(f"{f}: rows={len(df)} target min={df.Target.min():.4f} max={df.Target.max():.4f}")
