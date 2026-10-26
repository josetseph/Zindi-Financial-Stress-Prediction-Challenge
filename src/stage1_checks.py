"""Stage 1.3 + 1.4 checks: repeat customers (exact + fuzzy shifted-month match) and adversarial validation. Usage: uv run python src/stage1_checks.py"""
import sys; sys.path.insert(0, "src")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from features import build
tr=pd.read_csv("data/Train.csv"); te=pd.read_csv("data/Test.csv")
al=pd.concat([tr.assign(src="train"),te.assign(src="test")],ignore_index=True)
stats=[c[3:] for c in tr.columns if c.startswith("m1_")]
def key(df, months): return pd.util.hash_pandas_object(df[[f"m{i}_{s}" for i in months for s in stats]].round(2), index=False)
newer=key(al, range(1,6)); older=key(al, range(2,7))   # row B one month later: B.m2..m6 == A.m1..m5
m=pd.DataFrame({"k":older,"b":al.src}).merge(pd.DataFrame({"k":newer,"a":al.src}),on="k")
print("exact shifted-month links:", len(m), m.groupby(["a","b"]).size().to_dict() if len(m) else "")
print("dup profile+all-feature rows (train+test):", al.drop(columns=["ID","src","liquidity_stress_next_30d"]).duplicated().sum())
# adversarial validation
X=build(al.drop(columns="src")); y=(al.src=="test").astype(int).values
p=cross_val_predict(lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,verbose=-1,random_state=42),X,y,cv=StratifiedKFold(5,shuffle=True,random_state=42),method="predict_proba")[:,1]
print("adversarial AUC:", round(roc_auc_score(y,p),4))
mdl=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.05,verbose=-1,random_state=42).fit(X,y)
print(pd.Series(mdl.booster_.feature_importance("gain"),X.columns).nlargest(8).round(0).to_dict())

# fuzzy version (in case noise was added): shifted-month nearest-neighbour distance vs an unshifted control
from sklearn.neighbors import NearestNeighbors
M=lambda months: np.log1p(al[[f"m{i}_{s}" for i in months for s in stats]].clip(lower=0).to_numpy(float))
newer, older = M(range(1,6)), M(range(2,7))   # a later snapshot's m2..m6 == an earlier one's m1..m5
rng=np.random.default_rng(0); q=rng.choice(len(al),3000,replace=False)
nn=NearestNeighbors(n_neighbors=2).fit(newer)
d_shift=nn.kneighbors(older[q],1)[0][:,0]          # shifted match distance
d_same=nn.kneighbors(newer[q],2)[0][:,1]           # nearest *other* row, same months (control)
print("median NN dist  shifted=%.3f  control=%.3f" % (np.median(d_shift), np.median(d_same)))
print("share of shifted dists < 10%% of control median: %.4f" % (d_shift < 0.1*np.median(d_same)).mean())
