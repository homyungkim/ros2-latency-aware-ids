"""Exploratory analysis added after the main results were known: alert if the cascade OR a packet-rate threshold fires.
Usage: python hybrid.py --data ros2_windows.parquet --online results/online --out results"""
import argparse, glob, os, warnings
import numpy as np, pandas as pd
from cascade_def import Cascade
from features import FEATURES
from train_ros2 import RateRule
warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--online"); ap.add_argument("--out", required=True); a = ap.parse_args()
df = pd.read_parquet(a.data); cls = ["benign"] + sorted(set(df.y) - {"benign"})
X, y = df[FEATURES].to_numpy(np.float32), df.y.map({c: i for i, c in enumerate(cls)}).to_numpy()
rep, lvl, atk = df.rep.to_numpy(), df.level.to_numpy(), df.attack.to_numpy(); last = np.unique(rep)[-1]; ben = (atk == "none") & (rep == last)
folds = [("P1", str(h), rep != h, rep == h) for h in np.unique(rep)] \
    + [("P2", l, (lvl != l) & (rep != last), (lvl == l) | ben) for l in ("low", "mid", "high")] \
    + [("P3", c, (atk != c) & (rep != last), (atk == c) | ben) for c in cls[1:]]           # same splits as train_ros2.py
R = []
for p, f, tr, te in folds:
    c = Cascade(benign=0, rho=0.995, d1=4, n1=60, lr1=0.1, d2=6, n2=100, tau_cap=0.5).fit(X[tr], y[tr]).predict(X[te]) > 0
    r = RateRule().fit(X[tr], y[tr]).predict(X[te]) > 0; q = y[te] > 0
    for n, z in (("Cascade", c), ("Rate threshold", r), ("Cascade or rate threshold", c | r)):
        R.append(dict(protocol=p, fold=f, detector=n, detection_rate=z[q].mean() * 100, far=z[~q].mean() * 100))
R = pd.DataFrame(R); R.to_csv(f"{a.out}/hybrid_folds.csv", index=False)
S = R.groupby(["protocol", "detector"])[["detection_rate", "far"]].agg(["mean", "std"]); S.to_csv(f"{a.out}/hybrid_summary.csv"); print(S.round(2))
print(R[R.protocol == "P3"].pivot(index="fold", columns="detector", values=["detection_rate", "far"]).round(1))
if a.online:                                                  # replay of the logged online windows; threshold from all training runs
    th = float(RateRule().fit(X, y).th); print("threshold", FEATURES[0], th); O = []
    for f in sorted(glob.glob(f"{a.online}/*_alerts.csv")):
        d = pd.read_csv(f); b = d[d.peer != "172.30.7.13"]
        O.append(dict(tag=os.path.basename(f)[:-11], benign=len(b), cascade=int((b.label != "benign").sum()), either=int(((b.label != "benign") | (b.pkts_in > th)).sum())))
    O = pd.DataFrame(O); O.to_csv(f"{a.out}/hybrid_online.csv", index=False); print(O[["benign", "cascade", "either"]].sum())
