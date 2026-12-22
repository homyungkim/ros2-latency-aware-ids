"""ROS 2-native evaluation. Every split is made between RUNS, never between windows of one run.
P1  leave-one-repetition-out     (all classes and intensities seen in training)
P2  leave-one-intensity-out      (attack intensity unseen in training)
P3  leave-one-attack-out         (attack type unseen; binary detection rate)
Then the deployment models are fitted on all collected runs; online runs are recorded afterwards and never used here."""
import argparse, json, os, time, warnings
import joblib, numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier
from cascade_def import Cascade
from features import FEATURES
warnings.filterwarnings("ignore")


class XGB:                                             # tolerates folds in which a class is absent
    def __init__(self, n=200): self.n = n

    def fit(self, X, y):
        self.c = np.unique(y)
        self.m = xgb.XGBClassifier(n_estimators=self.n, max_depth=6, learning_rate=0.1, tree_method="hist", n_jobs=-1,
                                   random_state=0).fit(X, np.searchsorted(self.c, y)); return self

    def predict(self, X): return self.c[self.m.predict(X).astype(int)]


class RateRule:                                        # simplest alternative: packet-rate threshold per peer
    def fit(self, X, y): self.th = np.quantile(X[y == 0, 0], 0.999); return self

    def predict(self, X): return (X[:, 0] > self.th).astype(int)


def models():
    return {"Rate threshold": RateRule(),
            "Decision tree": DecisionTreeClassifier(random_state=0, min_samples_leaf=3),
            "Random forest": RandomForestClassifier(200, n_jobs=-1, random_state=0),
            "XGBoost": XGB(),
            "Stage 2 model alone": XGB(100),           # size-matched single model, same settings as Stage 2
            "LightGBM": lgb.LGBMClassifier(n_estimators=200, random_state=0, verbose=-1, reg_lambda=1.0),
            "Cascade (eq. 4 threshold)": Cascade(benign=0, rho=0.995, d1=4, n1=60, lr1=0.1, d2=6, n2=100),
            "Proposed cascade": Cascade(benign=0, rho=0.995, d1=4, n1=60, lr1=0.1, d2=6, n2=100, tau_cap=0.5)}   # cap fixed before data collection


def score(y, p, name, k):
    atk = y > 0
    r = {"detection_rate": float((p[atk] > 0).mean()) if atk.any() else None,
         "far": float((p[~atk] > 0).mean()) if (~atk).any() else None}
    r["macro_f1"] = None if name == "Rate threshold" else float(f1_score(y, p, average="macro", labels=range(k), zero_division=0))
    return r


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.read_parquet(a.data)
    cls = ["benign"] + sorted(set(df.y) - {"benign"}); code = {c: i for i, c in enumerate(cls)}
    X, y = df[FEATURES].to_numpy(np.float32), df.y.map(code).to_numpy()
    if a.smoke:                                         # one repetition only: check that fitting, export and loading work
        for n, m in models().items(): m.fit(X, y); print(n, "ok", float(np.mean(np.asarray(m.predict(X)) == y)))
        joblib.dump(dict(model=m, classes=cls, features=FEATURES), f"{a.out}/ros2_cascade.joblib"); print(df.groupby("y").size()); return
    rep, lvl, atk = df.rep.to_numpy(), df.level.to_numpy(), df.attack.to_numpy()
    res, per = [], []

    def run(proto, fold, tr, te, keep_model=False):
        for n, m in models().items():
            m.fit(X[tr], y[tr]); p = np.asarray(m.predict(X[te]))
            r = score(y[te], p, n, len(cls)); r.update(protocol=proto, fold=str(fold), model=n)
            if "ascade" in n:
                f = m.s1_.predict_proba(X[te])[:, 1] >= m.tau_
                r["forward_benign"] = float(f[y[te] == 0].mean())
            res.append(r)
            if proto == "P1" or proto == "P2":
                for c, i in code.items():
                    q = y[te] == i
                    if q.any(): per.append(dict(protocol=proto, fold=str(fold), model=n, cls=c, n=int(q.sum()),
                                                recall_exact=float((p[q] == i).mean()), detected=float((p[q] > 0).mean())))
    for r in np.unique(rep): run("P1", r, rep != r, rep == r)
    reps = np.unique(rep); hold = reps[-1]
    for l in sorted(set(lvl) - {"none"}):               # benign test data: last repetition, removed from training
        run("P2", l, (lvl != l) & (rep != hold), (lvl == l) | ((rep == hold) & (atk == "none")))
    for c in cls[1:]:
        run("P3", c, (atk != c) & (rep != hold), (atk == c) | ((rep == hold) & (atk == "none")))
    R = pd.DataFrame(res); R.to_csv(f"{a.out}/ros2_folds.csv", index=False)
    pd.DataFrame(per).to_csv(f"{a.out}/ros2_perclass.csv", index=False)
    S = R.groupby(["protocol", "model"])[["macro_f1", "detection_rate", "far", "forward_benign"]].agg(["mean", "std"])
    S.to_csv(f"{a.out}/ros2_summary.csv"); print((S * 100).round(2).to_string())

    lat = []
    rng = np.random.default_rng(0); q = X[rng.integers(0, len(X), 20000)]
    for n, m in models().items():
        m.fit(X, y)
        if n == "Proposed cascade":
            joblib.dump(dict(model=m, classes=cls, features=FEATURES), f"{a.out}/ros2_cascade.joblib")
            b1, s2 = m.s1_.booster_, m.s2_.get_booster(); s2.set_param({"nthread": 1})
            def f(x): 
                if b1.predict(x, num_threads=1)[0] >= m.tau_: s2.inplace_predict(x)
        elif n in ("XGBoost", "Stage 2 model alone"):
            b = m.m.get_booster(); b.set_param({"nthread": 1}); f = b.inplace_predict
        elif n == "LightGBM":
            b = m.booster_; f = lambda x, b=b: b.predict(x, num_threads=1)
        else: continue
        T = np.empty(len(q))
        for i in range(len(q)):
            x = q[i:i + 1]; t0 = time.perf_counter_ns(); f(x); T[i] = (time.perf_counter_ns() - t0) / 1e3
        lat.append(dict(model=n, mean_us=T.mean(), p50_us=np.median(T), p99_us=np.quantile(T, .99)))
    pd.DataFrame(lat).to_csv(f"{a.out}/ros2_inference_latency.csv", index=False); print(pd.DataFrame(lat).round(1))
    json.dump(dict(rows=len(df), runs=int(df.tag.nunique()), classes=df.y.value_counts().to_dict()), open(f"{a.out}/ros2_dataset.json", "w"), indent=1)


if __name__ == "__main__":
    main()
