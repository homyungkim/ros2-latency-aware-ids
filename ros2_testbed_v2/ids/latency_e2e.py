"""Preprocessing + inference per record for the models of the first submission, one core, batch size 1.
"framework": pandas + scikit-learn ColumnTransformer; "direct": the same fitted mapping without framework calls.
The two paths are compared on every record before timing."""
import os, sys, time, warnings
import joblib, numpy as np, pandas as pd, __main__
from cascade_def import Cascade
warnings.filterwarnings("ignore"); __main__.Cascade = Cascade
def signed_log1p(a): return np.sign(a) * np.log1p(np.abs(a))
__main__.signed_log1p = signed_log1p
ROOT, OUT = (sys.argv + ["/models", "/results"][len(sys.argv) - 1:])[1:3]
N = int(os.environ.get("LAT_N", 100000))


class DirectPre:
    def __init__(self, pre):
        (_, cat, cc), (_, num, nc) = pre.transformers_[:2]
        assert [n for n, _ in num.steps] == ["imp"], "unexpected numeric step"
        self.cc, self.nc, self.med = list(cc), list(nc), [float(v) for v in num.named_steps["imp"].statistics_]
        self.mode = list(cat.named_steps["imp"].statistics_) if self.cc else []
        self.maps = [{v: float(i) for i, v in enumerate(c)} for c in cat.named_steps["enc"].categories_] if self.cc else []

    def __call__(self, r):
        o = []
        for c, m, d in zip(self.cc, self.maps, self.mode):
            v = r[c]; o.append(m.get(d if v is None or v != v else v, -1.0))
        for c, d in zip(self.nc, self.med):
            v = r[c]; o.append(d if v is None or v != v else v)
        return np.array([o], dtype=np.float32)


def native(clf):
    if hasattr(clf, "s1_"):
        a, b, t = clf.s1_.booster_, clf.s2_.get_booster(), clf.tau_; b.set_param({"nthread": 1, "device": "cpu"})
        def f(x):
            if a.predict(x, num_threads=1)[0] >= t: b.inplace_predict(x)
        return f
    if hasattr(clf, "get_booster"):
        b = clf.get_booster(); b.set_param({"nthread": 1, "device": "cpu"}); return b.inplace_predict
    b = clf.booster_; return lambda x: b.predict(x, num_threads=1)


rows = []
for d, sub in (("edge", "edge_v13"), ("rosids", "rosids")):
    base = f"{ROOT}/{sub}/models/{d}_"; X = pd.read_parquet(base + "latency_test_records.parquet"); rec = X.to_dict("records")
    ids = np.random.default_rng(0).integers(0, len(rec), N)
    for name, fn in (("Proposed cascade", "cascade_pipeline"), ("XGBoost", "XGBoost"), ("LightGBM", "LightGBM")):
        p = joblib.load(f"{base}{fn}.joblib"); pre, clf = p.named_steps["pre"], p.named_steps["clf"]
        dp, f = DirectPre(pre), native(clf)
        same = np.array_equal(np.asarray(pre.transform(X), np.float32), np.vstack([dp(r) for r in rec]), equal_nan=True)
        assert same, "direct preprocessing differs from the fitted pipeline"
        for path, n in (("framework", N // 20), ("direct", N)):
            T = np.empty((n, 2))
            for k in range(-500, n):
                r = rec[ids[k]]; t0 = time.perf_counter_ns()
                x = dp(r) if path == "direct" else np.ascontiguousarray(pre.transform(pd.DataFrame([r], columns=X.columns)), np.float32)
                t1 = time.perf_counter_ns(); f(x); t2 = time.perf_counter_ns()
                if k >= 0: T[k] = t1 - t0, t2 - t0
            T /= 1e3
            rows.append(dict(dataset=d, model=name, path=path, pre_p50_us=np.median(T[:, 0]), total_mean_us=T[:, 1].mean(),
                             total_p50_us=np.median(T[:, 1]), total_p99_us=np.quantile(T[:, 1], .99), records_checked=len(X)))
            print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/latency_e2e.csv", index=False)
