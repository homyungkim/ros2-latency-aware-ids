"""Mean cost of the cascade and of its Stage 2 model used alone, as a function of the benign share (one core)."""
import sys, time
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
D = sys.argv[1] if len(sys.argv) > 1 else "/results/fair"; N = 50000; R = []
for d in ("edge", "rosids"):
    z = np.load(f"{D}/{d}.npz"); tau = float(z["tau"]); s1 = lgb.Booster(model_file=f"{D}/{d}_s1.txt"); m = {}
    for k in ("s2", "single"): m[k] = xgb.Booster(model_file=f"{D}/{d}_{k}.ubj"); m[k].set_param({"nthread": 1})
    def cascade(x):
        if s1.predict(x, num_threads=1)[0] >= tau: m["s2"].inplace_predict(x)
    for name, f in (("Proposed cascade", cascade), ("Stage 2 model alone", m["single"].inplace_predict)):
        r = dict(dataset=d, model=name)
        for part in ("benign", "attack"):
            A = np.ascontiguousarray(z[part], np.float32); q = np.random.default_rng(0).integers(0, len(A), N + 500); T = []
            for i in q:
                x = A[i:i + 1]; t = time.perf_counter_ns(); f(x); T.append(time.perf_counter_ns() - t)
            T = np.array(T[500:]) / 1e3; r.update({f"{part}_mean_us": T.mean(), f"{part}_p99_us": np.quantile(T, .99)})
        for share in (.5, .9, .99): r[f"mean_us_benign_{share}"] = share * r["benign_mean_us"] + (1 - share) * r["attack_mean_us"]
        R.append(r); print(r, flush=True)
pd.DataFrame(R).to_csv(f"{D}/latency_fair.csv", index=False)
