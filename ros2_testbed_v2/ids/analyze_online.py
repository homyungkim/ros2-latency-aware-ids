"""Summarise online runs: detection, delay, false alarms, CPU, dropped packets and control timing."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
src, out = sys.argv[1], sys.argv[2]; A = "172.30.7.13"; R = []
for p in sorted(glob.glob(f"{src}/*_meta.json")):
    m = json.load(open(p, encoding="utf-8-sig")); b = p[:-10]; r = dict(tag=m["tag"], cond=m["cond"], attack=m["attack"], rep=m["rep"])
    c = f"{src}/{m['cond']}-{m['attack']}_run{m['rep']}_summary.json"
    if os.path.exists(c):
        j = json.load(open(c)); r.update({k: j[k] for k in ("sigma_J_ms", "p99_ms", "misses_per_min", "rmse_rad", "rtf", "valid")})
    if os.path.exists(b + "_ids.json"):
        j = json.load(open(b + "_ids.json")); r.update({k: j[k] for k in ("cpu_percent", "dropped", "packets", "mean_packet_us", "decision_p99_us")})
        d = pd.read_csv(b + "_alerts.csv"); ben = d[d.peer != A]; r["far"] = (ben.label != "benign").mean(); r["false_alerts"] = int((ben.label != "benign").sum())
        if m["attack"] != "none":
            t0 = float(open(b + "_attack_start.txt").read().split()[0]); at = d[(d.peer == A) & (d.window >= t0 - .5)]
            hit = at[at.label != "benign"]; r["window_detection"] = (at.label != "benign").mean() if len(at) else np.nan
            r["exact_class"] = (at.label == m["attack"]).mean() if len(at) else np.nan
            r["detected"] = len(hit) > 0; r["delay_s"] = hit.decided.min() - t0 if len(hit) else np.nan
    R.append(r)
D = pd.DataFrame(R); D.to_csv(f"{out}/online_runs.csv", index=False)
D["valid"] = D.valid.astype("boolean").fillna(False).astype(bool); print("invalid runs:", D[~D.valid].tag.tolist())
V = D[D.valid]; num = [c for c in V.select_dtypes("number").columns if c != "rep"]
S = V.groupby(["cond", "attack"])[num].agg(["mean", "std", "count"]); S.to_csv(f"{out}/online_summary.csv"); print(S.T.to_string())
if "detected" in V: print(V[V.attack != "none"].groupby(["cond", "attack"]).agg(detected=("detected", "sum"), runs=("tag", "count"), delay=("delay_s", "median")))
for x, y, k in (("C0", "C1", "none"), ("C2", "C3", "udpflood")):
    for q in ("sigma_J_ms", "p99_ms", "misses_per_min"):
        u, v = V[(V.cond == x) & (V.attack == k)][q].dropna(), V[(V.cond == y) & (V.attack == k)][q].dropna()
        if len(u) and len(v): print(f"{x} vs {y} {q}: p={mannwhitneyu(u, v, alternative='two-sided').pvalue:.3f}")
