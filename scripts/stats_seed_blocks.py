"""Friedman + Nemenyi tests with seeds as blocks (Section V-F, Section VI-A).

Fold scores are averaged within each seed, because the five folds of one seed share
most of their training data; the five seeds are then the blocks.
Reads results/<ds>_E1_folds.csv and results/<ds>_DL_folds.csv and writes
results/stats_seed_blocks.csv and results/<ds>_nemenyi.csv.
Usage: python scripts/stats_seed_blocks.py
"""
import pandas as pd
import scikit_posthocs as sp
from scipy.stats import friedmanchisquare

TREES = ["Decision tree", "Random forest", "XGBoost", "LightGBM", "Proposed cascade"]
rows = []
for ds in ["edge", "rosids", "rospace"]:
    e = pd.concat([pd.read_csv(f"results/{ds}_E1_folds.csv"), pd.read_csv(f"results/{ds}_DL_folds.csv")])
    for scope, d in [("all 9 models", e), ("5 tree models", e[e.model.isin(TREES)])]:
        ps = d.groupby(["seed", "model"])["macro_f1"].mean().unstack()
        chi2, p = friedmanchisquare(*[ps[c] for c in ps.columns])
        rows.append(dict(dataset=ds, models=scope, n_blocks=len(ps), friedman_chi2=round(chi2, 3), p=p))
        if scope == "5 tree models":
            nm = sp.posthoc_nemenyi_friedman(ps.values)
            nm.index = nm.columns = ps.columns
            nm.to_csv(f"results/{ds}_nemenyi.csv")
    # fold-wise FAR comparison of the cascade with the two best single models
    c = e[e.model == "Proposed cascade"].set_index(["seed", "fold"])
    for m in ["XGBoost", "LightGBM"]:
        o = e[e.model == m].set_index(["seed", "fold"])
        print(f"{ds}: cascade FAR lower than {m} in {(c.far < o.far).sum()}/{len(c)} folds")
out = pd.DataFrame(rows)
out.to_csv("results/stats_seed_blocks.csv", index=False)
print(out.to_string(index=False))
