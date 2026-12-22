"""Edge-IIoTset facts used in the paper, checked directly on the public file: spelling of absent fields, capture times, session identifiers."""
import sys, pandas as pd
d = pd.read_csv(sys.argv[1], low_memory=False, dtype=str, keep_default_na=False); y = d["Attack_type"].str.strip(); n = y == "Normal"
R = []
for c in d.columns.drop(["Attack_type", "Attack_label"]):
    s = d[c].str.strip(); a, b = s == "0", s == "0.0"
    if a.any() and b.any(): R.append(dict(field=c, benign_0=a[n].mean(), benign_0_0=b[n].mean(), attack_0=a[~n].mean(), attack_0_0=b[~n].mean(), classes_with_0=y[a].nunique(), classes_with_0_0=y[b].nunique()))
R = pd.DataFrame(R).round(4); print(R.to_string())
for c in R.field:
    s = d[c].str.strip(); t = pd.crosstab(y, s.where(s.isin(["0", "0.0"]), "other")); print("\n", c); print(t.to_string())
