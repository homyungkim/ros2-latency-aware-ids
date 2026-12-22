"""Fully nested evaluation of the cascade: the complete selection procedure of the paper (MI + SHAP ranking, 30 trials on all
features, choice of k, 50 trials on the selected features, latency-aware pick) is repeated inside each outer training fold.
Same numbers of trials as in the paper; three inner splits per trial. Seed-0 outer folds; the outer test fold is used once, for the final score. Usage: python nested_full.py edge|rosids|rospace"""
from base import *
import optuna, shap
from imblearn.over_sampling import SMOTE
from sklearn.feature_selection import mutual_info_classif
optuna.logging.set_verbosity(optuna.logging.WARNING)
d = sys.argv[1]; TEST = len(sys.argv) > 2 and sys.argv[2] == "test"                             # short run of one fold to check that everything works
NA, NB, NI = (2, 2, 1) if TEST else (30, 50, 3)
TUNE_MAX, PI, DELTA = 100_000, 0.9, 0.005; KC = [10, 15, 20, 30]
DEF = dict(d1=4, n1=60, lr1=0.1, d2=6, n2=200, rho=0.995)
X, y, ben, K, T = load(d); le = LabelEncoder().fit(y); Y = le.transform(y); B = int(le.transform([ben])[0]); cols = list(X.columns); V = X.to_numpy(np.float32)
def smote(A, t):                                                                     # same rule as smote_for() in the notebook
    n = np.bincount(t); g = {c: 20000 for c, q in enumerate(n) if 6 <= q < 20000}
    if not g: return A, t
    return SMOTE(sampling_strategy=g, k_neighbors=max(1, min(5, min(n[c] for c in g) - 1)), random_state=0).fit_resample(A, t)
def inner(sp, ix, p, sm):
    S, fb, fa, k2 = [], [], [], []
    for a, b in sp:
        A, Ya = V[a][:, ix], Y[a]
        if sm: A, Ya = smote(A, Ya)
        c = Cas(B, 0, **p).fit(A, Ya); q = c.predict(V[b][:, ix]); m = Y[b] == B
        S.append(f1_score(Y[b], q, average="macro")); fb.append(c.fb[m].mean()); fa.append(c.fb[~m].mean()); k2.append(len(c.inv))
    return np.mean(S), np.mean(fb), np.mean(fa), np.mean(k2)
def tune(sp, ix, n):
    def obj(t):
        p = dict(d1=t.suggest_categorical("d1", [3, 4, 5]), n1=t.suggest_int("n1", 20, 100), lr1=t.suggest_float("lr1", 0.03, 0.3, log=True),
                 d2=t.suggest_int("d2", 3, 8), n2=t.suggest_int("n2", 50, 300), rho=t.suggest_categorical("rho", [0.95, 0.98, 0.99, 0.995, 0.999]))
        f, b, a, k = inner(sp, ix, p, t.suggest_categorical("smote", [True, False]))
        t.set_user_attr("cost", float(p["n1"] * p["d1"] + (PI * b + (1 - PI) * a) * p["n2"] * p["d2"] * k)); return float(f)
    s = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
    for sm in (False, True): s.enqueue_trial({**DEF, "smote": sm})
    s.optimize(obj, n_trials=n); best = max(t.value for t in s.trials)
    t = min((t for t in s.trials if t.value >= best - DELTA), key=lambda t: (t.user_attrs["cost"], -t.value)); p = dict(t.params); sm = p.pop("smote"); return p, sm, t.value
def rank(a):
    a = np.random.default_rng(0).choice(a, min(len(a), 50000), replace=False); mi = mutual_info_classif(V[a], Y[a], random_state=0)
    m = lgb.LGBMClassifier(n_estimators=200, reg_lambda=1.0, verbose=-1, random_state=0, n_jobs=NJ).fit(V[a], Y[a])
    s = np.abs(np.array(shap.TreeExplainer(m).shap_values(V[a[:5000]]))); ax = [i for i, n in enumerate(s.shape) if n == len(cols)][-1]
    s = s.mean(axis=tuple(i for i in range(s.ndim) if i != ax)); return np.argsort(pd.Series(-mi).rank().values + pd.Series(-s).rank().values, kind="stable")
out = f"nested_full_{d}.csv"; R = pd.read_csv(out).to_dict("records") if os.path.exists(out) and not TEST else []
for f, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(X, Y)):
    if any(r["fold"] == f for r in R): continue                                  # finished folds are kept after an interruption
    t0 = time.time(); sp = []
    for a, b in list(StratifiedKFold(5, shuffle=True, random_state=100).split(tr, Y[tr]))[:NI]:
        a, b = tr[a], tr[b]
        if len(a) > TUNE_MAX: a = train_test_split(a, train_size=TUNE_MAX, stratify=Y[a], random_state=0)[0]
        sp.append((a, b))
    r = rank(sp[0][0]); allf = np.arange(len(cols)); pa, sa, fall = tune(sp, allf, NA); print(d, f, "stage A", round(fall, 4), f"{(time.time()-t0)/60:.1f} min", flush=True)
    ks = {k: inner(sp, r[:k], pa, sa)[0] for k in KC if k < len(cols)}; ks[len(cols)] = fall; k = min(k for k, v in ks.items() if v >= fall - DELTA); ix = r[:k]
    p, sm, val = tune(sp, ix, NB); A, Ya = (smote(V[tr][:, ix], Y[tr]) if sm else (V[tr][:, ix], Y[tr]))
    s = sc(Y[te], Cas(B, 0, **p).fit(A, Ya).predict(V[te][:, ix]), B); q = [cols.index(c) for c in K["features"]]
    s0 = sc(Y[te], Cas(B, 0, **T["best_params"]).fit(V[tr][:, q], Y[tr]).predict(V[te][:, q]), B)
    R.append(dict(dataset=d, fold=f, nested_f1=s[0], nested_far=s[1], paper_f1=s0[0], paper_far=s0[1], k=k, shared=len(set(ix) & set(q)), smote=sm, inner_f1=val * 100, **p, minutes=round((time.time() - t0) / 60, 1)))
    if not TEST: pd.DataFrame(R).to_csv(out, index=False)
    print(R[-1], flush=True)
    if TEST: break
z = pd.DataFrame(R); print(d, "nested %.2f +- %.2f | paper settings %.2f +- %.2f" % (z.nested_f1.mean(), z.nested_f1.std(), z.paper_f1.mean(), z.paper_f1.std()))
