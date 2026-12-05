# %% [markdown]
# # Deep-learning baselines for Edge-IIoTset (v13 protocol, GPU)
#
# Second part of `ids_experiments_v13` for Edge-IIoTset: MLP, 1D-CNN, CNN-LSTM and a small Transformer on the k* = 10
# features selected by the ML part (`results/edge_kstar.json`), over 5 seeds x 5 folds, plus the ONNX export of the
# 1D-CNN (FP32 and INT8) for the latency measurement. Select a GPU accelerator and run all cells.
# Output: `results_dl/edge_DL_folds.csv`, `results_dl/models/edge_cnn_*.onnx`.

# %% Settings ---------------------------------------------------------------
import os, re, glob, json, time, warnings
DATASET = "edge"          # this notebook is for Edge-IIoTset only; "edge" (Edge-IIoTset) | "rosids" (ROSIDS23) | "rospace" (ROSPaCe)
QUICK = os.environ.get("IDS_QUICK") == "1"             # True: 1 seed x 3 folds on a 20% sample, to check the pipeline end to end (~5-10 min)
SEEDS = [0, 1, 2, 3, 4]
N_FOLDS = 5
SMOTE_TARGET = 20000      # minority classes are oversampled up to this many training records (training fold only)
ROSPACE_MAX_ROWS = 700_000  # cap for ROSPaCe; the uploaded stratified sample (~631k rows) is used whole
K_CANDIDATES = [10, 15, 20, 30]
DELTA = 0.005             # tolerated macro-F1 loss when choosing k (eq. 3)
DELTA_TUNE = 0.005        # tolerated inner macro-F1 loss when choosing the cheapest configuration (latency-aware tuning)
PI_DEPLOY = 0.9           # benign share assumed for the expected-latency proxy during tuning (normal operation)
RHO = 0.995               # Stage 1 recall target (eq. 4)
OUT = os.environ.get("IDS_OUT", "/kaggle/working/results_dl")
INPUT_ROOT = os.environ.get("IDS_INPUT", "/kaggle/input")
print("ids_experiments v13 (Edge-IIoTset session identifiers removed; Kuo & Wu baseline) | DATASET =", DATASET)

import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
os.makedirs(OUT, exist_ok=True)
os.makedirs(f"{OUT}/models", exist_ok=True)
if QUICK:
    SEEDS, N_FOLDS = [0], 3

# %% Dataset configuration --------------------------------------------------
# Identifier / environment-specific fields removed in the leakage-free protocol (Section IV-A).
CONFIG = {
    "edge": dict(
        file_pattern="**/ML-EdgeIIoT-dataset.csv",          # ML subset released by the authors
        label="Attack_type", binary_label="Attack_label", benign="Normal",
        drop_ids=["frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
                  "http.file_data", "http.request.full_uri", "icmp.transmit_timestamp", "http.request.uri.query",
                  "tcp.options", "tcp.payload", "tcp.srcport", "tcp.dstport", "udp.port", "mqtt.msg",
                  # session identifiers kept by the dataset authors' drop list (Kim, companion audit): their values
                  # are set by session state, and 60% of the deduplicated records differ only in them
                  "tcp.ack_raw", "tcp.checksum", "icmp.checksum", "udp.stream"],
        id_regex=None),
    "rosids": dict(
        file_pattern="**/*.csv", label=None, binary_label=None, benign=None,   # label column auto-detected
        drop_ids=["Flow ID", "Src IP", "Dst IP", "Src Port", "Timestamp"],
        id_regex=r"(?i)^(flow[ _]?id|src[ _]?ip|dst[ _]?ip|src[ _]?port|timestamp)$"),
    "rospace": dict(
        file_pattern="**/*.csv", label="attack", binary_label=None, benign="observe",   # 'observe' = normal operation
        # drop payloads, raw TCP options, link-layer identifier and verbose Wireshark text (high-cardinality,
        # memorizable or session-specific); keep src_topic / msg_type, which are legitimate ROS 2 protocol features
        drop_ids=["timestamp", "Tcp_TimeWait", "layers.tcp.tcp.payload", "layers.tcp.tcp.options",
                  "layers.sll.sll.unused", "msg_data",
                  "layers.tcp.tcp.flags_tree.tcp.flags.syn_tree._ws.expert._ws.expert.message"],
        id_regex=r"(?i)(time|timestamp|^ip|_ip$|host|mac|addr|payload|\.options$|\.unused$|expert\.message|^msg_data$)"),
}
cfg = CONFIG[DATASET]

# %% Load -------------------------------------------------------------------
files = sorted(glob.glob(os.path.join(INPUT_ROOT, cfg["file_pattern"]), recursive=True))
print("found files:", files[:10], "..." if len(files) > 10 else "")
assert files, "No CSV found: add the dataset to this notebook (Add Input) and check file_pattern."


def read_any(path, nrows=None):
    # Copy to local disk first and parse with the pyarrow engine: reading the full CSV straight from
    # /kaggle/input with the C engine hung or killed the kernel in testing (2026-11 Kaggle image).
    import shutil
    local = os.path.join("/tmp", re.sub(r"[^\w.]", "_", os.path.relpath(path, INPUT_ROOT)))
    if not os.path.exists(local):
        shutil.copy(path, local)
    if nrows is None:
        try:
            return pd.read_csv(local, engine="pyarrow")
        except Exception as e:
            print("pyarrow engine failed, falling back to the C engine:", str(e)[:200])
    return pd.read_csv(local, low_memory=False, nrows=nrows)


if DATASET == "rospace":
    parts, per_file = [], max(1, ROSPACE_MAX_ROWS // max(1, len(files)))
    for f in files:
        d = read_any(f)
        parts.append(d.sample(min(len(d), per_file), random_state=0))
    raw = pd.concat(parts, ignore_index=True)
else:
    raw = pd.concat([read_any(f) for f in files], ignore_index=True) if len(files) > 1 else read_any(files[0])
raw.columns = [c.strip() for c in raw.columns]
print(raw.shape)

# label detection for datasets whose label column name varies by release
if cfg["label"] is None:
    cands = [c for c in raw.columns if c.lower() in ("label", "class", "attack", "attack_type", "category", "is_attack")]
    assert cands, f"Set cfg['label'] manually; columns: {list(raw.columns)[:40]}"
    cfg["label"] = cands[0]
y_raw = raw[cfg["label"]].astype(str).str.strip()
if cfg["benign"] is None:
    cfg["benign"] = next((v for v in y_raw.unique() if v.lower() in ("benign", "normal", "0", "false")), y_raw.value_counts().index[0])
print("label:", cfg["label"], "| benign class:", cfg["benign"])
print(y_raw.value_counts())

if QUICK:
    raw = raw.groupby(y_raw, group_keys=False).apply(lambda d: d.sample(frac=0.2, random_state=0)).reset_index(drop=True)
    y_raw = raw[cfg["label"]].astype(str).str.strip()

# %% Leakage-free preprocessing (Section IV-A) -------------------------------
label_cols = {cfg["label"]} | ({cfg["binary_label"]} if cfg["binary_label"] else set())
id_cols = [c for c in raw.columns if c in cfg["drop_ids"] or (cfg["id_regex"] and re.search(cfg["id_regex"], c))]
id_cols = [c for c in id_cols if c not in label_cols]
print("identifier fields removed:", id_cols)
NET_IDS = [c for c in id_cols if re.search(r"(?i)(src_host|dst_host|proto_ipv4|src[ _]?ip|dst[ _]?ip|ip\.src|ip\.dst|port|_ip$|^ip_|addr|mac)", c)
           and not re.search(r"(?i)(time|payload|uri|file_data|msg|options)", c)]
print("network identifiers retained in L1:", NET_IDS)


def canonical_str(col):
    """String form of a categorical column with numeric spellings unified ("0", "0.0" -> "0.0").
    Edge-IIoTset writes an absent protocol field as "0" in the normal-traffic capture and "0.0" in the attack
    captures, so the raw spelling alone reveals the label (serialisation artifact, Galal 2026, arXiv:2608.15761)."""
    s = col.astype(str).str.strip()
    num = pd.to_numeric(s, errors="coerce")
    return s.where(num.isna(), num.astype(float).map(repr))


def make_xy(df, keep_ids=(), dedup=True, canon=True):
    """keep_ids: identifier fields to retain (L1 leakage configuration); all others in id_cols are removed.
    canon=False keeps the raw spelling of categorical values (configuration without canonicalization, Table X)."""
    X = df.drop(columns=[c for c in label_cols if c in df.columns])
    X = X.drop(columns=[c for c in id_cols if c in X.columns and c not in set(keep_ids)])
    y = df[cfg["label"]].astype(str).str.strip()
    X = X.replace([np.inf, -np.inf], np.nan)
    const = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    X = X.drop(columns=const)
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = canonical_str(X[c]) if canon else X[c].astype(str).str.strip()   # mixed-type columns become one string category
    n0 = len(X)
    if dedup:
        dup = pd.concat([X, y.rename("__y")], axis=1).duplicated()
        X, y = X[~dup].reset_index(drop=True), y[~dup].reset_index(drop=True)
    return X, y, n0


X, y, n_before = make_xy(raw)
print(f"records: {n_before} -> {len(X)} after deduplication; features: {X.shape[1]}")
cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
num_cols = [c for c in X.columns if c not in cat_cols]
print("categorical:", cat_cols)
json.dump({"dataset": DATASET, "records_raw": int(n_before), "records_used": int(len(X)), "features": int(X.shape[1]),
           "removed_ids": id_cols, "classes": y.value_counts().to_dict()}, open(f"{OUT}/{DATASET}_data_summary.json", "w"), indent=1)

# %% Pipeline components ----------------------------------------------------
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score, matthews_corrcoef, accuracy_score, precision_recall_fscore_support, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import lightgbm as lgb
import xgboost as xgb
# L2 leaf regularization for every LightGBM model. Without it, LightGBM's default (lambda = 0) diverged on
# Edge-IIoTset when SMOTE was not used: leaf values exploded (raw scores ~1e6) and macro-F1 fell to 0.1-0.4 in
# about half of the folds. XGBoost uses lambda = 1 by default, so this also aligns the two libraries.
LGB_L2 = 1.0

try:
    import torch
    GPU = torch.cuda.is_available()
except Exception:
    GPU = False
print("GPU available:", GPU)

le = LabelEncoder().fit(y)
Y = le.transform(y)
BENIGN = int(le.transform([cfg["benign"]])[0])
CLASSES = list(le.classes_)


def signed_log1p(a):
    return np.sign(a) * np.log1p(np.abs(a))


def preprocessor(cols_cat, cols_num, scale=False):
    # scale=True (neural networks): signed log1p for heavy-tailed flow statistics, then standardization
    from sklearn.preprocessing import FunctionTransformer
    num = [("imp", SimpleImputer(strategy="median"))] + (
        [("log", FunctionTransformer(signed_log1p)), ("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cols_cat),
        ("num", Pipeline(num), cols_num)], remainder="drop")


def smote_for(y_train):
    counts = np.bincount(y_train)
    strategy = {c: SMOTE_TARGET for c, n in enumerate(counts) if 6 <= n < SMOTE_TARGET}
    if not strategy:
        return "passthrough"
    k = max(1, min(5, min(counts[c] for c in strategy) - 1))
    return SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=0)


def metrics(y_true, y_pred):
    benign_mask = y_true == BENIGN
    far = float(np.mean(y_pred[benign_mask] != BENIGN)) if benign_mask.any() else np.nan
    return dict(macro_f1=f1_score(y_true, y_pred, average="macro"), far=far,
                mcc=matthews_corrcoef(y_true, y_pred), acc=accuracy_score(y_true, y_pred))


# %% Cascaded detector (Section IV-C) ----------------------------------------
from sklearn.base import BaseEstimator, ClassifierMixin


class Cascade(BaseEstimator, ClassifierMixin):
    """Stage 1: compact binary LightGBM on all inputs; Stage 2: multi-class model on inputs with p >= tau.
    tau = max{tau : recall_attack(tau) >= rho} on an internal validation split (eq. 4)."""

    def __init__(self, benign=0, rho=RHO, d1=4, n1=80, lr1=0.1, d2=8, n2=200, stage2="xgb", random_state=0,
                 hn="insample"):
        self.benign, self.rho, self.d1, self.n1, self.lr1 = benign, rho, d1, n1, lr1
        self.d2, self.n2, self.stage2, self.random_state = d2, n2, stage2, random_state
        self.hn = hn            # hard negatives from "insample" (default) or "oof" Stage 1 scores (Table XI)

    def _s1(self):
        return lgb.LGBMClassifier(n_estimators=self.n1, max_depth=self.d1, num_leaves=2 ** self.d1 - 1,
                                  learning_rate=self.lr1, reg_lambda=LGB_L2, random_state=self.random_state, verbose=-1)

    def _s2(self):
        if self.stage2 == "xgb":
            return xgb.XGBClassifier(n_estimators=self.n2, max_depth=self.d2, learning_rate=0.1, tree_method="hist",
                                     device="cuda" if GPU else "cpu", random_state=self.random_state, n_jobs=-1)
        return lgb.LGBMClassifier(n_estimators=self.n2, max_depth=self.d2, reg_lambda=LGB_L2, random_state=self.random_state, verbose=-1)

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32); y = np.asarray(y)
        yb = (y != self.benign).astype(int)
        Xtr, Xva, ytr, yva = train_test_split(X, yb, test_size=0.2, stratify=yb, random_state=self.random_state)
        self.s1_ = lgb.LGBMClassifier(n_estimators=self.n1, max_depth=self.d1, num_leaves=2 ** self.d1 - 1,
                                      learning_rate=self.lr1, reg_lambda=LGB_L2, random_state=self.random_state,
                                      verbose=-1).fit(Xtr, ytr)
        p = self.s1_.predict_proba(Xva)[:, 1]
        pa = np.sort(p[yva == 1])                       # scores of attack samples
        idx = int(np.floor((1 - self.rho) * len(pa)))   # largest tau keeping recall >= rho
        self.tau_ = float(pa[idx]) if len(pa) else 0.5
        self.s1_.fit(X, yb)                             # refit Stage 1 on the whole training fold
        if self.hn == "oof":                            # score each training record with a model that did not see it
            p_all = np.zeros(len(X))
            for a, b in StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state).split(X, yb):
                p_all[b] = self._s1().fit(X[a], yb[a]).predict_proba(X[b])[:, 1]
        else:
            p_all = self.s1_.predict_proba(X)[:, 1]
        sel = (yb == 1) | (p_all >= self.tau_)          # attacks + benign hard negatives
        self.classes_ = np.unique(y)
        self.map_ = {c: i for i, c in enumerate(np.unique(y[sel]))}
        self.inv_ = np.array(list(self.map_.keys()))
        self.s2_ = self._s2().fit(X[sel], np.vectorize(self.map_.get)(y[sel]))
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        p = self.s1_.predict_proba(X)[:, 1]
        out = np.full(len(X), self.benign)
        fwd = p >= self.tau_
        self.last_forward_ratio_ = float(fwd.mean()); self.last_fwd_ = fwd
        if fwd.any():
            out[fwd] = self.inv_[self.s2_.predict(X[fwd]).astype(int)]
        return out


# %% Reimplemented baseline: Kuo and Wu two-stage ensemble [56] --------------------
from sklearn.ensemble import AdaBoostClassifier, VotingClassifier


class KuoWu(BaseEstimator, ClassifierMixin):
    """Two-stage detector after Kuo and Wu (CMC 2026): a decision tree filters benign traffic, and records it flags
    as attacks are classified by a soft-voting ensemble of random forest, XGBoost, and AdaBoost trained on all classes."""

    def __init__(self, benign=0, random_state=0):
        self.benign, self.random_state = benign, random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float32); y = np.asarray(y)
        self.dt_ = DecisionTreeClassifier(random_state=self.random_state).fit(X, (y != self.benign).astype(int))
        self.classes_ = np.unique(y)
        self.ens_ = VotingClassifier([
            ("rf", RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=self.random_state)),
            ("xgb", xgb.XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, tree_method="hist",
                                      device="cuda" if GPU else "cpu", random_state=self.random_state, n_jobs=-1)),
            ("ada", AdaBoostClassifier(n_estimators=100, random_state=self.random_state))], voting="soft").fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        out = np.full(len(X), self.benign)
        att = self.dt_.predict(X) == 1
        if att.any():
            out[att] = self.ens_.predict(X[att])
        return out


# %% Model zoo ---------------------------------------------------------------
def model_factory(name, seed):
    if name == "Decision tree":
        return DecisionTreeClassifier(random_state=seed)
    if name == "Random forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
    if name == "XGBoost":
        return xgb.XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1, tree_method="hist",
                                 device="cuda" if GPU else "cpu", random_state=seed, n_jobs=-1)
    if name == "LightGBM":
        return lgb.LGBMClassifier(n_estimators=300, num_leaves=63, reg_lambda=LGB_L2, random_state=seed, verbose=-1)
    if name == "Proposed cascade":
        return Cascade(benign=BENIGN, random_state=seed, **BEST)
    if name == "Cascade (OOF hard negatives)":
        return Cascade(benign=BENIGN, random_state=seed, hn="oof", **BEST)
    if name == "Kuo-Wu ensemble":
        return KuoWu(benign=BENIGN, random_state=seed)
    raise ValueError(name)


def run_cv(name, Xdf, Yarr, seeds=SEEDS, smote=None, features=None, collect_pred=False):
    """smote: None (= tuned setting SMOTE_MODE), 'in_fold', 'none', or 'before_split' (L2 leakage configuration)."""
    smote = SMOTE_MODE if smote is None else smote
    rows, preds = [], []
    Xdf = Xdf if features is None else Xdf[features]
    cc = [c for c in Xdf.columns if not pd.api.types.is_numeric_dtype(Xdf[c])]; nc = [c for c in Xdf.columns if c not in cc]
    for seed in seeds:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        Xs, Ys = Xdf, Yarr
        if smote == "before_split":                       # deliberately leaky, for Table X only
            pre = preprocessor(cc, nc).fit(Xs)
            Xn = pre.transform(Xs); sm = smote_for(Ys)
            if sm != "passthrough":
                Xn, Ys = sm.fit_resample(Xn, Ys)
            Xs = pd.DataFrame(Xn); cc2, nc2 = [], list(Xs.columns)
        else:
            cc2, nc2 = cc, nc
        for fold, (tr, te) in enumerate(skf.split(Xs, Ys)):
            steps = [("pre", preprocessor(cc2, nc2))]
            if smote == "in_fold":
                steps.append(("smote", smote_for(Ys[tr])))
            steps.append(("clf", model_factory(name, seed)))
            pipe = ImbPipeline(steps)
            t0 = time.time(); pipe.fit(Xs.iloc[tr], Ys[tr]); t_fit = time.time() - t0
            yp = np.asarray(pipe.predict(Xs.iloc[te])).astype(int).ravel()
            m = metrics(Ys[te], yp); m.update(model=name, seed=seed, fold=fold, fit_s=round(t_fit, 1))
            clf = pipe.named_steps["clf"]
            if hasattr(clf, "last_forward_ratio_"):
                m["forward_ratio_r"] = clf.last_forward_ratio_
                b = Ys[te] == BENIGN                           # Stage-1 forwarding rates of benign / attack records
                m["fwd_benign"] = float(clf.last_fwd_[b].mean()); m["fwd_attack"] = float(clf.last_fwd_[~b].mean())
            rows.append(m)
            if collect_pred:
                preds.append((Ys[te], yp))
            print(f"{name:18s} seed {seed} fold {fold}: macroF1={m['macro_f1']:.4f} FAR={m['far']:.4f} ({t_fit:.0f}s)")
    return pd.DataFrame(rows), preds


SMOTE_MODE = "in_fold"     # replaced by the tuned choice below


def summarize(df):
    g = df.groupby("model")[["macro_f1", "far", "mcc", "acc"]]
    s = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std"))
    return s.round(5)


# %% k* features of the ML part (results/edge_kstar.json) ------------------------
assert DATASET == "edge"
TOPK = ['tcp.ack', 'tcp.seq', 'tcp.flags', 'tcp.len', 'icmp.seq_le', 'tcp.connection.syn', 'http.content_length', 'dns.qry.name', 'http.request.version', 'tcp.flags.ack']
missing = [c for c in TOPK if c not in X.columns]
assert not missing, f"k* features not found: {missing}"
Xt = X[TOPK]; cc = [c for c in TOPK if c in cat_cols]; nc = [c for c in TOPK if c not in cat_cols]
import joblib
os.makedirs(f"{OUT}/models", exist_ok=True)
print("k* =", len(TOPK), TOPK, "| GPU:", GPU)

# %% DL models -------------------------------------------------------------------
import torch, torch.nn as nn
DEV = "cuda" if GPU else "cpu"


class MLP(nn.Module):
    def __init__(s, d, c): super().__init__(); s.n = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, c))
    def forward(s, x): return s.n(x)


class CNN1D(nn.Module):
    # No adaptive pooling: AdaptiveAvgPool1d with an output size that does not divide k* cannot be exported to ONNX.
    def __init__(s, d, c, f=32):
        super().__init__()
        s.c = nn.Sequential(nn.Conv1d(1, f, 3, padding=1), nn.ReLU(), nn.Conv1d(f, f, 3, padding=1), nn.ReLU())
        s.h = nn.Linear(f * d, c)
    def forward(s, x): return s.h(s.c(x.unsqueeze(1)).flatten(1))


class CNNLSTM(nn.Module):
    def __init__(s, d, c, f=32):
        super().__init__()
        s.c = nn.Sequential(nn.Conv1d(1, f, 3, padding=1), nn.ReLU())
        s.l = nn.LSTM(f, 64, batch_first=True); s.h = nn.Linear(64, c)
    def forward(s, x):
        z = s.c(x.unsqueeze(1)).transpose(1, 2); _, (h, _) = s.l(z); return s.h(h[-1])


class TinyTransformer(nn.Module):
    def __init__(s, d, c, e=32):
        super().__init__()
        s.emb = nn.Linear(1, e); s.pos = nn.Parameter(torch.zeros(1, d, e))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(e, 4, 64, 0.1, batch_first=True), 2); s.h = nn.Linear(e, c)
    def forward(s, x): return s.h(s.enc(s.emb(x.unsqueeze(-1)) + s.pos).mean(1))


DL = {"MLP": MLP, "1D-CNN": CNN1D, "CNN-LSTM": CNNLSTM, "Transformer": TinyTransformer}


def train_dl(arch, Xtr, ytr, epochs=40, bs=512, seed=0, patience=5):
    """AdamW + cosine schedule, mild class weighting (sqrt inverse frequency, capped at 10),
    early stopping on a 10% stratified validation split of the training fold."""
    torch.manual_seed(seed); np.random.seed(seed)
    tr_i, va_i = train_test_split(np.arange(len(ytr)), test_size=0.1, stratify=ytr, random_state=seed)
    m = DL[arch](Xtr.shape[1], len(CLASSES)).to(DEV)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    cnt = np.maximum(np.bincount(ytr[tr_i], minlength=len(CLASSES)), 1)
    w = torch.tensor(np.sqrt(cnt.max() / cnt), dtype=torch.float32, device=DEV).clamp(max=10)
    lossf = nn.CrossEntropyLoss(weight=w)
    Xt_ = torch.tensor(Xtr[tr_i], dtype=torch.float32); yt_ = torch.tensor(ytr[tr_i])
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(Xt_))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; opt.zero_grad()
            loss = lossf(m(Xt_[b].to(DEV)), yt_[b].to(DEV)); loss.backward(); opt.step()
        sched.step()
        f = f1_score(ytr[va_i], predict_dl(m, Xtr[va_i]), average="macro")
        if f > best + 1e-4:
            best, bad = f, 0; best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(best_state)
    return m


def predict_dl(m, X_):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(X_), 8192):
            out.append(m(torch.tensor(X_[i:i + 8192], dtype=torch.float32, device=DEV)).argmax(1).cpu().numpy())
    return np.concatenate(out)


dl_rows = []
for arch in DL:
    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(Xt, Y)):
            pre_ = preprocessor(cc, nc, scale=True).fit(Xt.iloc[tr])
            t0 = time.time()
            m = train_dl(arch, pre_.transform(Xt.iloc[tr]), Y[tr], epochs=3 if QUICK else 40, seed=seed)
            yp = predict_dl(m, pre_.transform(Xt.iloc[te]))
            r_ = metrics(Y[te], yp); r_.update(model=arch, seed=seed, fold=fold, fit_s=round(time.time() - t0, 1))
            dl_rows.append(r_); print(arch, seed, fold, round(r_["macro_f1"], 4))
        pd.DataFrame(dl_rows).to_csv(f"{OUT}/{DATASET}_DL_folds.csv", index=False)
print(summarize(pd.DataFrame(dl_rows)))
summarize(pd.DataFrame(dl_rows)).to_csv(f"{OUT}/{DATASET}_DL_summary.csv")

# %% Export 1D-CNN to ONNX (FP32 and INT8 static quantization) for the workstation ---
pre_all = preprocessor(cc, nc, scale=True).fit(Xt)
Xall = pre_all.transform(Xt).astype(np.float32)
cnn = train_dl("1D-CNN", Xall, Y, epochs=3 if QUICK else 40).cpu().eval()
onnx_fp32 = f"{OUT}/models/{DATASET}_cnn_fp32.onnx"
torch.onnx.export(cnn, torch.tensor(Xall[:1]), onnx_fp32, input_names=["x"], output_names=["y"],
                  dynamic_axes={"x": {0: "n"}, "y": {0: "n"}}, opset_version=17, dynamo=False)
joblib.dump(pre_all, f"{OUT}/models/{DATASET}_cnn_preprocessor.joblib")
onnx_int8 = onnx_fp32.replace("fp32", "int8")
try:
    from onnxruntime.quantization import quantize_static, quantize_dynamic, CalibrationDataReader, QuantType, QuantFormat
    from onnxruntime.quantization.shape_inference import quant_pre_process
    onnx_pre = onnx_fp32.replace("fp32", "fp32_pre")
    quant_pre_process(onnx_fp32, onnx_pre)

    class Calib(CalibrationDataReader):
        def __init__(s, data): s.it = iter([{"x": data[i:i + 1]} for i in range(len(data))])
        def get_next(s): return next(s.it, None)

    calib = Xall[np.random.RandomState(0).choice(len(Xall), min(1000, len(Xall)), replace=False)]
    try:
        quantize_static(onnx_pre, onnx_int8, Calib(calib), quant_format=QuantFormat.QDQ,
                        weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8)
        print("ONNX INT8 (static) exported")
    except Exception as e:
        import traceback; traceback.print_exc()
        quantize_dynamic(onnx_pre, onnx_int8, weight_type=QuantType.QInt8)
        print("static quantization failed; ONNX INT8 (dynamic) exported instead:", e)
    import onnxruntime as ort
    xs = Xall[:5000]
    o32 = ort.InferenceSession(onnx_fp32).run(None, {"x": xs})[0].argmax(1)
    o8 = ort.InferenceSession(onnx_int8).run(None, {"x": xs})[0].argmax(1)
    print("INT8 vs FP32 prediction agreement on 5,000 records:", float((o32 == o8).mean()))
except Exception as e:
    import traceback; traceback.print_exc()
    print("INT8 quantization skipped:", e)

print("All done. Download /kaggle/working/results or save this version as a Kaggle dataset.")

# %% Zip the results for download ---------------------------------------------
import shutil
shutil.make_archive(f"/kaggle/working/{DATASET}_v13_dl", "zip", OUT)
print("download:", f"/kaggle/working/{DATASET}_v13_dl.zip")
