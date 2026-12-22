"""Fair-comparison checks on the public datasets (same preprocessing, splits and metrics as the notebook)."""
import sys,json,glob,re,time,os,warnings,pickle
import numpy as np,pandas as pd,lightgbm as lgb,xgboost as xgb
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder
warnings.filterwarnings('ignore')
NJ=int(os.environ.get('NJ','2'))
U=os.environ.get('IDS_ROOT','.')   # project folder
C={'edge':('05_데이터/Edge/ML-EdgeIIoT-dataset.csv/ML-EdgeIIoT-dataset.csv','Attack_type','Normal','06_결과/edge_v13/edge'),
'rosids':('05_데이터/ROSIDS23/ROSIDS23.csv',None,None,'06_결과/rosids/rosids'),
'rospace':('05_데이터/ROSPaCe/rospace_sample_600000.csv','attack','observe','06_결과/rospace/rospace')}
def load(d):
    pk=f'{d}.pkl'
    p,lab,ben,js=C[d]; K=json.load(open(f'{U}/{js}_kstar.json')); T=json.load(open(f'{U}/{js}_tuning.json')); 
    if os.path.exists(pk): X,y,ben=pickle.load(open(pk,'rb')); return X,y,ben,K,T
    raw=pd.read_csv(f'{U}/{p}',low_memory=False); raw.columns=[c.strip() for c in raw.columns]
    if lab is None: lab=[c for c in raw.columns if c.lower() in('label','class','attack','attack_type','category','is_attack')][0]
    y=raw[lab].astype(str).str.strip()
    if ben is None: ben=next(v for v in y.unique() if v.lower() in('benign','normal','0'))
    dr={'edge':["frame.time","ip.src_host","ip.dst_host","arp.src.proto_ipv4","arp.dst.proto_ipv4","http.file_data","http.request.full_uri","icmp.transmit_timestamp","http.request.uri.query","tcp.options","tcp.payload","tcp.srcport","tcp.dstport","udp.port","mqtt.msg","tcp.ack_raw","tcp.checksum","icmp.checksum","udp.stream",'Attack_label'],
     'rosids':["Flow ID","Src IP","Dst IP","Src Port","Timestamp"],
     'rospace':["timestamp","Tcp_TimeWait","layers.tcp.tcp.payload","layers.tcp.tcp.options","layers.sll.sll.unused","msg_data","layers.tcp.tcp.flags_tree.tcp.flags.syn_tree._ws.expert._ws.expert.message"]}[d]
    X=raw.drop(columns=[c for c in dr+[lab] if c in raw]).replace([np.inf,-np.inf],np.nan)
    X=X[[c for c in X if X[c].nunique(dropna=False)>1]]
    for c in X:
        if not pd.api.types.is_numeric_dtype(X[c]):
            s=X[c].astype(str).str.strip(); n=pd.to_numeric(s,errors='coerce'); X[c]=s.where(n.isna(),n.astype(float).map(repr))
    dup=pd.concat([X,y.rename('__y')],axis=1).duplicated(); 
    if d=='rospace': pd.to_pickle(raw.loc[~dup,'timestamp'].reset_index(drop=True) if 'timestamp' in raw else None,'rospace_ts.pkl')
    X,y=X[~dup].reset_index(drop=True),y[~dup].reset_index(drop=True)
    for c in X:
        if not pd.api.types.is_numeric_dtype(X[c]): X[c]=X[c].astype('category').cat.codes.astype('float32')   # tree models: code order only
    X=X.astype('float64'); X=X.fillna(X.median())
    pickle.dump((X,y,ben),open(pk,'wb')); return X,y,ben,K,T
class Cas:
    def __init__(s,ben,seed,d1,n1,lr1,d2,n2,rho,cap=None): s.__dict__.update(locals())
    def fit(s,X,y):
        yb=(y!=s.ben).astype(int); a,b,ya,yv=train_test_split(X,yb,test_size=.2,stratify=yb,random_state=s.seed)
        mk=lambda:lgb.LGBMClassifier(n_estimators=s.n1,max_depth=s.d1,num_leaves=2**s.d1-1,learning_rate=s.lr1,reg_lambda=1.,random_state=s.seed,verbose=-1,n_jobs=NJ)
        pa=np.sort(mk().fit(a,ya).predict_proba(b)[:,1][yv==1]); s.tau=float(pa[int(np.floor((1-s.rho)*len(pa)))]); 
        if s.cap: s.tau=min(s.tau,s.cap)
        s.s1=mk().fit(X,yb); sel=(yb==1)|(s.s1.predict_proba(X)[:,1]>=s.tau); s.inv=np.unique(y[sel])
        s.s2=XG(s.n2,s.d2,s.seed).fit(X[sel],np.searchsorted(s.inv,y[sel])); return s
    def predict(s,X):
        p=s.s1.predict_proba(X)[:,1]; o=np.full(len(X),s.ben); f=p>=s.tau; s.fb=f
        if f.any(): o[f]=s.inv[s.s2.predict(X[f]).astype(int)]
        return o
def XG(n,d,seed): return xgb.XGBClassifier(n_estimators=n,max_depth=d,learning_rate=.1,tree_method='hist',random_state=seed,n_jobs=NJ)
# macro-F1 over the classes present in the test fold: a time-blocked fold can lack a class, which must not count as F1 = 0
def sc(y,p,ben): b=y==ben; return f1_score(y,p,labels=np.unique(y),average='macro')*100,(p[b]!=ben).mean()*100
