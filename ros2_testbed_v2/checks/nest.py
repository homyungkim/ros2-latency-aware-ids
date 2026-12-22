# nested check: features fixed (10), settings chosen by random search inside each outer training fold only; seed 0 folds
from base import *
d=sys.argv[1]; X,y,ben,K,T=load(d); le=LabelEncoder().fit(y); Y=le.transform(y); B=int(le.transform([ben])[0]); allc=list(X.columns); V=X.to_numpy(np.float32); R=[]
from sklearn.feature_selection import mutual_info_classif
for f,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=0).split(X,Y)):
    a,b=train_test_split(tr,test_size=.2,stratify=Y[tr],random_state=0); r=np.random.default_rng(f)
    g=r.choice(a,min(20000,len(a)),replace=False); mi=mutual_info_classif(V[g],Y[g],random_state=0)
    m=lgb.LGBMClassifier(n_estimators=60,reg_lambda=1.,verbose=-1,random_state=0,n_jobs=2).fit(V[a],Y[a]); gi=m.booster_.feature_importance('gain')
    top=np.argsort(pd.Series(-mi).rank().values+pd.Series(-gi).rank().values)[:len(K["features"])]; A=V[:,top]; best=(-1,)
    for t in range(12):
        p=dict(d1=int(r.integers(3,6)),n1=int(r.integers(20,101)),lr1=float(np.exp(r.uniform(np.log(.03),np.log(.3)))),d2=int(r.integers(3,9)),n2=int(r.integers(50,201)),rho=float(r.choice([.95,.98,.99,.995,.999])))
        s=sc(Y[b],Cas(B,0,**p).fit(A[a],Y[a]).predict(A[b]),B)[0]
        if s>best[0]: best=(s,p)
    c=sc(Y[te],Cas(B,0,**best[1]).fit(A[tr],Y[tr]).predict(A[te]),B); R.append(c); print(f,best[1],np.round(c,2),[allc[i] for i in top],flush=True)
print(d,'nested cascade macro-F1 %.2f +- %.2f FAR %.2f'%(np.mean([r[0] for r in R]),np.std([r[0] for r in R],ddof=1),np.mean([r[1] for r in R])))

pd.DataFrame(R,columns=['macro_f1','far']).assign(dataset=d).to_csv(f'nested_{d}.csv',index_label='fold')
