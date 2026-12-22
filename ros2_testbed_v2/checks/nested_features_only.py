"""ROSPaCe, seed 0: which part of the nested check lowers macro-F1? Features ranked inside each fold, settings of the paper."""
from base import *
from sklearn.feature_selection import mutual_info_classif
d=sys.argv[1]; X,y,ben,K,T=load(d); le=LabelEncoder().fit(y); Y=le.transform(y); B=int(le.transform([ben])[0]); allc=list(X.columns); V=X.to_numpy(np.float32); R=[]
for f,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=0).split(X,Y)):
    a,b=train_test_split(tr,test_size=.2,stratify=Y[tr],random_state=0); r=np.random.default_rng(f)
    g=r.choice(a,min(20000,len(a)),replace=False); mi=mutual_info_classif(V[g],Y[g],random_state=0)
    m=lgb.LGBMClassifier(n_estimators=60,reg_lambda=1.,verbose=-1,random_state=0,n_jobs=2).fit(V[a],Y[a]); gi=m.booster_.feature_importance('gain')
    top=np.argsort(pd.Series(-mi).rank().values+pd.Series(-gi).rank().values)[:len(K["features"])]
    s=sc(Y[te],Cas(B,0,**T['best_params']).fit(V[tr][:,top],Y[tr]).predict(V[te][:,top]),B); F=[allc[i] for i in top]; miss=[c for c in K['features'] if c not in F]
    R.append(dict(fold=f,macro_f1=s[0],far=s[1],shared=len(F)-len(set(F)-set(K['features'])),dropped=';'.join(miss))); print(R[-1],flush=True); pd.DataFrame(R).to_csv(f'nested_features_only_{d}.csv',index=False)
