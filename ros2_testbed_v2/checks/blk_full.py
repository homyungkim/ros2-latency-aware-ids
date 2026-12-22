"""Random versus time-blocked folds with the tuned settings of the paper. Blocks: 5-minute intervals of the capture time."""
from base import *
from sklearn.model_selection import StratifiedGroupKFold
d=sys.argv[1]; X,y,ben,K,T=load(d); le=LabelEncoder().fit(y); Y=le.transform(y); B=int(le.transform([ben])[0]); bp=T['best_params']
G=np.load(f'{d}_blocks.npy'); assert len(G)==len(Y); A=X[K['features']].to_numpy(np.float32); R=[]
for nm,sp in(('time blocks',StratifiedGroupKFold(5,shuffle=True,random_state=0).split(A,Y,G)),('random',StratifiedKFold(5,shuffle=True,random_state=0).split(A,Y))):
    for f,(tr,te) in enumerate(sp):
        for n,m in(('LightGBM',lgb.LGBMClassifier(n_estimators=300,num_leaves=63,reg_lambda=1.,verbose=-1,random_state=0,n_jobs=2)),('Proposed cascade',Cas(B,0,**bp))):
            m.fit(A[tr],Y[tr]); p=m.predict(A[te]); a,b=sc(Y[te],p,B); at=Y[te]!=B
            R.append(dict(dataset=d,split=nm,fold=f,model=n,macro_f1=a,far=b,binary_dr=(p[at]!=B).mean()*100,fwd_benign=(m.fb[~at].mean()*100 if hasattr(m,'fb') else None),classes_in_test=len(np.unique(Y[te])))); pd.DataFrame(R).to_csv(f'blocks_{d}.csv',index=False)
