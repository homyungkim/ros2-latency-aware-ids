"""Per-class F1 of the cascade: random versus time-blocked folds (seed 0)."""
from base import *
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import confusion_matrix
d=sys.argv[1]; X,y,ben,K,T=load(d); le=LabelEncoder().fit(y); Y=le.transform(y); B=int(le.transform([ben])[0]); G=np.load(f'{d}_blocks.npy'); A=X[K['features']].to_numpy(np.float32); R=[]; n=len(le.classes_)
for nm,sp in(('time blocks',StratifiedGroupKFold(5,shuffle=True,random_state=0).split(A,Y,G)),('random',StratifiedKFold(5,shuffle=True,random_state=0).split(A,Y))):
    M=np.zeros((n,n),int)
    for f,(tr,te) in enumerate(sp):
        p=Cas(B,0,**T['best_params']).fit(A[tr],Y[tr]).predict(A[te]); F=f1_score(Y[te],p,labels=range(n),average=None,zero_division=0); M+=confusion_matrix(Y[te],p,labels=range(n))
        for c in range(n): R.append(dict(dataset=d,split=nm,fold=f,cls=le.classes_[c],n_train=int((Y[tr]==c).sum()),n_test=int((Y[te]==c).sum()),test_blocks=len(np.unique(G[te][Y[te]==c])),f1=F[c]*100))
        pd.DataFrame(R).to_csv(f'blocks_class_{d}.csv',index=False)
    pd.DataFrame(M,le.classes_,le.classes_).to_csv(f'blocks_confusion_{d}_{nm.split()[0]}.csv')
print(pd.DataFrame(R).groupby(['cls','split']).agg(f1=('f1','mean'),sd=('f1','std'),nmin=('n_test','min'),nmax=('n_test','max')).round(1).to_string())
