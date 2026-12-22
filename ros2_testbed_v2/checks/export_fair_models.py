from base import *
import os; os.makedirs('fair',exist_ok=True); r=np.random.default_rng(0)
for d in('edge','rosids'):
    X,y,ben,K,T=load(d); le=LabelEncoder().fit(y); Y=le.transform(y); B=int(le.transform([ben])[0]); A=X[K['features']].to_numpy(np.float32); bp=T['best_params']
    tr,te=train_test_split(np.arange(len(Y)),test_size=.2,stratify=Y,random_state=0); c=Cas(B,0,**bp).fit(A[tr],Y[tr]); s=XG(bp['n2'],bp['d2'],0).fit(A[tr],Y[tr])
    c.s1.booster_.save_model(f'fair/{d}_s1.txt'); c.s2.save_model(f'fair/{d}_s2.ubj'); s.save_model(f'fair/{d}_single.ubj')
    be=te[Y[te]==B]; at=te[Y[te]!=B]; np.savez_compressed(f'fair/{d}.npz',benign=A[r.choice(be,min(5000,len(be)),False)],attack=A[r.choice(at,5000,False)],tau=c.tau)
