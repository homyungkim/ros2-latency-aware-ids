from base import *
d,seeds=sys.argv[1],int(sys.argv[2]); X,y,ben,K,T=load(d); print(d,X.shape,K['k_star'],T['best_params'],T['smote'],flush=True)
le=LabelEncoder().fit(y); Y=le.transform(y); B=int(le.transform([ben])[0]); top=K['features']; A=X[top].to_numpy(np.float32); bp=T['best_params']; R=[]
for s in range(seeds):
    for f,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=s).split(X,Y)):
        for n,m in (('cascade',Cas(B,s,**bp)),('single XGB, Stage 2 settings',XG(bp['n2'],bp['d2'],s))):
            t=time.time(); m.fit(A[tr],Y[tr]); a,b=sc(Y[te],m.predict(A[te]),B)
            sz=len(m.get_booster().save_raw('ubj'))/1024 if n[0]=='s' else len(m.s2.get_booster().save_raw('ubj'))/1024+len(m.s1.booster_.model_to_string())/1024
            R.append((s,f,n,a,b,sz,time.time()-t))
        D=pd.DataFrame(R,columns=['seed','fold','model','f1','far','kB','s']); D.to_csv(f'fair_{d}.csv',index=False)
g=D.groupby('model')[['f1','far','kB','s']].agg(['mean','std']).round(2); print(g.to_string())
p=D.pivot(index=['seed','fold'],columns='model',values='f1'); q=p.iloc[:,0]-p.iloc[:,1]; print('paired diff cascade-single',q.mean().round(3),q.std().round(3),(q>0).sum(),len(q))
