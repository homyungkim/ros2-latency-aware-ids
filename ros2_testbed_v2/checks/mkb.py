from base import *
for d in('rosids','rospace'):
    X,y,ben,K,T=load(d)
    if d=='rospace': ts=pd.to_datetime(pd.read_pickle('rospace_ts.pkl'))
    else:
        raw=pd.read_csv(f'{U}/{C[d][0]}',low_memory=False); raw.columns=[c.strip() for c in raw.columns]; lb=[c for c in raw.columns if c.lower()in('label','class','attack')][0]
        Z=raw.drop(columns=["Flow ID","Src IP","Dst IP","Src Port","Timestamp"]).replace([np.inf,-np.inf],np.nan); Z=Z[[c for c in Z if Z[c].nunique(dropna=False)>1 or c==lb]]
        s=raw.loc[(~Z.duplicated()).values,'Timestamp'].reset_index(drop=True).astype(str); print(s.str.replace(r'\d','9',regex=True).value_counts().head(8))
        ts=pd.to_datetime(s,errors='coerce',dayfirst=True)
        iso=s.str.match(r'^\d{4}-'); ts=pd.Series(pd.NaT,index=s.index,dtype='datetime64[ns]'); ts[iso]=pd.to_datetime(s[iso]).astype('datetime64[ns]'); ts[~iso]=pd.to_datetime(s[~iso],format='mixed',dayfirst=True).astype('datetime64[ns]')
    G=(ts.astype('datetime64[ns]').astype('int64')//(300*10**9)).to_numpy(); np.save(f'{d}_blocks.npy',G); print(d,len(np.unique(G)),ts.min(),ts.max())
