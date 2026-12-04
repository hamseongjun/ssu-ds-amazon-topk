import numpy as np, pandas as pd, lightgbm as lgb, json, sys, glob
from rank7 import extra, names, names2
NU,NI=36043,19547
models=[lgb.Booster(model_file=f) for f in sorted(glob.glob('rank7_s*.txt'))]; print('models',len(models))
UI=np.load('UI4_test.npy'); U,I=UI; F=np.memmap('F4_test.raw',dtype=np.float32,mode='r',shape=(UI.shape[1],len(names)))
X=extra(U,I,'full'); p=np.zeros(len(U),np.float32)
for s in range(0,len(U),1000000):
    A=np.empty((min(1000000,len(U)-s),len(names2)),np.float32); A[:,:len(names)]=F[s:s+1000000]; A[:,len(names):]=X[s:s+1000000]
    for m in models: p[s:s+1000000]+=m.predict(A)/len(models)
df=pd.DataFrame({'u':U,'i':I,'s':p}); df['r']=df.groupby('u').s.rank(method='first',ascending=False)
t=df[df.r<=20].sort_values(['u','r'])
tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv')
assert (t.groupby('u').size()==20).all() and t.u.nunique()==NU
seen=set((tr.user_id.values.astype(np.int64)*NI+tr.item_id.values).tolist())
assert not any(k in seen for k in (t.u.values.astype(np.int64)*NI+t.i.values).tolist())
rec=t.groupby('u').i.apply(lambda s:' '.join(map(str,s.values)))
sub=pd.DataFrame({'user_id':te.user_id.values,'item_id':rec.reindex(te.user_id.values).values})
assert sub.item_id.str.split().apply(lambda x:len(x)==20 and len(set(x))==20).all()
sub.to_csv(sys.argv[1],index=False); print(sub.shape)
