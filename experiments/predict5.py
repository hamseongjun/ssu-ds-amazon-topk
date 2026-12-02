import numpy as np, pandas as pd, lightgbm as lgb, json, sys
from rank5 import neural
NU,NI=36043,19547
names=json.load(open('names4.json')); o=np.load('freedom_out.npz'); mdl=lgb.Booster(model_file='rank5.txt')
UI=np.load('UI4_test.npy'); U,I=UI; F=np.memmap('F4_test.raw',dtype=np.float32,mode='r',shape=(UI.shape[1],len(names)))
z,pr=neural(U,I,o['U_full'],o['I_full'])
p=np.empty(len(U),np.float32)
for s in range(0,len(U),1000000):
    X=np.empty((min(1000000,len(U)-s),len(names)+2),np.float32); X[:,:len(names)]=F[s:s+1000000]; X[:,-2]=z[s:s+1000000]; X[:,-1]=pr[s:s+1000000]
    p[s:s+1000000]=mdl.predict(X)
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
a=pd.read_csv('outputs/submission_v3.csv'); A=a.item_id.str.split().apply(set); B=sub.item_id.str.split().apply(set)
print('v3-v4 overlap',np.mean([len(x&y)/20 for x,y in zip(A,B)]))
