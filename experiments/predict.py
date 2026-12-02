import numpy as np, pandas as pd, lightgbm as lgb, json, sys
NU,NI=36043,19547
model,out=sys.argv[1],sys.argv[2]
names=json.load(open('names.json'))
mdl=lgb.Booster(model_file=model)
def top20(mode):
    F=np.load('F_%s.npy'%mode,mmap_mode='r'); UI=np.load('UI_%s.npy'%mode); U,I=UI
    p=np.concatenate([mdl.predict(np.asarray(F[s:s+2000000])) for s in range(0,len(U),2000000)])
    df=pd.DataFrame({'u':U,'i':I,'s':p,'cf':np.asarray(F[:,names.index('s1')])})
    df['r']=df.groupby('u').s.rank(method='first',ascending=False); df['rc']=df.groupby('u').cf.rank(method='first',ascending=False)
    ov=((df.r<=20)&(df.rc<=20)).sum()/(20*NU)
    t=df[df.r<=20].sort_values(['u','r'])
    return t,ov
t,ov=top20('test'); print('test overlap with CF top20',ov)
tv,ovv=top20('val'); print('val overlap with CF top20',ovv)
tr=pd.read_csv('data/train.csv'); te=pd.read_csv('data/test.csv')
assert (t.groupby('u').size()==20).all() and t.u.nunique()==NU
seen=set((tr.user_id.values.astype(np.int64)*NI+tr.item_id.values).tolist())
assert not any(k in seen for k in (t.u.values.astype(np.int64)*NI+t.i.values).tolist())
rec=t.groupby('u').i.apply(lambda s:' '.join(map(str,s.values)))
sub=pd.DataFrame({'user_id':te.user_id.values,'item_id':rec.reindex(te.user_id.values).values})
assert sub.item_id.str.split().apply(lambda x:len(x)==20 and len(set(x))==20).all()
sub.to_csv(out,index=False); print(sub.head(3).to_string()); print(sub.shape)
