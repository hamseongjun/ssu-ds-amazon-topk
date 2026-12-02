import numpy as np, pandas as pd, lightgbm as lgb, json, time, sys
NU,NI=36043,19547
tag=sys.argv[1]; R=int(sys.argv[2])
names=json.load(open('names%s.json'%tag))
F=np.load('F%s_val.npy'%tag,mmap_mode='r'); UI=np.load('UI%s_val.npy'%tag); y=np.load('y%s_val.npy'%tag); U=UI[0]; I=UI[1]
b=pd.read_pickle('val.pkl'); gtn=np.minimum(b.groupby('user_id').size().reindex(range(NU)).fillna(0).values,20)
rng=np.random.default_rng(1); ru=rng.random(NU); ev_u=ru>=0.8
def rec(score,u,yy):
    df=pd.DataFrame({'u':u,'s':score,'y':yy}); df['r']=df.groupby('u').s.rank(method='first',ascending=False)
    return df[(df.r<=20)].y.sum()/gtn[ev_u].sum()
me=ev_u[U]; Fe=np.asarray(F[me]); ye=y[me]; ue=U[me]
for nm in ['ce','s1','svd','c1c']: print('single',nm,round(rec(Fe[:,names.index(nm)],ue,ye),5),flush=True)
mt=(~me)&((y==1)|(rng.random(len(y))<0.3)); idx=np.nonzero(mt)[0]
Ft=np.empty((len(idx),F.shape[1]),np.float32)
for s in range(0,len(idx),500000): Ft[s:s+500000]=F[idx[s:s+500000]]
yt=y[idx]; ut=U[idx]; gt_=np.bincount(ut)[np.unique(ut)]
print('train rows',len(idx),'pos',int(yt.sum()),flush=True)
dt=lgb.Dataset(Ft,yt,group=gt_,feature_name=names)
P=dict(objective='lambdarank',learning_rate=0.05,num_leaves=31,min_data_in_leaf=300,feature_fraction=0.6,lambda_l2=10.0,lambdarank_truncation_level=30,num_threads=1,verbose=-1,max_bin=127)
t=time.time(); mdl=lgb.train(P,dt,num_boost_round=R); print('trained',time.time()-t,flush=True)
best=(0,0)
for it in range(50,R+1,50):
    r=rec(mdl.predict(Fe,num_iteration=it),ue,ye); print('RANKER it',it,'recall@20',round(r,5),flush=True)
    if r>best[1]: best=(it,r)
mdl.save_model('rank%s.txt'%tag,num_iteration=best[0]); print('best',best)
imp=sorted(zip(mdl.feature_importance('gain'),names),reverse=True); print([(n,int(g)) for g,n in imp][:15])
