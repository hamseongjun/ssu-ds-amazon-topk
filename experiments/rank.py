import numpy as np, pandas as pd, lightgbm as lgb, json, time, sys
NU,NI=36043,19547
names=json.load(open('names.json'))
F=np.load('F_val.npy',mmap_mode='r'); UI=np.load('UI_val.npy'); y=np.load('y_val.npy'); U=UI[0]; I=UI[1]
b=pd.read_pickle('val.pkl'); gtn=np.minimum(b.groupby('user_id').size().reindex(range(NU)).fillna(0).values,20)
rng=np.random.default_rng(1); ru=rng.random(NU)
tr_u=ru<0.6; ev_u=ru>=0.75
def sub(masku):
    m=masku[U]; return np.asarray(F[m]),y[m],U[m],I[m]
def rec(score,u,yy,users_mask):
    df=pd.DataFrame({'u':u,'s':score,'y':yy})
    df['r']=df.groupby('u').s.rank(method='first',ascending=False)
    return df[(df.r<=20)].y.sum()/gtn[users_mask].sum()
Fe,ye,ue,ie=sub(ev_u)
for nm in ['s1','se','ssd','ssm','twk','sc']:
    print('single',nm,round(rec(Fe[:,names.index(nm)],ue,ye,ev_u),5),flush=True)
Ft,yt,ut,it=sub(tr_u)
gt_=np.bincount(ut)[np.unique(ut)]; ge_=np.bincount(ue)[np.unique(ue)]
dt=lgb.Dataset(Ft,yt,group=gt_,feature_name=names); de=lgb.Dataset(Fe,ye,group=ge_,reference=dt)
P=dict(objective='lambdarank',metric='ndcg',eval_at=[20],learning_rate=0.08,num_leaves=63,min_data_in_leaf=200,feature_fraction=0.8,lambdarank_truncation_level=40,num_threads=1,verbose=-1,max_bin=127)
t=time.time()
def cb(env):
    if env.iteration%25==0: print(env.iteration,env.evaluation_result_list,time.time()-t,flush=True)
mdl=lgb.train(P,dt,num_boost_round=int(sys.argv[1]),valid_sets=[de],callbacks=[lgb.early_stopping(30,verbose=False),cb])
print('best it',mdl.best_iteration,flush=True)
p=mdl.predict(Fe,num_iteration=mdl.best_iteration)
print('RANKER recall@20',rec(p,ue,ye,ev_u),flush=True)
mdl.save_model('rank_v1.txt',num_iteration=mdl.best_iteration)
imp=sorted(zip(mdl.feature_importance('gain'),names),reverse=True); print([(n,int(g)) for g,n in imp][:27])
