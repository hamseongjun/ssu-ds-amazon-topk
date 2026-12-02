import numpy as np, pandas as pd, lightgbm as lgb, json, time, sys
NU,NI=36043,19547
names=json.load(open('names4.json')); R=int(sys.argv[1]) if __name__=='__main__' else 0
o=np.load('freedom_out.npz')
def neural(U,I,Ue,Ie):
    Ue=Ue.astype(np.float32); Ie=Ie.astype(np.float32); s=np.empty(len(U),np.float32)
    for a in range(0,len(U),2000000): s[a:a+2000000]=np.einsum('ij,ij->i',Ue[U[a:a+2000000]],Ie[I[a:a+2000000]])
    df=pd.DataFrame({'u':U,'s':s}); g=df.groupby('u').s
    z=((df.s-g.transform('mean'))/(g.transform('std')+1e-9)).values.astype(np.float32)
    pr=g.rank(pct=True).values.astype(np.float32)
    return z,pr
if __name__=='__main__':
    UI=np.load('UI4_val.npy'); F=np.memmap('F4_val.raw',dtype=np.float32,mode='r',shape=(UI.shape[1],len(names))); y=np.load('y4_val.npy'); U=UI[0]; I=UI[1]
    z,pr=neural(U,I,o['U_val'],o['I_val']); names2=names+['fr_z','fr_pct']
    b=pd.read_pickle('val.pkl'); gtn=np.minimum(b.groupby('user_id').size().reindex(range(NU)).fillna(0).values,20)
    rng=np.random.default_rng(1); ru=rng.random(NU); ev_u=ru>=0.8
    def rec(score,u,yy):
        df=pd.DataFrame({'u':u,'s':score,'y':yy}); df['r']=df.groupby('u').s.rank(method='first',ascending=False)
        return df[(df.r<=20)].y.sum()/gtn[ev_u].sum()
    def take(idx):
        out=np.empty((len(idx),len(names2)),np.float32)
        for s in range(0,len(idx),500000):
            j=idx[s:s+500000]; out[s:s+500000,:len(names)]=F[j]; out[s:s+500000,-2]=z[j]; out[s:s+500000,-1]=pr[j]
        return out
    me=ev_u[U]; ie=np.nonzero(me)[0]; Fe=take(ie); ye=y[ie]; ue=U[ie]
    print('single neural',round(rec(Fe[:,-2],ue,ye),5),' cei',round(rec(Fe[:,names.index('cei')],ue,ye),5),flush=True)
    mt=(~me)&((y==1)|(rng.random(len(y))<0.3)); idx=np.nonzero(mt)[0]; Ft=take(idx); yt=y[idx]; ut=U[idx]; gt_=np.bincount(ut)[np.unique(ut)]
    dt=lgb.Dataset(Ft,yt,group=gt_,feature_name=names2)
    P=dict(objective='lambdarank',learning_rate=0.05,num_leaves=31,min_data_in_leaf=300,feature_fraction=0.6,lambda_l2=10.0,lambdarank_truncation_level=30,num_threads=1,verbose=-1,max_bin=127)
    t=time.time(); mdl=lgb.train(P,dt,num_boost_round=R); print('trained',time.time()-t,flush=True)
    best=(0,0)
    for it in range(50,R+1,50):
        r=rec(mdl.predict(Fe,num_iteration=it),ue,ye); print('RANKER it',it,'recall@20',round(r,5),flush=True)
        if r>best[1]: best=(it,r)
    mdl.save_model('rank5.txt',num_iteration=best[0]); print('best',best)
    imp=sorted(zip(mdl.feature_importance('gain'),names2),reverse=True); print([(n,int(g)) for g,n in imp][:12])
