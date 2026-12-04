# usage: rank6.py eval R | rank6.py final ITERS
import numpy as np, pandas as pd, lightgbm as lgb, json, time, sys
NU,NI=36043,19547
names=json.load(open('names4.json'))
NEURAL=[('fr','freedom_out.npz'),('b96','freedom2_bpr96.npz'),('gt','freedom3_g_tfidf.npz'),('gm','freedom3_g_mix.npz'),('gc','freedom3_g_cease.npz'),('s64','freedom2_ssm64.npz'),('s64b','freedom2_ssm64b.npz')]
NBPR=5  # nn_zmean = BPR 계열 5개 평균
names2=names+[p+s for p,_ in NEURAL for s in ('_z','_pct')]+['nn_zmean']
def neural(U,I,Ue,Ie):
    Ue=Ue.astype(np.float32); Ie=Ie.astype(np.float32); s=np.empty(len(U),np.float32)
    for a in range(0,len(U),2000000): s[a:a+2000000]=np.einsum('ij,ij->i',Ue[U[a:a+2000000]],Ie[I[a:a+2000000]])
    df=pd.DataFrame({'u':U,'s':s}); g=df.groupby('u').s
    return ((df.s-g.transform('mean'))/(g.transform('std')+1e-9)).values.astype(np.float32), g.rank(pct=True).values.astype(np.float32)
def extra(U,I,mode):
    cols=[]
    for p,f in NEURAL:
        o=np.load(f); z,pr=neural(U,I,o['U_'+mode],o['I_'+mode]); cols+=[z,pr]
    cols.append(np.mean(cols[0:2*NBPR:2],axis=0).astype(np.float32))
    return np.stack(cols,1)
def take(F,X,idx):
    out=np.empty((len(idx),len(names2)),np.float32)
    for s in range(0,len(idx),500000):
        j=idx[s:s+500000]; out[s:s+500000,:len(names)]=F[j]; out[s:s+500000,len(names):]=X[j]
    return out
P=dict(objective='lambdarank',learning_rate=0.05,num_leaves=31,min_data_in_leaf=300,feature_fraction=0.6,lambda_l2=10.0,lambdarank_truncation_level=30,num_threads=1,verbose=-1,max_bin=127)
if __name__=='__main__':
    mode=sys.argv[1]; R=int(sys.argv[2])
    UI=np.load('UI4_val.npy'); F=np.memmap('F4_val.raw',dtype=np.float32,mode='r',shape=(UI.shape[1],len(names))); y=np.load('y4_val.npy'); U=UI[0]; I=UI[1]
    X=extra(U,I,'val')
    b=pd.read_pickle('val.pkl'); gtn=np.minimum(b.groupby('user_id').size().reindex(range(NU)).fillna(0).values,20)
    rng=np.random.default_rng(1); ru=rng.random(NU); ev_u=ru>=0.8 if mode=='eval' else np.zeros(NU,bool)
    me=ev_u[U]
    _su=(ru<0.2)[U]; _d=pd.DataFrame({'u':U[_su],'y':y[_su]})
    for _nm in ['nn_zmean','gc_z','gm_z','gt_z','b96_z','fr_z']:
        _d['s']=X[_su,names2.index(_nm)-len(names)]; _r=_d.groupby('u').s.rank(method='first',ascending=False)
        print('sanity single',_nm,round(_d[_r<=20].y.sum()/gtn[ru<0.2].sum(),5),flush=True)
    seeds=[1] if mode=='eval' else [21,22,23,24]
    for sd in seeds:
        r2=rng if mode=='eval' else np.random.default_rng(sd)
        mt=(~me)&((y==1)|(r2.random(len(y))<0.3)); idx=np.nonzero(mt)[0]; Ft=take(F,X,idx); yt=y[idx]; ut=U[idx]; gt_=np.bincount(ut)[np.unique(ut)]
        print('seed',sd,'train rows',len(idx),'pos',int(yt.sum()),flush=True)
        t=time.time(); mdl=lgb.train(dict(P,seed=sd),lgb.Dataset(Ft,yt,group=gt_,feature_name=names2),num_boost_round=R); print('trained',round(time.time()-t),flush=True)
        if mode!='eval': mdl.save_model('rank7_s%d.txt'%sd); print('saved',sd,flush=True)
        del Ft
    if mode=='eval':
        ie=np.nonzero(me)[0]; Fe=take(F,X,ie); ye=y[ie]; ue=U[ie]
        def rec(score):
            df=pd.DataFrame({'u':ue,'s':score,'y':ye}); df['r']=df.groupby('u').s.rank(method='first',ascending=False)
            return df[(df.r<=20)].y.sum()/gtn[ev_u].sum()
        for nm in ['fr_z','b96_z','s64_z','s64b_z','nn_zmean','cei']: print('single',nm,round(rec(Fe[:,names2.index(nm)]),5),flush=True)
        for it in range(50,R+1,50): print('RANKER it',it,'recall@20',round(rec(mdl.predict(Fe,num_iteration=it)),5),flush=True)
        imp=sorted(zip(mdl.feature_importance('gain'),names2),reverse=True); print([(n,int(g)) for g,n in imp][:14])
