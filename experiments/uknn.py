# user-based KNN (never tested so far): are there users with near-identical histories?
from common import *
import time
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl'); X=mat(a).tocsr(); di=np.asarray(X.sum(0)).ravel(); du=np.asarray(X.sum(1)).ravel()
idf=np.log(NU/(di+1)).astype(np.float32); Xw=(X@sp.diags(idf)).tocsr(); nrm=np.sqrt(np.asarray(Xw.multiply(Xw).sum(1)).ravel())+1e-9
Xn=(sp.diags(1/nrm)@Xw).tocsr(); XnT=Xn.T.tocsr(); XT=X.T.tocsr()
cfgs=[(K,p) for K in (20,100) for p in (1,3)]
tops={c:[] for c in cfgs}; top1=[]; shared=[]; t=time.time()
for s in range(0,NU,1500):
    e=min(NU,s+1500); S=np.asarray((Xn[s:e]@XnT).toarray(),dtype=np.float32); S[np.arange(e-s),np.arange(s,e)]=0
    j=S.argmax(1); top1.append(S.max(1)); shared.append(np.asarray(X[s:e].multiply(X[j]).sum(1)).ravel()/du[s:e])
    for K in (20,100):
        idx=np.argpartition(-S,K,axis=1)[:,:K]; val=np.take_along_axis(S,idx,1)
        for p in (1,3):
            W=sp.csr_matrix(((val**p).ravel(),(np.repeat(np.arange(e-s),K),idx.ravel())),shape=(e-s,NU))
            tops[(K,p)].append(topk_from_scores((W@X).toarray(),X[s:e]))
top1=np.concatenate(top1); shared=np.concatenate(shared)
print('top-1 neighbour cosine quantiles (50/75/90/99%):',np.quantile(top1,[.5,.75,.9,.99]).round(3))
print('share of own items also held by top-1 neighbour: mean %.3f | users with >=50%% overlap: %.3f | >=30%%: %.3f'%(shared.mean(),(shared>=0.5).mean(),(shared>=0.3).mean()))
for c in cfgs: print('UserKNN K=%d p=%d recall@20 %.5f'%(c[0],c[1],recall(np.vstack(tops[c]),b)),flush=True)
print(round(time.time()-t))
