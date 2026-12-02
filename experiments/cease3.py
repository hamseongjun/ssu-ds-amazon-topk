# cEASE with several side-info blocks: G = X'X + sum_k w_k F_k F_k' + lam I
# usage: cease3.py MODE lam cfg [cfg ...]   cfg = "text,store,time,cat"  ; single cfg => save
from common import *
import time, sys
from scipy.linalg import lapack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
mode=sys.argv[1]; lam=float(sys.argv[2]); cfgs=[tuple(float(v) for v in x.split(',')) for x in sys.argv[3:]]
a=pd.read_pickle('trn.pkl') if mode=='val' else load()
X=mat(a); C=(X.T@X).tocoo(); m=pd.read_pickle('meta.pkl')
txt=(m.title+' '+m.store+' '+m.cats.apply(lambda c:' '.join(c[1:]))).values
T=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True).fit_transform(txt).astype(np.float32).tocsr()
def oh(ids,drop=None):
    ok=np.ones(NI,bool) if drop is None else (ids!=drop)
    return sp.csr_matrix((np.ones(ok.sum(),np.float32),(np.arange(NI)[ok],ids[ok])),shape=(NI,ids.max()+1))
st_codes,st_names=pd.factorize(m.store); empty=list(st_names).index('') if '' in list(st_names) else -1
S=oh(st_codes,empty)
catp=pd.factorize(m.cats.apply(lambda c:'|'.join(c)))[0]; cat4=pd.factorize(m.cats.apply(lambda c:'|'.join(c[:4])))[0]
Cc=normalize(sp.hstack([oh(catp),oh(cat4)]).tocsr())
DAY=86400000; T0=1150000000000
bn=((a.timestamp.values-T0)//(DAY*90)).astype(int)
Mt=sp.csr_matrix((np.ones(len(a),np.float32),(a.item_id.values,bn)),shape=(NI,bn.max()+1)); Mt.data=np.sqrt(Mt.data)
K=sp.diags([0.5,1,0.5],[-1,0,1],shape=(Mt.shape[1],Mt.shape[1]))
Mt=normalize((Mt@K).tocsr()).astype(np.float32)
blocks=[T,S,Mt,Cc]
if mode=='val': b=pd.read_pickle('val.pkl')
for cfg in cfgs:
    t=time.time()
    F=sp.hstack([np.sqrt(w)*B for w,B in zip(cfg,blocks) if w>0]).tocsr().astype(np.float32); FT=F.T.tocsr()
    G=np.zeros((NI,NI),dtype=np.float32,order='F'); G[C.row,C.col]=C.data
    for s in range(0,NI,1000): G[s:s+1000,:]+=(F[s:s+1000]@FT).toarray()
    G[np.diag_indices(NI)]+=lam
    G,info=lapack.spotrf(G,lower=0,overwrite_a=1); G,info=lapack.spotri(G,lower=0,overwrite_c=1)
    d=np.diag(G).copy()
    for s in range(0,NI,1000):
        e=min(NI,s+1000); G[s:e,:s]=G[:s,s:e].T
        blk=G[s:e,s:e]; blk[:]=np.triu(blk)+np.triu(blk,1).T
    G/=(-d)[None,:]; G[np.diag_indices(NI)]=0
    if mode=='val':
        tops=[]
        for s in range(0,NU,2000): tops.append(topk_from_scores(X[s:s+2000]@G,X[s:s+2000]))
        print('cEASE3 lam',lam,'cfg',cfg,round(recall(np.vstack(tops),b),5),round(time.time()-t),flush=True)
    if len(cfgs)==1:
        Kk=300; rows=[];cols=[];vals=[]
        for s in range(0,NI,1000):
            blk=np.ascontiguousarray(G[s:s+1000]); idx=np.argpartition(-np.abs(blk),Kk,axis=1)[:,:Kk]
            rows.append(np.repeat(np.arange(s,s+len(blk)),Kk)); cols.append(idx.ravel()); vals.append(np.take_along_axis(blk,idx,1).ravel())
        sp.save_npz('cease3B_%s.npz'%mode,sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NI,NI))); print('saved',flush=True)
    del G
