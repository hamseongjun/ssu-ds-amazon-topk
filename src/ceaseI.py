# collective EASE: G = X'X + alpha*T T' + lam I
from common import *
import time, sys
from scipy.linalg import lapack
from sklearn.feature_extraction.text import TfidfVectorizer
mode=sys.argv[1]; lam=float(sys.argv[2]); alphas=[tuple(float(v) for v in x.split(',')) for x in sys.argv[3:]]
E=np.load('CLIP.npy'); E=E-E.mean(0,keepdims=True); E/=np.linalg.norm(E,axis=1,keepdims=True)+1e-9
a=pd.read_pickle('trn.pkl') if mode=='val' else load()
X=mat(a); C=(X.T@X).tocoo(); m=pd.read_pickle('meta.pkl')
txt=(m.title+' '+m.store+' '+m.cats.apply(lambda c:' '.join(c[1:]))).values
T=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True).fit_transform(txt).astype(np.float32).tocsr()
if mode=='val': b=pd.read_pickle('val.pkl')
for al,be in alphas:
    t=time.time()
    G=np.zeros((NI,NI),dtype=np.float32,order='F')
    G[C.row,C.col]=C.data
    for s in range(0,NI,1000):
        G[s:s+1000,:]+=al*(T[s:s+1000]@T.T).toarray()
        if be>0: G[s:s+1000,:]+=be*(E[s:s+1000]@E.T)
    G[np.diag_indices(NI)]+=lam
    G,info=lapack.spotrf(G,lower=0,overwrite_a=1)
    G,info=lapack.spotri(G,lower=0,overwrite_c=1); print('inv',info,time.time()-t,flush=True)
    d=np.diag(G).copy()
    for s in range(0,NI,1000):
        e=min(NI,s+1000); G[s:e,:s]=G[:s,s:e].T
        blk=G[s:e,s:e]; blk[:]=np.triu(blk)+np.triu(blk,1).T
    G/=(-d)[None,:]; G[np.diag_indices(NI)]=0
    if mode=='val':
        tops=[]
        for s in range(0,NU,2000): tops.append(topk_from_scores(X[s:s+2000]@G,X[s:s+2000]))
        print('cEASE lam',lam,'alpha',al,'img-beta',be,recall(np.vstack(tops),b),time.time()-t,flush=True)
    if len(alphas)==1:
        K=300; rows=[];cols=[];vals=[]
        for s in range(0,NI,1000):
            blk=np.ascontiguousarray(G[s:s+1000]); idx=np.argpartition(-np.abs(blk),K,axis=1)[:,:K]
            rows.append(np.repeat(np.arange(s,s+len(blk)),K)); cols.append(idx.ravel()); vals.append(np.take_along_axis(blk,idx,1).ravel())
        sp.save_npz('ceaseIB_%s.npz'%mode,sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NI,NI))); print('saved',flush=True)
    del G
