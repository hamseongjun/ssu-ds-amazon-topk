from common import *
import time, sys
from scipy.linalg import lapack
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl')
X=mat(a)
lams=[float(x) for x in sys.argv[1:]]
C=(X.T@X).tocoo()
for lam in lams:
    t=time.time()
    G=np.zeros((NI,NI),dtype=np.float32,order='F')
    G[C.row,C.col]=C.data
    G[np.diag_indices(NI)]+=lam
    G,info=lapack.spotrf(G,lower=0,overwrite_a=1)
    G,info=lapack.spotri(G,lower=0,overwrite_c=1); print('inv',info,time.time()-t,flush=True)
    d=np.diag(G).copy()
    for s in range(0,NI,1000):
        e=min(NI,s+1000)
        G[s:e,:s]=G[:s,s:e].T
        blk=G[s:e,s:e]; blk[:]=np.triu(blk)+np.triu(blk,1).T
    G/=(-d)[None,:]
    G[np.diag_indices(NI)]=0
    tops=[]
    for s in range(0,NU,2000):
        S=X[s:s+2000]@G
        tops.append(topk_from_scores(S,X[s:s+2000]))
    print('EASE lam',lam,recall(np.vstack(tops),b),time.time()-t,flush=True)
    del G
