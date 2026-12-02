# usage: ease_build.py MODE lam K   (MODE=val|test)
from common import *
import time, sys
from scipy.linalg import lapack
mode,lam,K=sys.argv[1],float(sys.argv[2]),int(sys.argv[3])
a=pd.read_pickle('trn.pkl') if mode=='val' else load()
X=mat(a); C=(X.T@X).tocoo(); t=time.time()
G=np.zeros((NI,NI),dtype=np.float32,order='F')
G[C.row,C.col]=C.data; del C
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
rows=[];cols=[];vals=[]
for s in range(0,NI,1000):
    blk=np.ascontiguousarray(G[s:s+1000])
    idx=np.argpartition(-np.abs(blk),K,axis=1)[:,:K]
    rows.append(np.repeat(np.arange(s,s+len(blk)),K)); cols.append(idx.ravel()); vals.append(np.take_along_axis(blk,idx,1).ravel())
Bs=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NI,NI))
sp.save_npz('easeB_%s.npz'%mode,Bs); print('saved',time.time()-t,flush=True)
if mode=='val':
    b=pd.read_pickle('val.pkl')
    tops=[]
    for s in range(0,NU,2000):
        tops.append(topk_from_scores(X[s:s+2000]@G,X[s:s+2000]))
    print('dense EASE',lam,recall(np.vstack(tops),b),flush=True)
    del G
    tops=[]
    for s in range(0,NU,2000):
        tops.append(topk_from_scores((X[s:s+2000]@Bs).toarray(),X[s:s+2000]))
    print('sparse EASE K',K,recall(np.vstack(tops),b),flush=True)
