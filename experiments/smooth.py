# content-graph smoothing of CF scores: S' = S + mu * S @ A^T  (A = row-normalized content kNN graph)
from common import *
import time
from scipy.sparse.linalg import svds
from sklearn.preprocessing import normalize
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl'); X=mat(a); di=np.asarray(X.sum(0)).ravel(); du=np.asarray(X.sum(1)).ravel()
def topk_graph(Wfull,K):
    W=Wfull.tolil(copy=False) if False else Wfull
    rows=[];cols=[];vals=[]
    W=W.tocsr()
    for i in range(NI):
        s,e=W.indptr[i],W.indptr[i+1]; d=W.data[s:e]; c=W.indices[s:e]
        if len(d)>K:
            o=np.argpartition(-d,K)[:K]; d=d[o]; c=c[o]
        rows.append(np.full(len(d),i)); cols.append(c); vals.append(d)
    return normalize(sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NI,NI)),norm='l1').astype(np.float32)
Wt=sp.load_npz('csim_title_store_cat.npz').tocsr()
E=np.load('ST.npy'); rows=[];cols=[];vals=[]
for s in range(0,NI,2000):
    S=E[s:s+2000]@E.T; S[np.arange(S.shape[0]),np.arange(s,s+S.shape[0])]=0
    idx=np.argpartition(-S,30,axis=1)[:,:30]; rows.append(np.repeat(np.arange(s,s+S.shape[0]),30)); cols.append(idx.ravel()); vals.append(np.take_along_axis(S,idx,1).ravel())
Ws=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(NI,NI)); sp.save_npz('csim_st.npz',Ws)
graphs={'tfidf10':topk_graph(Wt,10),'tfidf30':topk_graph(Wt,30),'st10':topk_graph(Ws,10),'st30':topk_graph(Ws,30)}
graphs['mix10']=((graphs['tfidf10']+graphs['st10'])*0.5).tocsr()
Rn=sp.diags((1/np.sqrt(np.maximum(du,1))).astype(np.float32))@X@sp.diags((1/np.sqrt(np.maximum(di,1))).astype(np.float32))
_,_,Vt=svds(Rn.astype(np.float32),k=128); V=np.ascontiguousarray(Vt.T.astype(np.float32)); dsq=np.sqrt(np.maximum(di,1)).astype(np.float32)
Be=sp.load_npz('easeB_val.npz').tocsr(); Bc=sp.load_npz('ceaseB_val.npz').tocsr()
bases={'ease':lambda s,e:(X[s:e]@Be).toarray(),'svd':lambda s,e:((Rn[s:e]@V)@V.T)*dsq[None,:],'cease':lambda s,e:(X[s:e]@Bc).toarray()}
t=time.time()
for bn_,fn in bases.items():
    combos=[(g,mu) for g in graphs for mu in (1.0,3.0)]
    tops={c:[] for c in combos}; tops['base']=[]
    for s in range(0,NU,3000):
        e=min(NU,s+3000); S=np.asarray(fn(s,e),dtype=np.float32); xb=X[s:e]
        tops['base'].append(topk_from_scores(S.copy(),xb))
        for g,A in graphs.items():
            P=np.asarray((A@S.T).T)
            for mu in (1.0,3.0): tops[(g,mu)].append(topk_from_scores(S+mu*P,xb))
    print(bn_,'base',round(recall(np.vstack(tops['base']),b),5),' | ',' '.join('%s,%g=%.5f'%(g,mu,recall(np.vstack(tops[(g,mu)]),b)) for g,mu in combos),round(time.time()-t),flush=True)
