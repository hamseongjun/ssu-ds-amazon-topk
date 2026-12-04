# 신경망(노트북 3)에 넣을 상품-상품 그래프: 유사도 기준 이웃 9개 + 자기 자신 -> graphs.npz
import numpy as np, scipy.sparse as sp
NI=19547
def topk_idx(W,k=9):
    W=W.tocsr(); out=np.zeros((NI,k+1),np.int32); out[:,0]=np.arange(NI)
    for i in range(NI):
        s,e=W.indptr[i],W.indptr[i+1]; d=W.data[s:e]; c=W.indices[s:e]
        m=c!=i; d=d[m]; c=c[m]; sel=c[np.argsort(-d)[:k]]
        if len(sel)<k: sel=np.concatenate([sel,np.full(k-len(sel),i)])
        out[i,1:]=sel
    return out
def dense_topk(E,k=9):
    E=E-E.mean(0,keepdims=True); E=E/(np.linalg.norm(E,axis=1,keepdims=True)+1e-9); out=np.zeros((NI,k+1),np.int32); out[:,0]=np.arange(NI)
    for s in range(0,NI,2000):
        S=E[s:s+2000]@E.T; S[np.arange(S.shape[0]),np.arange(s,s+S.shape[0])]=-9
        idx=np.argpartition(-S,k,axis=1)[:,:k]; o=np.argsort(-np.take_along_axis(S,idx,1),axis=1); out[s:s+2000,1:]=np.take_along_axis(idx,o,1)
    return out
G=dict(tfidf=topk_idx(sp.load_npz('csim_title_store_cat.npz')), st=dense_topk(np.load('ST.npy')), clip=dense_topk(np.load('CLIP.npy')),
       cease_val=topk_idx(sp.load_npz('ceaseIB_val.npz')), cease_full=topk_idx(sp.load_npz('ceaseIB_test.npz')))
np.savez_compressed('graphs.npz',**G); print('saved graphs.npz')
