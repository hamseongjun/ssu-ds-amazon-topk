from common import *
import time
a=pd.read_pickle('trn.pkl'); b=pd.read_pickle('val.pkl')
X=mat(a)
def evalW(W, Xq=None, bs=3000):
    Xq = X if Xq is None else Xq
    tops=[]
    for s in range(0,NU,bs):
        S=(Xq[s:s+bs]@W).toarray()
        tops.append(topk_from_scores(S,X[s:s+bs]))
    return recall(np.vstack(tops),b)
du=np.asarray(X.sum(1)).ravel(); di=np.asarray(X.sum(0)).ravel()
C=(X.T@X).tocsr(); print('cooc nnz',C.nnz)
# cosine variants
for shrink in [0,5]:
    for alpha in [0.5]:
        W=C.copy().tocoo()
        W.data=W.data/( (di[W.row]**alpha)*(di[W.col]**(1-alpha)) + shrink)
        W=W.tocsr(); W.setdiag(0)
        print('cos shrink',shrink, evalW(W)); 
# user-normalized cooc (each user contributes 1/|u|^p)
for p in [0.5,1.0]:
    Xn=sp.diags(1/np.maximum(du,1)**p)@X
    Cn=(Xn.T@X).tocoo()
    for al,be in [(0.5,0.5),(0.6,0.4),(0.7,0.3),(0.4,0.6),(1.0,0.3),(1,0.5)]:
        W=Cn.copy(); W.data=W.data/((di[W.row]**al)*(di[W.col]**be)); W=W.tocsr(); W.setdiag(0)
        print('p',p,'al',al,'be',be, round(evalW(W),5))
